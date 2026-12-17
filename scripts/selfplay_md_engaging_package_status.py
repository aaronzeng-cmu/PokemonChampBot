"""Package a synchronized four-arm doubles checkpoint for continuation on Engaging."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from scripts.cluster_status_runs import checked_state, read
from scripts.selfplay_md_engaging_package_v3 import SETUP_ENGAGING_SH, build_tarball, write_text_lf
from src.doubles.selfplay.common import fresh_output, parameter_hash_from_state, require
from src.doubles.selfplay.provenance import digest, file_hash, write_json
from src.doubles.selfplay.validation_sources import import_closure
import torch


NAME = f"slot_v2_{REGULATION.compact}_engaging_status"
RUNTIME = "scripts/cluster_status_runs.py"

SUBMIT = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs runs
if [[ ! -x .venv/bin/python ]]; then
    if [[ ! -e .venv && -x ../@V3@/.venv/bin/python ]]; then
        ln -s ../@V3@/.venv .venv
    else
        echo "Run bash scripts/setup_engaging_env.sh first." >&2
        exit 1
    fi
fi
.venv/bin/python scripts/cluster_status_runs.py verify
gate=$(sbatch --parsable slurm/gate.sbatch)
echo "Verification job $gate"
array=$(sbatch --parsable --dependency="afterok:${gate%%;*}" --kill-on-invalid-dep=yes slurm/train.sbatch)
echo "Training array $array"
echo "After all four complete, run .venv/bin/python scripts/cluster_status_runs.py collect"
"""


def batch(action):
    train = action == "train"
    header = f"""#!/usr/bin/env bash
#SBATCH --job-name=pkmn-{REGULATION.compact}-status-{action}
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time={'12' if train else '01'}:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
"""
    if train:
        header += "#SBATCH --array=0-3\n#SBATCH --requeue\n#SBATCH --signal=B:TERM@240\n"
    return header + """set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec .venv/bin/python -u scripts/cluster_status_runs.py """ + action + "\n"


def stage_inputs(source, stage):
    protocol = json.loads(read(source / "protocol.json"))
    arms = protocol["arms"]
    require(sorted(arms) == ["A_control", "B_observations", "C_specialists", "D_combined"],
            "Expected the four status experiments")
    (stage / "data").mkdir()
    records = {}
    for name, cfg in sorted(arms.items()):
        require(cfg["regulation"] == REGULATION.code and cfg["device"] == "cuda", "Unexpected training config")
        arm = source / name
        meta, state = checked_state(arm / "latest/resume.json", cfg, protocol["parent_sha256"])
        step = meta["round"]
        require(step % 2 == 0 and step + 2 <= cfg["ppo_rounds"], "Need two remaining rounds for verification")
        parent = state["config"]["transfer_parent"]
        for key, path, target in (("roster", cfg["roster_path"], "data/roster.json"),
                                  ("parent", parent["checkpoint_path"], "data/parent.pt")):
            if not (stage / target).exists():
                shutil.copyfile(path, stage / target)
                require(file_hash(stage / target) == protocol[key + "_sha256"], f"Changed {key}")
        anchor = {k: v for k, v in state["snapshots"][0].items() if not k.startswith("status_")}
        require(parameter_hash_from_state(anchor) == parent["parent_model_sha256"], "Wrong frozen anchor")

        dest = stage / "inputs" / name
        (dest / "latest").mkdir(parents=True)
        lines = read(arm / "metrics.jsonl").splitlines()[:step]
        require([json.loads(line)["round"] for line in lines] == list(range(1, step + 1)),
                f"Missing or duplicated metrics in {name}")
        write_text_lf(dest / "metrics.jsonl", "\n".join(lines) + "\n")
        records[name] = {"round": step, "source_sha256": meta["state_sha256"],
                         "source_config_sha256": meta["config_sha256"], "model_sha256": meta["model_sha256"]}
        # train() loads the config embedded in state.pt on resume, ignoring CLI overrides.
        cfg["roster_path"] = state["config"]["roster_path"] = "data/roster.json"
        parent["checkpoint_path"] = "data/parent.pt"
        state_path = dest / "latest/state.pt"
        torch.save(state, state_path)
        meta.update(state_path=state_path.relative_to(stage).as_posix(), state_sha256=file_hash(state_path),
                    config_sha256=digest(state["config"]))
        write_json(dest / "latest/resume.json", meta)
    require(len({r["round"] for r in records.values()}) == 1, "Wait for a common saved round")
    protocol["source_checkpoints"] = records
    write_json(stage / "protocol.json", protocol)
    return records


def build(source: Path, out: Path):
    out = fresh_output(out)
    stage = out / NAME
    stage.mkdir(parents=True)
    records = stage_inputs(source, stage)
    for rel in import_closure(ROOT, [RUNTIME]):
        write_text_lf(stage / rel, read(ROOT / rel))
    write_text_lf(stage / "scripts/__init__.py", "")
    write_text_lf(stage / "requirements-linux.txt",
                  "pikapro==0.3.0\nnumpy>=1.26,<3\nscipy>=1.13\npsutil>=5.9\ntorch>=2.6\ncertifi\n")
    write_text_lf(stage / "scripts/setup_engaging_env.sh",
                  SETUP_ENGAGING_SH.replace("python -u scripts/verify_md_cluster_env.py", "bash submit.sh"))
    write_text_lf(stage / "submit.sh", SUBMIT.replace("@V3@", f"slot_v2_{REGULATION.compact}_engaging_v3"))
    for action in ("gate", "train"):
        write_text_lf(stage / f"slurm/{action}.sbatch", batch(action))
    write_text_lf(stage / ".agent-docs/CLUSTER_AGENT_README.md", f"""# Doubles status experiments

Extract in a fresh sibling of the previous v3 bundle on Engaging and enter `{NAME}`.
Run `bash submit.sh` once. It uses the sibling v3 virtual environment when available.
If absent, load Python 3.11 and run `bash scripts/setup_engaging_env.sh` first.
The GPU gate checks all files and runs disposable continuations. A successful gate releases
the four one-GPU array tasks in order A control, B observations, C specialists, D combined.
Each resumes from the saved round in `protocol.json` with its optimizer, schedule, league and RNG.
The immutable inputs stay under `inputs/`. Logs are in `logs/` and checkpoints in `runs/<arm>/latest/`.
After a wall limit each task requeues itself. To retry a failed task after fixing the cause,
use e.g. `sbatch --array=2 slurm/train.sbatch` for C.

Once all four complete, run `.venv/bin/python scripts/cluster_status_runs.py collect`.
Copy `status_results.tar.gz` back and compare its printed SHA-256. Extract under a new local
directory and run `python scripts/train_doubles_status_ablation.py --evaluate-only --out <directory>/status_results/runs`
from the original checkout for casebook and pinned Showdown evaluations. Keep v3 deployed.
""")
    checks = {p.relative_to(stage).as_posix(): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    write_json(stage / "CHECKSUMS.json", checks)
    archive = out / (NAME + ".tar.gz")
    build_tarball(stage, archive, NAME)
    sha = file_hash(archive)
    write_text_lf(out / (archive.name + ".sha256"), f"{sha}  {archive.name}\n")
    write_json(out / "bundle_manifest.json", dict(bundle_tarball=archive.name, bundle_sha256=sha,
               files_packaged=len(checks), bytes=archive.stat().st_size, source_checkpoints=records))
    print(sha, archive)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.source.resolve(), args.out.resolve())
