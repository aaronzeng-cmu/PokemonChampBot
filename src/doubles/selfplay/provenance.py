"""Content-based provenance for bounded offline self-play runs.

No policy/checkpoint deserialization, socket initialization, or live imports.
Unknown contracts and absent baselines are explicit, never zero-strength results.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def command(args: list[str], *, cwd: Path | None = None, timeout: int = 30) -> dict:
    """Bound inspection subprocesses; preserve unavailable evidence as an error."""
    try:
        run = subprocess.run(args, cwd=cwd, capture_output=True, timeout=timeout)
        return {"args": args, "exit_code": run.returncode,
                "stdout": run.stdout.decode("utf-8", errors="replace").rstrip("\r\n"),
                "stderr": run.stderr.decode("utf-8", errors="replace").strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"args": args, "exit_code": None, "stdout": "", "error": str(exc)}


def tree_manifest(root: Path, paths: Iterable[Path]) -> dict:
    entries = []
    for path in sorted(set(p.resolve() for p in paths), key=lambda p: p.as_posix()):
        if not path.is_file():
            continue
        relative = path.relative_to(root.resolve()).as_posix()
        entries.append({"path": relative, "bytes": path.stat().st_size, "sha256": file_hash(path)})
    return {"algorithm": "sha256/canonical-json-v1", "root": str(root.resolve()),
            "files": entries, "tree_sha256": digest(entries)}


def safe_source_path(name: str) -> bool:
    parts = Path(name).parts
    return not (any(p in {".git", ".aws", ".codex", ".agents", "logs", "runs", "models", "tmp"}
                    for p in parts) or any(p.startswith(".env") for p in parts)
                or name.endswith(".bak"))


def git_inventory(root: Path) -> dict:
    revision = command(["git", "rev-parse", "HEAD"], cwd=root)
    status = command(["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd=root)
    listing = command(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root)
    for result in (revision, status, listing):
        if result["exit_code"] != 0:
            raise RuntimeError(f"Cannot establish Git provenance: {result}")
    names = [n for n in listing["stdout"].split("\0") if n and safe_source_path(n)]
    tree = tree_manifest(root, (root / n for n in names))
    # Hash patch bytes; do not persist source patches or potentially sensitive text.
    patches = {}
    for label, args in (("head_patch", ["diff", "--binary", "HEAD"]),
                        ("index_patch", ["diff", "--binary", "--cached"])):
        patch = subprocess.run(["git", "-c", "core.quotePath=false", *args, "--", ".",
                                ":(exclude).env*", ":(exclude)**/.env*", ":(exclude)**/*.bak",
                                ":(exclude)logs/**", ":(exclude)models/**", ":(exclude)runs/**",
                                ":(exclude).aws/**", ":(exclude).agents/**", ":(exclude).codex/**"],
                               cwd=root, capture_output=True, timeout=30)
        if patch.returncode:
            raise RuntimeError("Cannot hash Git patch")
        patches[label + "_sha256"] = hashlib.sha256(patch.stdout).hexdigest()
    return {"revision": revision["stdout"], "dirty": bool(status["stdout"]),
            "status_porcelain_z": status["stdout"], **patches, "source_tree": tree,
            "exclusions": "ignored files, .env*, credentials/tool state, logs, models, runs, tmp, *.bak"}


def hardware_report(root: Path) -> dict:
    ps = shutil.which("pwsh") or shutil.which("powershell")
    inspections = {}
    if ps:
        script = ("$ErrorActionPreference='Stop'; "
                  "@{cpu=(Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors); "
                  "ram=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory} | ConvertTo-Json -Depth 4")
        inspections["windows_hardware"] = command([ps, "-NoProfile", "-Command", script])
    for executable in ("node", "rustc", "cargo", "cl", "gcc", "nvcc"):
        location = shutil.which(executable)
        inspections[executable] = {"path": location, "probe": command(
            [location, "--version"] if executable != "cl" else [location]) if location else None}
    gpu = shutil.which("nvidia-smi")
    inspections["gpu"] = command([gpu, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]) if gpu else None
    torch_probe = ("import json, torch; print(json.dumps({'version':torch.__version__,"
                   "'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),"
                   "'device_count':torch.cuda.device_count()}))")
    inspections["pytorch"] = command([sys.executable, "-c", torch_probe])
    disk = shutil.disk_usage(root)
    return {"os": platform.platform(), "machine": platform.machine(), "python": sys.version,
            "interpreter": str(Path(sys.executable).resolve()), "logical_cpus": os.cpu_count(),
            "disk": {"total_bytes": disk.total, "free_bytes": disk.free}, "inspections": inspections}


def freeze_file(path: Path, objects: Path) -> dict:
    if not path.is_file():
        return {"path": str(path.resolve()), "status": "missing", "sha256": None}
    actual = file_hash(path)
    target = objects / actual / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(path, target)
    if file_hash(target) != actual:
        raise ValueError(f"Frozen artifact content mismatch: {target}")
    return {"path": str(path.resolve()), "status": "present", "sha256": actual,
            "bytes": path.stat().st_size, "frozen_path": str(target.resolve())}


def freeze_baselines(root: Path, config: dict, objects: Path) -> list[dict]:
    rows = []
    for name in config["baseline_paths"]:
        frozen = freeze_file(root / name, objects)
        sidecar = (root / name).with_suffix(".json")
        rows.append({"policy_id": f"current:{Path(name).stem}", **frozen,
                     "binding_status": "unverified_current_alias", "team_binding": None,
                     "metadata": freeze_file(sidecar, objects)})
    for name in config["baseline_registries"]:
        registry_path = root / name
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        for policy in registry["policies"]:
            if not policy.get("checkpoint"):
                continue
            frozen = freeze_file(root / policy["checkpoint"], objects)
            expected = policy.get("checkpoint_sha256")
            binding = None
            if policy.get("team_path"):
                binding = freeze_file(root / policy["team_path"], objects)
                binding["expected_sha256"] = policy.get("team_sha256")
                binding["matches_declared"] = binding["sha256"] == policy.get("team_sha256")
            rows.append({"policy_id": policy["policy_id"], **frozen,
                         "registry": str(registry_path.resolve()), "registry_sha256": file_hash(registry_path),
                         "expected_sha256": expected, "matches_declared": frozen["sha256"] == expected,
                         "declared_regulation": policy.get("regulation"),
                         "decoder_contract": policy.get("decoder_contract"),
                         "binding_status": "fixed_team" if binding else "scheduler_required",
                         "team_binding": binding})
    return rows


def paired_schedule(baselines: list[dict], seeds: list[int]) -> dict:
    eligible = [b for b in baselines if b.get("matches_declared") and b.get("team_binding")
                and b["team_binding"]["matches_declared"]]
    bc = next((b for b in eligible if b["policy_id"].startswith("bc_v3a")), None)
    ppo = next((b for b in eligible if b["policy_id"].startswith("ppo_")), None)
    games = []
    if bc and ppo:
        for n, seed in enumerate(seeds):
            for orientation in (0, 1):
                players = [bc, ppo] if orientation == 0 else [ppo, bc]
                games.append({"block_id": n, "seed": [seed, 2, 3, 4], "orientation": orientation,
                              "players": [{k: b[k] for k in ("policy_id", "sha256", "frozen_path", "team_binding", "decoder_contract")}
                                          for b in players]})
    return {"schema_version": 1, "purpose": "small development baseline screen; not sealed final evaluation",
            "status": "frozen_not_executed" if games else "unavailable_verified_pair",
            "games": games, "schedule_sha256": digest(games),
            "required_before_execution": ["validate historical bound teams in resolved current format (P1)",
                                          "reference own-perspective policy adapters (P2)",
                                          "preserve seed-pair dependence for uncertainty"],
            "strength_status": "not_measured"}


ENGINE_SCOPES = ("sim", "data", "lib", "config", "dist")


def engine_inventory(root: Path, loaded_modules: list[str]) -> dict:
    """One inventory specification for both producers and verifying consumers."""
    root = root.resolve()
    candidates = [p for scope in ENGINE_SCOPES for p in (root / scope).rglob("*") if p.is_file()]
    candidates += [root / name for name in ("package.json", "package-lock.json", "tsconfig.json", "build", "tools/build-utils.js")]
    # Include every observed loaded module and its entire external package tree.
    for name in loaded_modules:
        p = Path(name).resolve()
        if not p.is_relative_to(root):
            raise ValueError(f"Runtime module outside simulator tree: {p}")
        candidates.append(p)
        relative = p.relative_to(root).parts
        if relative[0] == "node_modules":
            end = 3 if relative[1].startswith("@") else 2
            package_dir = root.joinpath(*relative[:end])
            candidates.extend(f for f in package_dir.rglob("*") if f.is_file())
    return tree_manifest(root, candidates)


def simulator_manifest(root: Path, probe: dict, pin_path: Path, format_id: str) -> dict:
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    git = git_inventory(root)
    tree = engine_inventory(root, probe["loaded_modules"])
    package = json.loads((root / "package.json").read_text(encoding="utf-8"))
    actual = {"commit": git["revision"], "package_version": package["version"],
              "dist_sha256": file_hash(root / "dist/sim/index.js"), "format_id": format_id}
    discrepancies = [{"field": k, "expected": pin.get(k), "actual": v}
                     for k, v in actual.items() if pin.get(k) != v]
    return {"pin": pin, "pin_sha256": file_hash(pin_path), "actual": actual,
            "pin_discrepancies": discrepancies, "git": git, "runtime_tree": tree,
            "loaded_modules": probe["loaded_modules"], "rebuild": probe["rebuild"],
            "inventory_specification": {"version": 1, "scopes": list(ENGINE_SCOPES), "dependency_trees": "observed loaded packages including native esbuild"},
            "coverage": "all sim/data/lib/config/dist files plus observed dependency package trees; no server execution certified"}


def run_manifest(*, config: dict, code: dict, engine: dict, machine: dict,
                 baselines: list[dict], schedule: dict, artifacts: dict) -> dict:
    required = {"experiment", "format_id", "regulation", "contracts", "optimizer", "limits", "seeds", "output_dir"}
    if missing := required - config.keys():
        raise ValueError(f"Unresolved run configuration: {sorted(missing)}")
    if not config["seeds"] or config["limits"]["game_decision_cap"] <= 0:
        raise ValueError("Run requires explicit seeds and positive bounds")
    payload = {"schema_version": 1, "resolved_config": config, "config_sha256": digest(config),
               "code": code, "engine": engine, "machine": machine, "baselines": baselines,
               "baseline_schedule_sha256": schedule["schedule_sha256"], "artifacts": artifacts,
               "completion_labels": {"engineering_reproduction": False, "strong_internal_reproduction": False,
                                     "external_performance_replication": False}}
    return {**payload, "manifest_sha256": digest(payload)}
