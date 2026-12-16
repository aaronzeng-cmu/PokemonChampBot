"""Build the exhibition's Docker context from the current checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = Path("deploy/exhibition")
ENGINE = Path("vendor/showdown-engine")
DEFAULT_OUT = ROOT / "build/exhibition-image"
DEPLOY_FILES = ("stage.py", "smoke.py", "backup_sqlite.py", "Dockerfile", "Caddyfile", "compose.yaml", "env.example")
SELFPLAY = ("__init__", "common", "provenance", "md_channel_session", "native_slot_policy",
            "native_slot_policy_v2", "pikapro_env", "replay_html", "slot_v2_search")
BRIDGE = ("selfplay_m5_search_bridge", "selfplay_reference_env", "selfplay_actions", "selfplay_knowledge")
EXCLUDED = {".env", ".git", "__pycache__", "logs", "tmp", ".pytest_cache"}
CHECKPOINTS = {".pt", ".pth", ".ckpt", ".onnx", ".safetensors"}


def allowed(path: Path) -> bool:
    parts = [part.lower() for part in path.parts]
    return (not EXCLUDED.intersection(parts) and not any(part.startswith(".env.") for part in parts)
            and path.suffix.lower() not in CHECKPOINTS | {".bak", ".pyc", ".pyo", ".sqlite", ".db"})


def runtime_files(checkpoint):
    sys.path.insert(0, str(ROOT))
    from config.regulation import REGULATION
    from src.doubles.exhibition.service import DEFAULT_BUILD_MANIFEST, DEFAULT_W256_CKPT

    data = Path("data") / REGULATION.slug
    names = [
        Path("src/__init__.py"), Path("src/doubles/__init__.py"), Path("src/doubles/planning/matrix_game.py"),
        Path("scripts/run_exhibition_server.py"), data / f"{REGULATION.compact}_exhibition_pool_v1.json",
        DEFAULT_BUILD_MANIFEST.relative_to(ROOT),
        *(Path("src/doubles/selfplay") / f"{name}.py" for name in SELFPLAY),
        *(Path("scripts") / f"{name}.js" for name in BRIDGE),
        *(DEPLOY / name for name in DEPLOY_FILES),
        *(Path("src/battle_helper/resources/localization") / name for name in
          ("names_ja.json", "names_zh_Hans.json", "names_zh_Hant.json", "PokeAPI-LICENSE.txt")),
    ]
    dexes = sorted((ROOT / data).glob("showdown_dex_*.json"))
    if not dexes:
        raise FileNotFoundError(f"No Showdown dex in {data}")
    engine = Path(json.loads(DEFAULT_BUILD_MANIFEST.read_text(encoding="utf-8"))["engine_root"])
    if engine.is_absolute() or not (ROOT / engine).resolve().is_relative_to(ROOT / ENGINE):
        raise ValueError(f"Manifest must point inside the staged {ENGINE} directory")
    names.append(engine / "dist/sim/index.js")
    names.extend(path.relative_to(ROOT) for path in dexes)
    # Expert (search) builds its opponent prior from the regulation's training roster (v2, else v1).
    rosters = [data / f"{REGULATION.compact}_train_roster_{v}.json" for v in ("v2", "v1")]
    roster = next((r for r in rosters if (ROOT / r).is_file()), None)
    if roster is None:
        raise FileNotFoundError(f"No training roster for search in {data}")
    names.append(roster)
    for folder, pattern in [("config", "*.py"), ("config", "*.json"), ("src/doubles/exhibition", "*.py"),
                            ("src/doubles/exhibition/resources", "*"), ("web/exhibition", "*"), (ENGINE, "*")]:
        for path in (ROOT / folder).rglob(pattern):
            rel = path.relative_to(ROOT)
            if allowed(rel) and path.is_file():
                names.append(rel)
    files = {name: ROOT / name for name in names}
    # The full planning initializer re-exports unrelated planners that import poke_env.
    # matrix_game has no such dependency. Use the parent's empty package marker in the image.
    files[Path("src/doubles/planning/__init__.py")] = ROOT / "src/doubles/__init__.py"
    files[Path("compose.yaml")] = ROOT / DEPLOY / "compose.yaml"
    files[Path("model/final.pt")] = (checkpoint or DEFAULT_W256_CKPT).resolve(strict=True)
    return files


def write_stage(out, files, commit):
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    size = 0
    for rel, source in sorted(files.items()):
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        with dest.open("rb") as staged:
            hashes[rel.as_posix()] = hashlib.file_digest(staged, "sha256").hexdigest()
        size += dest.stat().st_size
    manifest = {"git_commit": commit, "file_count": len(hashes), "total_bytes": size, "files": hashes}
    (out / "STAGED.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def stage(out, checkpoint, model_version=None, model_label=None):
    out = out.absolute()
    if out.resolve() != out or ROOT.is_relative_to(out):
        raise ValueError(f"Unsafe staging destination: {out}")
    # Validate everything before touching the output folder (a bad call must not wipe a working bundle).
    # The server reads model/model.json next to the checkpoint so the staged copy keeps the model's
    # identity (the scoreboard keys games by model version).
    sys.path.insert(0, str(ROOT))
    from src.doubles.exhibition.service import DEFAULT_MODEL_LABEL, DEFAULT_MODEL_VERSION, DEFAULT_W256_CKPT
    default = checkpoint is None or checkpoint.resolve() == DEFAULT_W256_CKPT.resolve()
    meta = {"model_version": model_version or (DEFAULT_MODEL_VERSION if default else None),
            "label": model_label or (DEFAULT_MODEL_LABEL if default else None)}
    if not meta["model_version"] or not meta["label"]:
        raise ValueError("A custom --checkpoint needs --model-version and --model-label (the scoreboard keys games by them)")
    files = runtime_files(checkpoint)
    for source in files.values():
        resolved = source.resolve(strict=True)
        if resolved.is_relative_to(out) or out.is_relative_to(source):
            raise ValueError(f"Output overlaps staging input {source}")
        if source != files[Path("model/final.pt")] and not resolved.is_relative_to(ROOT):
            raise ValueError(f"Staging input resolves outside the repository: {source}")
    for tree in ("config", "src", "scripts", "data", "web", "vendor", "deploy", ".git", ".agent-docs"):
        if out.is_relative_to(ROOT / tree):
            raise ValueError(f"Output overlaps source tree {tree}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    kept_env = None
    if out.exists() and any(out.iterdir()):
        if out != DEFAULT_OUT and not (out / "STAGED.json").is_file():
            raise ValueError(f"Refusing to wipe an unrelated nonempty directory: {out}")
        # An operator's .env (secrets for compose) survives restaging.
        if (out / ".env").is_file():
            kept_env = (out / ".env").read_bytes()
        shutil.rmtree(out)
    result = write_stage(out, files, commit)
    if kept_env is not None:
        (out / ".env").write_bytes(kept_env)
    generated = {
        "model/model.json": json.dumps(meta, indent=2) + "\n",
        # Keep the runtime secret file (and stray env files) out of the Docker build context.
        ".dockerignore": ".env\n.env.*\n.verify-*\n",
    }
    for rel, text in generated.items():
        path = out / rel
        path.write_text(text, encoding="utf-8")
        result["files"][rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        result["file_count"] += 1
    result["model"] = meta
    (out / "STAGED.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Staged {result['file_count']} files, {result['total_bytes']} bytes at {out}", flush=True)


IMPORT_CHECK = """
import json, runpy, sys
from pathlib import Path
root = Path.cwd()
runpy.run_path(str(root / "scripts/run_exhibition_server.py"))
paths = {}
for name, module in sys.modules.copy().items():
    if name.split(".")[0] in {"config", "src", "scripts"}:
        path = Path(module.__file__).resolve()
        paths[name] = path.relative_to(root).as_posix()
print(json.dumps({"checked_imports": paths, "runtime": {n: sys.modules[n].__file__ for n in ("torch", "numpy")}}))
"""


def verify(out):
    python = [sys.executable, "-I", "-B"]
    env = os.environ.copy()
    for name in ("PYTHONPATH", "NODE_PATH", "NODE_OPTIONS", "SHOWDOWN_DIR"):
        env.pop(name, None)
    env["EXHIBITION_ADMIN_TOKEN"] = secrets.token_urlsafe(32)
    subprocess.run([*python, "-c", IMPORT_CHECK], cwd=out, env=env, check=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(dir=out, prefix=".verify-") as scratch:
        cmd = [*python, str(out / "scripts/run_exhibition_server.py"), "--port", str(port),
               "--db", str(Path(scratch) / "smoke.sqlite"), "--checkpoint", str(out / "model/final.pt"),
               "--device", "cpu", "--torch-threads", "2"]
        server = subprocess.Popen(cmd, cwd=out, env=env)
        try:
            deadline = time.monotonic() + 90
            while server.poll() is None:
                try:
                    with urlopen(base + "/api/health", timeout=2) as response:
                        if json.load(response)["ok"] is True:
                            break
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Staged server health check timed out")
                time.sleep(0.15)
            else:
                raise RuntimeError(f"Staged server exited before becoming healthy ({server.returncode})")
            smoke_cmd = [*python, str(out / DEPLOY / "smoke.py"), "--base", base,
                         "--admin-token=" + env["EXHIBITION_ADMIN_TOKEN"]]
            # One full Standard game, then a short Expert (search) game to prove its data is staged.
            for extra in ([], ["--kind", "expert", "--max-turns", "3"]):
                try:
                    result = subprocess.run(smoke_cmd + extra, cwd=out, env=env, timeout=300)
                except subprocess.TimeoutExpired:
                    raise TimeoutError("Staged smoke test timed out") from None
                if result.returncode:
                    raise RuntimeError(f"Staged smoke test failed {extra}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-version", help="required with a custom --checkpoint")
    parser.add_argument("--model-label", help="required with a custom --checkpoint")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    stage(args.out, args.checkpoint, args.model_version, args.model_label)
    if args.verify:
        verify(args.out.resolve())
