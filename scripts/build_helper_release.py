"""Build a private-alpha portable ZIP using an allowlisted resource inventory.

Run with the PokemonChampBot Python. Build tools can be installed under
build/helper-build-tools so the working helper environment is not changed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import _path_setup  # noqa: F401
from config.regulation import REGULATION
from config.settings import SHOWDOWN_DIR
from config.showdown import chacha20_dir, showdown_commit
from src.battle_helper.version import __version__, READER_PROTOCOL

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--showdown", type=Path, default=SHOWDOWN_DIR, help="pinned engine (default: vendor/showdown-engine)")
    parser.add_argument("--node", type=Path, default=Path(shutil.which("node") or "node.exe"))
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--refresh-lock", action="store_true", help="explicitly update the reviewed runtime lock to this build environment")
    parser.add_argument("--label", default="", help="optional lowercase build label for a distinct ZIP filename")
    args = parser.parse_args()
    if args.label and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.label):
        parser.error("--label must be lowercase words separated by hyphens")
    tools = ROOT / "build/helper-build-tools"
    sys.path.insert(0, str(tools))
    stage = ROOT / "build/helper-release/stage"
    # Only generated staging content can ever be replaced by this builder.
    assert stage.resolve().is_relative_to((ROOT / "build/helper-release").resolve())
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    def copy(source, target):
        destination = stage / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    def tree(source, target, patterns=("*.js", "*.json", "LICENSE*", "COPYING*")):
        if not source.is_dir():
            raise FileNotFoundError(source)
        files = {p for pattern in patterns for p in source.rglob(pattern) if p.is_file()}
        for path in sorted(files):
            copy(path, Path(target) / path.relative_to(source))

    for name in ("engine_worker.js", "sim_support.js"):
        copy(ROOT / "tools/champions_engine" / name, "tools/champions_engine/" + name)
    for directory in ("sim", "data", "lib", "config"):
        tree(args.showdown / "dist" / directory, "vendor/showdown/dist/" + directory)
    tree(chacha20_dir(args.showdown), "vendor/showdown/node_modules/ts-chacha20")
    copy(args.showdown / "LICENSE", "vendor/showdown/LICENSE")
    copy(args.showdown / "package.json", "vendor/showdown/package.json")
    copy(args.node, "vendor/node.exe")
    observer = ROOT / "vendor/direct_reader/frida-server-17.17.0-android-x86_64"
    from src.cv_bridge.direct_observer_host import EXPECTED_HASH
    if digest(observer) != EXPECTED_HASH:
        raise ValueError("Observer binary does not match the pinned hash")
    copy(observer, "vendor/" + observer.name)
    # Mechanics/dex inputs are required offline. Usage snapshots are fetched
    # per user and must never be redistributed in the default portable build.
    for file in (f"champions_dex_{REGULATION.slug}.json", f"champions_dex_singles_{REGULATION.slug}.json"):
        copy(ROOT / "data/battle_helper" / file, "data/battle_helper/" + file)
    tree(ROOT / "src/cv_bridge/resources", "src/cv_bridge/resources", ("*.json",))
    tree(ROOT / "src/battle_helper/resources", "src/battle_helper/resources", ("*.json", "*-LICENSE.txt"))
    for file in ("direct_reader_agent.js", "direct_reader_memory.js", "direct_preview_identity.js"):
        copy(ROOT / "src/cv_bridge" / file, "src/cv_bridge/" + file)
    # Keep third-party usage/team snapshots in source development only. Their
    # redistribution has not been established for the direct-fetch release.
    copy(ROOT / "packaging/helper-server.json", "helper-server.json")
    copy(ROOT / "docs/HELPER_PORTABLE.md", "README.txt")
    copy(ROOT / "docs/HELPER_CLEAN_PC_SETUP.md", "HELPER_CLEAN_PC_SETUP.md")
    copy(ROOT / "docs/HELPER_CLEAN_PC_TROUBLESHOOTING.md", "HELPER_CLEAN_PC_TROUBLESHOOTING.md")

    # Lock the resolved runtime closure, not the unrelated training environment.
    from packaging.requirements import Requirement
    pending = ["poke-env", "numpy", "python-dotenv", "PySide6", "frida"]
    versions = {}
    while pending:
        name = pending.pop()
        dist = metadata.distribution(name)
        canonical = dist.metadata["Name"]
        if canonical in versions:
            continue
        versions[canonical] = dist.version
        for file in dist.files or ():
            if any(word in str(file).lower() for word in ("license", "copying", "notice")) and ".dist-info/" in str(file).replace("\\", "/"):
                source = Path(dist.locate_file(file))
                if source.is_file():
                    copy(source, Path("licenses") / canonical / str(file).replace("\\", "/"))
        for requirement in dist.requires or ():
            req = Requirement(requirement)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                pending.append(req.name)
    lock = "\n".join(f"{name}=={version}" for name, version in sorted(versions.items())) + "\n"
    lock_path = ROOT / "packaging/requirements-helper-windows.lock"
    if args.refresh_lock:
        lock_path.write_text(lock, encoding="utf-8")
    elif not lock_path.is_file() or lock_path.read_text(encoding="utf-8") != lock:
        raise RuntimeError("Runtime versions differ from packaging/requirements-helper-windows.lock. Use the locked build environment, or explicitly review and --refresh-lock.")
    (stage / "requirements-runtime.lock").write_text(lock, encoding="utf-8")
    hashes = {p.relative_to(stage).as_posix(): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    if any(name.startswith(("data/battle_helper/champions_battle_data_", "teams/meta/",
                            "teams/opponents/", "teams/sources/")) for name in hashes):
        raise RuntimeError("Third-party usage snapshot entered the portable stage")
    # Include dirty/untracked implementation content in the build identity.
    source_hashes = {p.relative_to(ROOT).as_posix(): digest(p) for base in ("src", "config", "tools/champions_engine", "packaging") for p in sorted((ROOT / base).rglob("*")) if p.is_file() and p.suffix in {".py", ".js", ".json", ".spec"} and "__pycache__" not in p.parts}
    build_id = hashlib.sha256(json.dumps([hashes, source_hashes], sort_keys=True).encode()).hexdigest()
    def git(*cmd, cwd=ROOT):
        return subprocess.check_output(["git", "-c", f"safe.directory={cwd.resolve().as_posix()}", *cmd], cwd=cwd, text=True).strip()
    manifest = {"version": __version__, "build_id": build_id, "reader_protocol": READER_PROTOCOL,
                "git_commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
                "showdown_commit": showdown_commit(args.showdown),
                "showdown_dirty": bool((args.showdown / ".git").exists() and git("status", "--porcelain", cwd=args.showdown)),
                "python": sys.version.split()[0], "node": subprocess.check_output([str(args.node), "--version"], text=True).strip(),
                "build_tools": {name: metadata.version(name) for name in ("pyinstaller", "pyinstaller-hooks-contrib", "setuptools", "packaging")},
                "format_id": REGULATION.doubles_format, "dependencies": versions, "resource_sha256": hashes,
                "source_sha256": source_hashes,
                "third_party_usage_policy": "omitted; fetched directly into per-user bounded cache",
                "release_status": "private-alpha; redistribution review pending"}
    (stage / "release-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.stage_only:
        print(stage)
        return
    env = dict(os.environ, PYTHONPATH=str(tools))
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(ROOT / "dist"),
                    "--workpath", str(ROOT / "build/helper-release/build"), str(ROOT / "packaging/helper.spec")], cwd=ROOT, env=env, check=True)
    bundle = ROOT / "dist/PokemonChampHelper"
    for name in ("README.txt", "HELPER_CLEAN_PC_SETUP.md", "HELPER_CLEAN_PC_TROUBLESHOOTING.md"):
        shutil.copy2(stage / name, bundle / name)
    label = f"-{args.label}" if args.label else ""
    output = ROOT / "dist" / f"PokemonChampHelper-{__version__}{label}-windows-x64.zip"
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for p in sorted(bundle.rglob("*")):
            if p.is_file():
                archive.write(p, p.relative_to(bundle.parent))
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{digest(output)}  {output.name}\n", encoding="ascii"
    )
    print(output)


if __name__ == "__main__":
    main()
