"""Fetch a pinned Rust GNU toolchain into workspace tmp, without global setup.

Official release components are SHA-256 checked against the HTTPS channel
manifest. No rustup, shell installer, PATH modification or administrator setup.
"""
import hashlib
import json
from pathlib import Path
import shutil
import ssl
import tarfile
import tomllib
import urllib.request

import certifi

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.90.0"
TARGET = "x86_64-pc-windows-gnu"
OUT = ROOT / "tmp/selfplay-rust-toolchain-1.90.0"


def fetch(url, path):
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=60, context=context) as response, path.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "channel.toml"
    if not manifest_path.exists():
        fetch(f"https://static.rust-lang.org/dist/channel-rust-{VERSION}.toml", manifest_path)
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for component in ("rustc", "rust-std", "rust-mingw"):
        ref = manifest["pkg"][component]["target"][TARGET]
        url, sha = ref["xz_url"], ref["xz_hash"]
        path = OUT / url.rsplit("/", 1)[1]
        if not path.exists():
            print(f"Downloading {component}", flush=True); fetch(url, path)
        actual = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        if actual != sha:
            raise ValueError(f"Checksum mismatch: {component}")
        with tarfile.open(path) as archive:
            base = OUT / "unpacked"
            base.mkdir(exist_ok=True)
            for member in archive.getmembers():
                dest = (base / member.name).resolve()
                if not dest.is_relative_to(base.resolve()) or not (member.isfile() or member.isdir()):
                    raise ValueError("Unsafe toolchain archive member")
            archive.extractall(base, filter="data")
        package = base / path.name.removesuffix(".tar.xz")
        names = (package / "components").read_text().splitlines()
        for name in names:
            shutil.copytree(package / name, OUT / "runtime", dirs_exist_ok=True)
        rows.append({"component": component, "url": url, "sha256": sha, "bytes": path.stat().st_size})
        print(f"Installed workspace {component}", flush=True)
    record = {"version": VERSION, "target": TARGET, "components": rows,
              "compiler": str(OUT / "runtime/bin/rustc.exe"),
              "channel_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              "documentation": "https://forge.rust-lang.org/infra/other-installation-methods.html"}
    (OUT / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
