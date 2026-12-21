"""Offline bundle validation. No checkpoint imports, deserialization or network calls."""
import argparse
import hashlib
import json
from pathlib import Path

def check(path, info):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != info["bytes"]:
        raise ValueError(f"Missing or invalid asset {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != info["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")

def verify(root, name, info):
    if "files" not in info:
        check(root / name, info)
        return
    folder = root / name
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Invalid bundle directory")
    assets = info["files"]
    found = set()
    for path in folder.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Link or path outside bundle")
        if path.is_file():
            found.add(path.relative_to(folder).as_posix())
    if found != set(assets) or sum(v["bytes"] for v in assets.values()) != info["bytes"]:
        raise ValueError("Unexpected bundle contents")
    for rel, spec in assets.items():
        check(folder / rel, spec)
    if json.loads((folder / "release.json").read_bytes())["checkpoint_sha256"] != info["checkpoint_sha256"]:
        raise ValueError("Checkpoint identity mismatch")

if __name__ == "__main__":
    manifest = json.loads(Path(__file__).with_name("WEIGHT_MANIFEST.json").read_bytes())
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--only", choices=list(manifest), action="append")
    args = parser.parse_args()
    for name in args.only or manifest:
        verify(args.root, name, manifest[name])
        print("PASS", name, manifest[name]["bytes"])
