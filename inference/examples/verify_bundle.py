"""Verify files before allowing a checkpoint's Python modules to execute."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory.resolve()
    manifest = Path(__file__).resolve().parents[2] / "huggingface" / (root.name + ".manifest.json")
    expected = json.loads(manifest.read_bytes())
    for path in root.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise SystemExit("Unexpected link in bundle")
        if path.is_file() and path.relative_to(root).as_posix() not in expected:
            raise SystemExit("Unexpected file in bundle")
    for name, data in expected.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.stat().st_size != data["bytes"]:
            raise SystemExit("Invalid path or size")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != data["sha256"]:
            raise SystemExit("Digest mismatch")
    print(f"Verified {len(expected)} files")


if __name__ == "__main__":
    main()

