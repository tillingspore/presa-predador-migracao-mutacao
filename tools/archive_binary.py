"""Preserve a binary before rebuilding it, once per SHA-256 digest."""
from pathlib import Path
import hashlib
import shutil
import sys


def archive(path):
    path = Path(path)
    if not path.is_file():
        return
    destination = path.parent / "archive"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{path.name}-{hashlib.sha256(path.read_bytes()).hexdigest()[:16]}"
    if not target.exists():
        shutil.copy2(path, target)


if __name__ == "__main__":
    archive(sys.argv[1])
