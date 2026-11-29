"""Package real checkpoints and install hash-verified archives without loading JAX."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "artifacts/checkpoints-v1.json"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(source: Path, archive: Path, name: str) -> dict:
    meta = json.loads((source / "config.json").read_text())
    if (
        not (source / "_METADATA").is_file()
        or not (source / "manifest.ocdbt").is_file()
    ):
        raise ValueError("source is not a complete Orbax checkpoint directory")
    files = sorted(p for p in source.rglob("*") if p.is_file())
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("checkpoint symlinks are not supported")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as tar:
        for path in files:
            tar.add(
                path,
                arcname=str(Path(name) / path.relative_to(source)),
                recursive=False,
            )
    return {
        "name": name,
        "archive": archive.name,
        "sha256": sha256(archive),
        "size_bytes": archive.stat().st_size,
        "env": meta["env"],
        "task": meta["task"],
        "step": meta["step"],
        "training_seed": meta.get("seed"),
        "files": {str(p.relative_to(source)): sha256(p) for p in files},
    }


def install(archive: Path, entry: dict, destination: Path) -> Path:
    if sha256(archive) != entry["sha256"]:
        raise ValueError("archive SHA-256 does not match the manifest")
    target = destination / entry["name"]
    if target.exists():
        raise FileExistsError(f"refusing to replace {target}")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                path = Path(member.name)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or not path.parts
                    or path.parts[0] != entry["name"]
                    or not (member.isfile() or member.isdir())
                ):
                    raise ValueError("archive has unsafe or unexpected members")
            tar.extractall(staging, filter="data")
        checkpoint = staging / entry["name"]
        actual = {
            str(p.relative_to(checkpoint)): sha256(p)
            for p in checkpoint.rglob("*")
            if p.is_file()
        }
        if actual != entry["files"]:
            raise ValueError("extracted files differ from the manifest")
        shutil.move(str(checkpoint), target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("package")
    pack.add_argument("--source", type=Path, required=True)
    pack.add_argument("--archive", type=Path, required=True)
    pack.add_argument("--name", required=True)
    fetch = commands.add_parser("install")
    fetch.add_argument("--archive", type=Path, required=True)
    fetch.add_argument("--name", required=True)
    fetch.add_argument("--destination", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("name must be one path component")
    if args.command == "package":
        print(json.dumps(package(args.source, args.archive, args.name), indent=2))
    else:
        manifest = json.loads(MANIFEST.read_text())
        entries = [e for e in manifest["checkpoints"] if e["name"] == args.name]
        if len(entries) != 1:
            parser.error("checkpoint name is absent or ambiguous in manifest")
        print(install(args.archive, entries[0], args.destination))


if __name__ == "__main__":
    main()
