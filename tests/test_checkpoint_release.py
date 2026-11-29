import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.checkpoint_release import install, package, sha256


class CheckpointReleaseTests(unittest.TestCase):
    def test_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            source.mkdir()
            (source / "config.json").write_text(
                json.dumps({"env": "football", "task": "kick", "step": 1})
            )
            (source / "_METADATA").write_text("{}")
            (source / "manifest.ocdbt").write_bytes(b"fixture")
            archive = root / "checkpoint.tar.gz"
            entry = package(source, archive, "test-policy")
            output = install(archive, entry, root / "installed")
            self.assertEqual((output / "manifest.ocdbt").read_bytes(), b"fixture")
            with self.assertRaises(FileExistsError):
                install(archive, entry, root / "installed")
            archive.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                install(archive, entry, root / "other")

    def test_rejects_archive_traversal_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "unsafe.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                member = tarfile.TarInfo("../escape")
                member.size = 1
                tar.addfile(member, io.BytesIO(b"x"))
            entry = {"name": "test-policy", "sha256": sha256(archive), "files": {}}
            with self.assertRaises(ValueError):
                install(archive, entry, root / "installed")
            self.assertFalse((root / "escape").exists())
