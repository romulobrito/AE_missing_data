"""Standalone output allocation tests; no scientific dependencies required."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_output import reserve_output_directory


class OutputDirectoryTests(unittest.TestCase):
    def test_new_nested_directory(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "nested" / "run"
            self.assertEqual(reserve_output_directory(path), path)
            self.assertTrue(path.is_dir())

    def test_existing_empty_directory(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileExistsError):
                reserve_output_directory(root)

    def test_existing_artifacts_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            marker = Path(root) / "best_model.pth"
            marker.write_bytes(b"historical")
            with self.assertRaises(FileExistsError):
                reserve_output_directory(root)
            self.assertEqual(marker.read_bytes(), b"historical")

    def test_existing_file(self):
        with tempfile.TemporaryDirectory() as root:
            marker = Path(root) / "run"
            marker.write_bytes(b"historical")
            with self.assertRaises(FileExistsError):
                reserve_output_directory(marker)
            self.assertEqual(marker.read_bytes(), b"historical")

    def test_existing_symlink(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            link = path / "link"
            link.symlink_to(path / "missing", target_is_directory=True)
            with self.assertRaises(FileExistsError):
                reserve_output_directory(link)
            self.assertTrue(link.is_symlink())
