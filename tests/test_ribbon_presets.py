from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lute_bowl.ribbon_presets import load_presets, save_preset


class RibbonPresetTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "output" / "ribbon_bowl_presets.json"

    def test_create_and_update_named_presets(self):
        self.assertEqual(load_presets(self.path), {})
        save_preset(self.path, "oud", {"ribs": 13, "custom": True})
        save_preset(self.path, "lavta", {"ribs": 9})
        save_preset(self.path, "lavta", {"ribs": 11})
        self.assertEqual(load_presets(self.path), {
            "oud": {"ribs": 13, "custom": True},
            "lavta": {"ribs": 11},
        })

    def test_invalid_collection_survives_save(self):
        self.path.parent.mkdir()
        for contents in (b'{"unfinished":', b'[]', b'{"bad": null}', b'\xff'):
            with self.subTest(contents=contents):
                self.path.write_bytes(contents)
                with self.assertRaises(ValueError):
                    save_preset(self.path, "new", {})
                self.assertEqual(self.path.read_bytes(), contents)

    def test_failed_replace_preserves_file_and_cleans_up(self):
        save_preset(self.path, "oud", {})
        original = self.path.read_bytes()
        files = set(self.path.parent.iterdir())
        with patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                save_preset(self.path, "lavta", {})
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(set(self.path.parent.iterdir()), files)
