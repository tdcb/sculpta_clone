import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sandbox import sculta


class StagingTests(unittest.TestCase):
    def test_noexec_copies_do_not_replace_another_binary(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sculta, "_FALLBACKS", {}):
            root = Path(tmp)
            shared = root / "sculta"
            shared.write_bytes(b"unrelated")
            first, second = root / "one", root / "two"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            with patch.object(tempfile, "tempdir", tmp), patch.object(
                sculta, "_is_runnable", side_effect=lambda path: path.parent != root
            ):
                one = sculta.find_binary(first)
                two = sculta.find_binary(second)
                self.assertEqual(one, sculta.find_binary(first))
                self.assertEqual(Path(one).read_bytes(), b"first")
                self.assertEqual(Path(two).read_bytes(), b"second")
                self.assertEqual(shared.read_bytes(), b"unrelated")
            for work in sculta._FALLBACKS.values():
                work.cleanup()

    def test_failed_probe_cleans_up_the_copy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(tempfile, "tempdir", tmp):
            source = Path(tmp) / "source"
            source.touch()
            with patch.object(sculta, "_is_runnable", return_value=False):
                self.assertIsNone(sculta._ensure_executable(source))
            self.assertEqual(list(Path(tmp).iterdir()), [source])
