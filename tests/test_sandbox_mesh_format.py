import unittest
from unittest.mock import patch

from sandbox import sculta


class MeshFormatTests(unittest.TestCase):
    def test_rejects_paths_and_output_lists_before_invoking_cli(self):
        with patch.object(sculta, "eval_pipe") as evaluate:
            for fmt in ("glb,second.stl", "stl/sub.obj", "dir\\file.obj", "", "."):
                with self.subTest(fmt=fmt), self.assertRaises(ValueError):
                    sculta.export_mesh("part = box(1,2,3)", fmt)
            evaluate.assert_not_called()

    def test_normalizes_single_extension(self):
        def export(code, *, out, **kwargs):
            self.assertEqual(out.name, "part.stp")
            out.write_bytes(b"STEP")

        with patch.object(sculta, "eval_pipe", side_effect=export):
            self.assertEqual(sculta.export_mesh("p=box(1,1,1)", ".STP"), b"STEP")
