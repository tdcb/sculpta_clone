"""Exercise the Python helper against the bundled Node/WASM CLI."""
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from sandbox.sculta import eval_pipe


@unittest.skipUnless(shutil.which("node"), "requires Node.js")
class PreviewTests(unittest.TestCase):
    def test_out_png_matches_render(self):
        cli = Path(__file__).resolve().parents[1] / "bin" / "sculta.mjs"
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.png"
            image = Path(tmp) / "part.PNG"
            mesh = Path(tmp) / "part.glb"
            code = "p = box(1,2,3)"
            for scene in (True, False):
                opts = dict(scene=scene, size=192, view="iso", bin_path=cli)
                eval_pipe(code, render=ref, **opts)
                for out in (image, f"{mesh}, {image}"):
                    eval_pipe(code, out=out, **opts)
                    data = image.read_bytes()
                    self.assertEqual(struct.unpack(">II", data[16:24]), (192, 192))
                    self.assertEqual(data, ref.read_bytes())
                    image.unlink()
