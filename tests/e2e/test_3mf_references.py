import struct
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

from helpers import inspect_3mf


def thumbnail():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", 256, 256, 8, 0, 0, 0, 0)
    rows = (b"\0" + bytes(range(256))) * 256
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def inspect(components, item="2"):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.3mf"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            z.writestr("_rels/.rels", '<R><Relationship Target="3D/3dmodel.model"/><Relationship Target="Metadata/plate_1.png"/></R>')
            z.writestr("3D/3dmodel.model", f"""
                <model unit="millimeter"><resources>
                <object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/>
                <vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices>
                <triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh></object>
                <object id="2"><components>{components}</components></object>
                </resources><build><item objectid="{item}"/></build></model>""")
            z.writestr("Metadata/model_settings.config", "<config/>")
            z.writestr("Metadata/Slic3r_PE_model.config", "<config/>")
            z.writestr("Metadata/project_settings.config", "{}")
            z.writestr("Metadata/plate_1.json", "{}")
            z.writestr("Metadata/plate_1.png", thumbnail())
        return inspect_3mf(path)


class BuildGraphTests(unittest.TestCase):
    def test_shared_mesh_instances_contribute_to_bounds(self):
        refs = '<component objectid="1"/><component objectid="1" transform="1 0 0 0 1 0 0 0 1 5 0 0"/>'
        self.assertEqual(inspect(refs)["size"], [6, 1, 0])

    def test_bad_references_cannot_fall_back_to_resource_bounds(self):
        valid = '<component objectid="1"/>'
        for target, refs in [("9", valid), ("2", valid + '<component objectid="9"/>'),
                             ("2", valid + '<component objectid="2"/>'), ("2", "")]:
            with self.subTest(target=target, refs=refs), self.assertRaisesRegex(AssertionError, "3MF"):
                inspect(refs, target)
