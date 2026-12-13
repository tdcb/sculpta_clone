import struct
import unittest
import zlib

from helpers import inspect_png_bytes


def colors(kind, pixels, palette=None, alpha=None):
    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, kind, 0, 0, 0))
    if palette:
        data += chunk(b"PLTE", palette)
    if alpha:
        data += chunk(b"tRNS", alpha)
    data += chunk(b"IDAT", zlib.compress(b"\0" + pixels)) + chunk(b"IEND", b"")
    return inspect_png_bytes(data)["distinct_colors_sampled"]


class PreviewColors(unittest.TestCase):
    def test_alpha_affects_visibility(self):
        self.assertEqual(colors(6, bytes([255, 0, 0, 0, 0, 255, 0, 0])), 1)
        self.assertEqual(colors(6, bytes([0, 0, 0, 0, 0, 0, 0, 255])), 2)
        self.assertEqual(colors(4, bytes([0, 0, 255, 0])), 1)

    def test_palette_entries_not_indices_determine_colors(self):
        self.assertEqual(colors(3, bytes([0, 1]), bytes(6)), 1)
        palette = bytes([255, 0, 0, 0, 255, 0])
        self.assertEqual(colors(3, bytes([0, 1]), palette, bytes([0, 0])), 1)
        self.assertEqual(colors(3, bytes([0, 1]), palette), 2)
        with self.assertRaisesRegex(AssertionError, "palette"):
            colors(3, bytes([0, 2]), palette)
