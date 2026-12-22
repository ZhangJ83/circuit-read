"""Synthetic regressions for the CircuitRead inference package. Run as a script."""

from types import SimpleNamespace
from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image, ImageOps

folder = Path(__file__).resolve().parent
if (folder.parent / "circuitread_universal").exists():
    sys.path.insert(0, str(folder.parent / "circuitread_universal"))
else:
    import setup15

from banks import inline_headers, connected_rows
from monochrome_front import canonical_canvas
from identity import pin_progressions
from rail_solver import link_labels


class GeometryChecks(unittest.TestCase):
    def test_polarity(self):
        light = Image.new("L", (100, 90), 245)
        light.paste(18, (20, 25, 55, 40))
        self.assertIs(canonical_canvas(light), light)
        self.assertEqual(
            canonical_canvas(ImageOps.invert(light)).tobytes(), light.tobytes()
        )
        light.paste(12, (1, 1, 99, 89))
        self.assertIs(canonical_canvas(light), light)

    def test_contacts(self):
        # Repeated stiffened lead ends and two sets of printed captions.
        ink = np.zeros((240, 480), np.uint8)
        for y in range(40, 220, 30):
            ink[y - 1 : y + 2, 40:400] = 1
            for x in (40, 336):
                ink[y - 3 : y + 4, x : x + 13] = 1
                ink[y - 18 : y - 4, x + 31 : x + 39] = 1

        def find(m):
            return inline_headers(dict(scale=SimpleNamespace(char_h=18), strong_ink=m))

        for page in [ink, ink.T]:
            headers = find(page)["terminal_rows"]
            self.assertEqual([len(b["stems"]) for b in headers], [6, 6])
            groups = [[s["wire_group"] for s in b["stems"]] for b in headers]
            self.assertEqual(groups[0], groups[1])
            self.assertEqual(len(set(groups[0])), 6)
        # Remove end markers while keeping both rows of glyphs.
        for y in range(40, 220, 30):
            ink[y - 3 : y + 4, 40:400] = 0
            ink[y - 1 : y + 2, 40:400] = 1
        self.assertIsNone(find(ink))

    def test_continuity(self):
        page = np.full((200, 240), 235, np.uint8)
        page[30:133, 180] = 0
        for y in [60, 100, 132]:
            page[y, 50:181] = 0
        page[132, 80:85] = 235

        def groups(gray):
            terms = [
                dict(xy=[x, y], wire_group=None)
                for y in [60, 100, 132]
                for x in [50, 140]
            ]
            scale = SimpleNamespace(char_h=16, stroke_w=2, bg_level=235, bg_mad=0)
            connected_rows(
                dict(scale=scale, gray=gray),
                [dict(transposed=False, stems=terms)],
                [dict(x=180, y=30, group=42)],
            )
            return [t["wire_group"] for t in terms]

        self.assertEqual(groups(page), [42, 42, 42, 42, None, None])
        page[75:82, 180] = 235
        self.assertEqual(groups(page), [None] * 6)

    def test_pin_row(self):
        for values, expected in [
            (["8", "6", None, "2"], ["8", "6", "4", "2"]),
            (["1", "3", "7", "9"], ["1", "3", "7", "9"]),
        ]:
            row = [dict(xy=[15, 20 * i], pin_text=s) for i, s in enumerate(values)]
            pin_progressions([dict(stems=row)], 14)
            self.assertEqual([t["pin_text"] for t in row], expected)

    def test_frame_labels(self):
        for x, y, merge in [
            ("BUS_A", "OUT", True),
            ("CLK", "~{CLK}", False),
            ("P+", "P-", False),
            ("+1V", "+2V", False),
        ]:
            names = {1: "#wire-1", 2: x, 3: y}
            scopes = {2: "global", 3: "global"}
            link_labels(names, scopes, {1: {x, y}, 2: {x}, 3: {y}}, [])
            self.assertEqual(names[2] == names[3], merge)


if __name__ == "__main__":
    unittest.main()
