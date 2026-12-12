"""Regression tests for the independently runnable parts of BDAChat."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "BDAChat" / "videollava" / "eval")]

from blocks_generation import tile
from olbda_metrics import by_task, evaluate


class OfflineTests(unittest.TestCase):
    def test_paired_edge_tiles(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            before, after = root / "pre.png", root / "post.png"
            for filename, color in [(before, "blue"), (after, "red")]:
                Image.new("RGB", (95, 78), color).save(filename)
            dest = root / "tiles"
            tile(before, after, dest, 64)
            meta = json.loads((dest / "tiles.json").read_text(encoding="utf-8"))
            self.assertEqual([row["box"] for row in meta], [
                [0, 0, 64, 64], [0, 64, 64, 78], [64, 0, 95, 64], [64, 64, 95, 78]])
            for phase, rgb in [("pre", (0, 0, 255)), ("post", (255, 0, 0))]:
                with Image.open(dest / f"block_4_{phase}_disaster.png") as img:
                    self.assertEqual(img.size, (31, 14))
                    self.assertEqual(img.getpixel((0, 0)), rgb)
            with self.assertRaises(FileExistsError):
                tile(before, after, dest, 64)
            Image.new("RGB", (96, 78)).save(after)
            with self.assertRaises(ValueError):
                tile(before, after, root / "mismatched", 64)

    def test_fixed_denominators(self):
        rows = [dict(task="question_answering", ground_truth=x, response=x)
                for x in ["no damage", "minor damage", "major damage", "destroyed"]]
        rows.append(dict(task="question_answering", ground_truth="destroyed", response="unclear"))
        damage = by_task(rows)["damage_classification"]
        self.assertEqual((damage["n"], damage["unrecognized"], damage["Acc"]), (5, 1, 0.8))
        self.assertAlmostEqual(damage["MF1"], (3 + 2 / 3) / 4)
        legacy = evaluate(rows, historical=True)
        self.assertEqual((legacy["n"], legacy["excluded"]), (4, 1))

    def test_labeled_rows_cannot_disappear(self):
        for task in ("question_answering", "damage_classification", "disaster_recognition", "unknown"):
            for missing in (None, " ", ""):
                with self.subTest(task=task, missing=missing), self.assertRaises(ValueError):
                    by_task([dict(task=task, id="42", response="Destroyed", ground_truth=missing)])
        with self.assertRaises(ValueError):
            by_task([dict(task="question_answering", response="Destroyed")])
        self.assertEqual(by_task([{"task": "case"}]), {"unscored": {"case": 1}})

    def test_disaster_scores_are_separate(self):
        rows = [dict(task="disaster_recognition", ground_truth=x, response=x)
                for x in ["earthquake", "flooding", "hurricane", "tsunami", "volcano", "wildfire"]]
        rows.append(dict(task="question_answering", ground_truth="minor damage", response="major damage"))
        result = by_task(rows)
        self.assertEqual(result["disaster_recognition"]["MF1"], 1.0)
        self.assertEqual(result["damage_classification"]["Acc"], 0.0)

    def test_table2_checks_the_summary(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for i in [1, 2, 5, 6, 7, 8]:
                row = ",".join(["0.5"] * 12)
                (root / f"metrics{i}.csv").write_text(f"header\n{row}\n{row}\n", encoding="utf-8")
            cmd = [sys.executable, str(ROOT / "analysis" / "check_table2.py"), work]
            table = json.loads(subprocess.check_output(cmd))
            self.assertEqual(table["Overall"]["n"], 1)
            for bad in ("0.1", "nan"):
                (root / "metrics5.csv").write_text(
                    f"header\nrow,0.5,0.5,0.5,0.5\nend,{bad},0.5,0.5,0.5\n", encoding="utf-8")
                self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
