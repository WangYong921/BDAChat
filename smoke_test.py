"""Exercise the data interfaces using synthetic geometry and explicitly simulated responses."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
from PIL import Image

from blocks_generation import tile
from Sgts import prepare
from case_maps import render
from check_dataset import check

sys.path.insert(0, str(Path(__file__).parent / "BDAChat/videollava/eval"))
from olbda_metrics import by_task, evaluate
from eval import load_local_dataset


class TestPipeline(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, tiles, masks, data = (root / s for s in ("test.png", "tiles", "masks", "eval"))
            Image.new("RGB", (95, 54)).save(source)
            self.assertEqual(len(tile(source, source, tiles, 64)), 2)
            masks.mkdir()
            for f in tiles.glob("*_pre_disaster.png"):
                im = cv2.imread(str(f), 0)
                im[5:15, 5:15] = 255
                self.assertTrue(cv2.imwrite(str(masks / f.name), im))
            rows = prepare(tiles, masks, data)
            self.assertEqual(len(rows), 2)
            manifest = data / "olbda_qa.json"
            result = check(manifest, data, decode=True)
            self.assertEqual((result["unique"], result["missing"], result["invalid_rows"]), (4, [], []))
            self.assertEqual(len(load_local_dataset(str(data), "olbda_qa")), 2)
            predictions = root / "responses.json"
            meta = data / "instances.json"
            responses = [dict(id=r["id"], response="Destroyed" if i == 0 else "No damage")
                         for i, r in enumerate(rows)]
            predictions.write_text(json.dumps(responses[::-1]), encoding="utf-8")
            for heat in [False, True]:
                render(tiles, meta, predictions, root / "maps", heat=heat)
            self.assertEqual(len(list((root / "maps").glob("*.png"))), 4)
            mapped = cv2.imread(str(root / "maps/damage_block_1_post_disaster.png"))
            self.assertEqual(mapped[9, 9].tolist(), [0, 0, 255])
            for bad in [responses[:1], [responses[0], responses[0]],
                        [responses[0], dict(id=responses[1]["id"], response="unclear")]]:
                predictions.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    render(tiles, meta, predictions, root / "maps")
            self.assertEqual(check(manifest, tiles)["missing_unique"], 4)

    def test_metrics(self):
        rows = [dict(task="question_answering", response=x, ground_truth=x)
                for x in ["no damage", "minor damage", "major damage", "destroyed"]]
        self.assertEqual(by_task(rows)["damage_classification"]["MF1"], 1.0)
        rows.append(dict(task="question_answering", response="unclear", ground_truth="destroyed"))
        self.assertEqual(evaluate(rows)["Acc"], 0.8)
        self.assertEqual(evaluate(rows, historical=True)["excluded"], 1)
        self.assertEqual(by_task([{"task": "case", "ground_truth": None}]), {"unscored": {"case": 1}})


if __name__ == "__main__":
    unittest.main()
