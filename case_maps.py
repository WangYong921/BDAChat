"""Render paired case results by saved instance ID. Never impute missing labels."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from Sgts import read_image, write_image

# BGR colours and original ordinal heat intensities
STYLES = {"no damage": ((0, 255, 0), 0.0), "minor damage": ((0, 255, 255), 0.2),
          "major damage": ((0, 165, 255), 0.4), "destroyed": ((0, 0, 255), 1.0)}


def render(tiles, instances, predictions, out, heat=False):
    tiles, instances, predictions, out = map(Path, (tiles, instances, predictions, out))
    meta = json.loads(instances.read_text(encoding="utf-8"))
    rows = json.loads(predictions.read_text(encoding="utf-8"))
    labels = {}
    for row in rows:
        key = str(row["id"])
        value = " ".join(row["response"].lower().replace("-", " ").strip(".! ").split())
        if key in labels or value not in STYLES:
            raise ValueError(f"Duplicate ID or unknown response for {key}")
        labels[key] = value
    expected = [r["id"] for block in meta.values() for r in block["instances"]]
    if len(set(expected)) != len(expected) or set(expected) != set(labels):
        raise ValueError(f"Expected {len(expected)} unique matching predictions, got {len(rows)}")
    for filename, block in meta.items():
        if Path(filename).name != filename:
            raise ValueError("Invalid tile name")
        img = read_image(tiles / filename)
        h, w = img.shape[:2]
        if [w, h] != block["size"]:
            raise ValueError(f"Size mismatch for {filename}")
        intensity = np.zeros((h, w), np.float32)
        for item in block["instances"]:
            color, level = STYLES[labels[item["id"]]]
            contour = np.asarray(item["contour"], np.int32).reshape(-1, 1, 2)
            if heat:
                x, y, dx, dy = cv2.boundingRect(contour)
                px, py = int(dx * 0.2), int(dy * 0.2)
                region = intensity[max(0, y-py):y+dy+py, max(0, x-px):x+dx+px]
                np.maximum(region, level, out=region)
            else:
                cv2.drawContours(img, [contour], -1, color, cv2.FILLED)
        if heat:
            blurred = cv2.GaussianBlur(intensity, (51, 51), 0)
            palette = cv2.applyColorMap((blurred * 255).astype(np.uint8), cv2.COLORMAP_JET)
            blended = cv2.addWeighted(img, 0.6, palette, 0.4, 0)
            img[blurred > 0] = blended[blurred > 0]
        write_image(out / (("heat_" if heat else "damage_") + filename), img)
    print(f"Rendered {len(meta)} blocks, {len(labels)} labeled contours")


def main(heat=False):
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("tiles", "instances", "predictions", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    render(**vars(ap.parse_args()), heat=heat)
