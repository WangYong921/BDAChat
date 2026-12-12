"""Extract paired crops from a pre-event mask, with stable IDs for map reconstruction."""
import argparse
import json
import re
from pathlib import Path
import cv2
import numpy as np


QUESTION = ("As a specialist in remote sensing analysis for disaster damage assessment, "
            "analyze a set of disaster before and after satellite images of a building. <video> \n"
            "Classify the level of damage experienced by the building in the second image. "
            "Choose from: No damage, Minor Damage, Major Damage, Destroyed.")


def read_image(path, flags=cv2.IMREAD_COLOR):
    a = cv2.imread(str(path), flags)
    if a is None:
        raise OSError(f"Cannot read {path}")
    return a


def write_image(path, image):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def prepare(tiles, masks, out, expand=0.8, min_area=0):
    tiles, masks, out = map(Path, (tiles, masks, out))
    if expand < 0 or min_area < 0:
        raise ValueError("Negative padding or area")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    pairs = sorted(tiles.glob("block_*_pre_disaster.png"))
    if not pairs:
        raise FileNotFoundError(f"No pre-event blocks under {tiles}")
    expected = {p.name.replace("_pre_", "_post_") for p in pairs}
    if expected != {p.name for p in tiles.glob("block_*_post_disaster.png")}:
        raise ValueError("Mismatched pre/post tile sets")
    missing = [p.name for p in pairs if not (masks / p.name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing masks, first is {missing[0]}")
    objects, questions = {}, []
    for path in pairs:
        block = int(re.fullmatch(r"block_(\d+)_pre_disaster\.png", path.name)[1])
        pre = read_image(path)
        post_path = path.with_name(path.name.replace("_pre_", "_post_"))
        post = read_image(post_path)
        mask = read_image(masks / path.name, cv2.IMREAD_GRAYSCALE)
        h, w = mask.shape
        if (h, w) != pre.shape[:2] or pre.shape != post.shape:
            raise ValueError(f"Unaligned mask or images for block {block}")
        binary = (mask > (0 if mask.max() <= 1 else 127)).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        instances = []
        for i, contour in enumerate(contours):
            if cv2.contourArea(contour) < min_area:
                continue
            key = f"{block}-{i}"
            rect = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.int32)
            x, y, dx, dy = cv2.boundingRect(rect)
            padx, pady = int(dx * expand), int(dy * expand)
            x1, y1 = max(0, x - padx), max(0, y - pady)
            x2, y2 = min(w, x + dx + padx), min(h, y + dy + pady)
            paths = []
            for name, image in (("pre", pre), ("post", post)):
                rel = f"crops/{block}/building_{i}_{name}.png"
                write_image(out / rel, image[y1:y2, x1:x2])
                paths.append(rel)
            instances.append(dict(id=key, contour=contour.reshape(-1, 2).tolist(),
                                  box=[x1, y1, x2, y2]))
            questions.append(dict(id=key, video=paths, task="case",
                                  conversations=[{"from": "human", "value": QUESTION}]))
        if post_path.name in objects:
            raise ValueError("Duplicate tile")
        objects[post_path.name] = {"size": [w, h], "instances": instances}
    if len({r["id"] for r in questions}) != len(questions):
        raise ValueError("Duplicate numeric block IDs")
    out.mkdir(exist_ok=True, parents=True)
    for name, data in [("olbda_qa.json", questions), ("instances.json", objects)]:
        (out / name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{len(objects)} blocks, {len(questions)} paired crops")
    return questions


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("tiles", "masks", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--expand", type=float, default=0.8)
    ap.add_argument("--min-area", type=float, default=0)
    args = ap.parse_args()
    prepare(**vars(args))
