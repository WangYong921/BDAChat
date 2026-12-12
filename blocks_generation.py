"""Tile an already co-registered pair. Preserve the paper code's column-first order."""
import argparse
import json
from pathlib import Path
from PIL import Image


def tile(pre, post, dest, size=1024):
    if size < 1:
        raise ValueError("Block size must be positive")
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Use an empty tile directory")
    records = []
    with Image.open(pre) as before, Image.open(post) as after:
        if before.size != after.size:
            raise ValueError("Pre and post images differ in size. Co-register them first.")
        dest.mkdir(exist_ok=True, parents=True)
        for x in range(0, before.width, size):
            for y in range(0, before.height, size):
                i = len(records) + 1
                box = (x, y, min(x + size, before.width), min(y + size, before.height))
                for phase, image in (("pre", before), ("post", after)):
                    image.crop(box).save(dest / f"block_{i}_{phase}_disaster.png")
                records.append({"block": i, "box": box})
    (dest / "tiles.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"{len(records)} tile pairs")
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pre", type=Path, required=True)
    ap.add_argument("--post", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()
    tile(args.pre, args.post, args.out, args.size)
