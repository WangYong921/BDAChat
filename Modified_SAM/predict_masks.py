"""Run a full Modified SAM state dictionary on building or road imagery."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from networks.sam_adapter import build_sam_vit_b_adapter_linknet as adapter
from networks.sam_lora96_96 import build_sam_vit_b_adapter_linknet_lora96_96 as lora
from networks.sam_multi_lora import build_sam_vit_b_adapter_linknet_multi_lora as multi


def load_model(weights, name, size, device):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    learned_size = state["enc.pos_embed"].shape[1] * 16
    if size and size != learned_size:
        raise ValueError(f"Checkpoint expects {learned_size}, requested {size}")
    builder = {"b_adapter_sam": adapter, "b_adapter_sam_lora96_96": lora,
               "b_adapter_sam_multi_lora32": multi, "b_adapter_sam_multi_lora": multi}
    model, _ = builder[name.removesuffix("_sp24")](None, image_size=learned_size)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device), learned_size


def scores(pred, truth):
    tp = np.count_nonzero(pred & truth)
    a, b = np.count_nonzero(pred), np.count_nonzero(truth)
    return [tp / max(a, 1), tp / max(b, 1), 2 * tp / max(a + b, 1),
            tp / max(a + b - tp, 1)]


def main(kind):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--name", default="b_adapter_sam_multi_lora32_sp24")
    ap.add_argument("--val_img_dir", type=Path, required=True)
    ap.add_argument("--val_gt_dir", type=Path)
    ap.add_argument("--viz_dir", type=Path, required=True)
    ap.add_argument("--image_size", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pattern", help="Glob override for other naming conventions")
    args = ap.parse_args()
    patterns = [args.pattern] if args.pattern else (
        ["*_pre_disaster.png"] if kind == "building" else ["*_post_disaster.png", "*_sat.jpg"])
    images = sorted(p for pat in patterns for p in args.val_img_dir.glob(pat) if p.is_file())
    if not images:
        ap.error(f"No matching {kind} images under {args.val_img_dir}")
    if args.viz_dir.resolve() in [p.resolve() for p in (args.val_img_dir, args.val_gt_dir) if p]:
        ap.error("Choose an output directory separate from images and references")
    model, size = load_model(args.weights, args.name, args.image_size, args.device)
    args.viz_dir.mkdir(exist_ok=True, parents=True)
    rows = []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            raise OSError(path)
        h, w = img.shape[:2]
        x = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(x.transpose(2, 0, 1).astype(np.float32) / 255.0 * 3.2 - 1.6)
        with torch.no_grad():
            pred = model(x.unsqueeze(0).to(args.device)).squeeze().cpu().numpy() > 0.5
        full = cv2.resize(pred.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        name = path.name.replace("_sat.jpg", "_mask.png")
        name = Path(name).with_suffix(".png").name
        if not cv2.imwrite(str(args.viz_dir / name), full * 255):
            raise OSError(name)
        if args.val_gt_dir:
            gt_path = args.val_gt_dir / name
            gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if gt is None:
                raise FileNotFoundError(gt_path)
            gt = cv2.resize(gt, (size, size), interpolation=cv2.INTER_NEAREST)
            rows.append([path.name, *scores(pred, gt > 0)])
    if rows:
        with (args.viz_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_name", "precision", "recall", "f1_score", "iou"])
            writer.writerows(rows)
    print(f"{kind}: {len(images)} masks at native resolution, model input {size}, {len(rows)} scored")


if __name__ == "__main__":
    raise SystemExit("Use test_build.py or test_road.py")
