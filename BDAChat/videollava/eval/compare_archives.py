"""Recheck the comparison from five archived predictions, without inferring model names from sort order."""
import argparse
import json
from pathlib import Path
if __package__:
    from .olbda_metrics import evaluate, by_task, DAMAGE, label
else:
    from olbda_metrics import evaluate, by_task, DAMAGE, label


def benchmark(folder):
    experiments = [
        ("Qwen2.5", "qwen2.5_12000.json"),
        ("InternVL3", "internvl312000.json"),
        ("Video-LLaVA", "Video-LLaVA-7B_*True.json"),
        ("TEOChat", "teochat-7B_*True.json"),
        ("BDAChat", "teochat-7B40_*True.json"),
    ]
    outputs = {}
    common = None
    for name, pattern in experiments:
        files = list(folder.glob(pattern))
        if len(files) != 1:
            raise ValueError(f"{pattern}: need exactly one match, got {len(files)}")
        rows = json.loads(files[0].read_text(encoding="utf-8-sig"))
        identifiers = [(r["id"], r["disaster"], r["ground_truth"]) for r in rows]
        if len(rows) != 12000 or (common is not None and common != identifiers):
            raise ValueError(f"Different reference set or order for {name}")
        common = identifiers
        damage = rows[:6000] if name in {"Qwen2.5", "InternVL3"} else [
            r for r in rows if r["task"] == "question_answering"]
        if len(damage) != 6000 or any(label(r["ground_truth"]) is None for r in damage):
            raise ValueError(f"Check the damage split for {name}")
        parsed = [dict(r, response=label(r["response"], DAMAGE, historical=True) or "unknown")
                  for r in damage]
        outputs[name] = dict(file=files[0].name, historical=evaluate(damage, historical=True),
                             all_answers=evaluate(parsed))
        if name == "BDAChat":
            tasks = by_task(rows)
            if tasks.get("disaster_recognition", {}).get("n") != 6000:
                raise ValueError("Expected 6000 disaster-recognition answers")
            outputs[name]["disaster"] = tasks["disaster_recognition"]
    return outputs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    opt = ap.parse_args()
    outputs = benchmark(opt.folder)
    opt.out.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    print("model  scored  excluded  historical_MF1  all_6000_MF1")
    for model, result in outputs.items():
        a, b = result["historical"], result["all_answers"]
        print(model, a["n"], a["excluded"], round(a["MF1"], 4), round(b["MF1"], 4))
