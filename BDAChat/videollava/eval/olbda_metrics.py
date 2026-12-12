"""CPU evaluation for archived OLBDA responses. No ML libraries required."""
import argparse
import json
from pathlib import Path

DAMAGE = ("no damage", "minor damage", "major damage", "destroyed")
DISASTER = ("earthquake", "flooding", "hurricane", "tsunami", "volcano", "wildfire")


def label(value, classes=DAMAGE, historical=False):
    text = (value or "").strip().lower().strip(".! ")
    if historical:
        # Match the order in the authors' confusion-matrix notebook.
        return next((name for name in classes if name in text), None)
    text = " ".join(text.replace("-", " ").replace("_", " ").split())
    return text if text in classes else None


def summarize(cm):
    n = len(cm)
    total = sum(map(sum, cm))
    if not total:
        raise ValueError("No scorable answers")
    p, r, f = [], [], []
    for i, row in enumerate(cm):
        tp = row[i]
        pred = sum(vec[i] for vec in cm)
        true = sum(row)
        p.append(tp / pred if pred else 0)
        r.append(tp / true if true else 0)
        f.append(2 * tp / (pred + true) if pred + true else 0)
    return dict(n=total, Acc=sum(cm[i][i] for i in range(n)) / total,
                MP=sum(p) / n, MR=sum(r) / n, MF1=sum(f) / n)


def evaluate(rows, classes=DAMAGE, historical=False):
    # Rows are true classes. The last column stores unrecognized responses.
    cm = [[0] * (len(classes) + 1) for _ in classes]
    skipped = 0
    for item in rows:
        gt = label(item["ground_truth"], classes, historical)
        pred = label(item["response"], classes, historical)
        if gt is None:
            raise ValueError(f"Unknown reference for ID {item.get('id')}")
        if pred is None and historical:
            skipped += 1
            continue
        cm[classes.index(gt)][classes.index(pred) if pred else -1] += 1
    return dict(**summarize(cm), unrecognized=sum(row[-1] for row in cm),
                excluded=skipped, matrix=cm, classes=classes)


def by_task(rows):
    if not rows:
        raise ValueError("No predictions")
    groups = {}
    counts = {}
    for row in rows:
        task = row.get("task")
        if task in ("case", "complex_reasoning"):
            counts[task] = counts.get(task, 0) + 1
            continue
        if task in ("question_answering", "damage_classification"):
            task = "damage_classification"
        elif task != "disaster_recognition":
            raise ValueError(f"Unsupported task {task}")
        if not isinstance(row.get("ground_truth"), str) or not row["ground_truth"].strip():
            raise ValueError(f"Missing reference for {task} ID {row.get('id')}")
        groups.setdefault(task, []).append(row)
    result = {key: evaluate(items, DISASTER if key == "disaster_recognition" else DAMAGE)
              for key, items in groups.items()}
    if counts:
        result["unscored"] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--historical-damage", action="store_true",
                        help="Use notebook keyword priority and exclude unparsed predictions")
    parser.add_argument("--first", type=int, help="Limit to first N raw rows before task selection")
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text(encoding="utf-8-sig"))[:args.first]
    if args.historical_damage:
        rows = [r for r in rows if r.get("task", "question_answering") in ("question_answering", "damage_classification")]
        result = evaluate(rows, historical=True)
    else:
        result = by_task(rows)
    print(json.dumps(result, indent=2))
