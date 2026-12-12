"""Check a local OLBDA release without loading GPU packages."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def check(manifest, root, decode=False):
    root, manifest = Path(root), Path(manifest)
    raw = manifest.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty JSON list")
    refs, tasks, bad = collections.Counter(), collections.Counter(), []
    for i, row in enumerate(rows):
        paths = row.get("video")
        turns = row.get("conversations")
        if (not isinstance(paths, list) or len(paths) != 2 or
                not all(isinstance(p, str) and p for p in paths) or
                not isinstance(turns, list) or not turns or
                not all(isinstance(t.get("value"), str) for t in turns) or
                "<video>" not in turns[0]["value"] or not row.get("task") or
                ("id" not in row and row.get("task") == "case")):
            bad.append(i)
            continue
        tasks[row["task"]] += 1
        if paths[0] == paths[1] or "_post." in paths[0] or "_pre." in paths[1]:
            bad.append(i)
        refs.update(paths)
    missing, damaged = [], []
    for f in refs:
        p = root / f
        if not p.is_file():
            missing.append(f)
        elif decode:
            from PIL import Image
            try:
                with Image.open(p) as im:
                    im.load()
            except (OSError, ValueError):
                damaged.append(f)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), rows=len(rows), tasks=dict(tasks),
                references=sum(refs.values()), unique=len(refs),
                missing_refs=sum(refs[f] for f in missing), missing_unique=len(missing),
                missing_by_directory=dict(collections.Counter(str(Path(f).parent) for f in missing)),
                invalid_rows=bad, undecodable=damaged, missing=missing)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--root", type=Path, help="Defaults to the manifest's parent")
    ap.add_argument("--decode", action="store_true", help="Decode every image with Pillow")
    ap.add_argument("--report", type=Path, help="JSON file including missing paths")
    args = ap.parse_args()
    result = check(args.manifest, args.root or args.manifest.parent, args.decode)
    if args.report:
        if args.report.resolve() == args.manifest.resolve():
            ap.error("Choose a report path separate from your manifest")
        args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in result.items()}, indent=2))
    raise SystemExit(int(bool(result["invalid_rows"] or result["missing"] or result["undecodable"])))
