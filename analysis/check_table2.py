"""Recalculate Table 2 from the author's original CSV layout."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

folder = Path(sys.argv[1])
result = {}
for group, file, start in [
    ("Volcano", "metrics1.csv", 1), ("Hurricane", "metrics2.csv", 8),
    ("Earthquake", "metrics5.csv", 1), ("Flooding", "metrics6.csv", 1),
    ("Tsunami", "metrics7.csv", 1), ("Wildfire", "metrics8.csv", 1),
    ("Overall", "metrics1.csv", 6),
]:
    with (folder / file).open(encoding="utf-8-sig", newline="") as src:
        lines = list(csv.reader(src))[1:]
    values = [[float(x) for x in row[start:start+4]] for row in lines if row[start]]
    if len(values) < 2 or any(len(row) != 4 or
                              not all(math.isfinite(x) and 0 <= x <= 1 for x in row)
                              for row in values):
        raise ValueError(f"Bad metric rows in {file} for {group}")
    mean = [statistics.mean(col) for col in zip(*values[:-1])]
    if any(abs(a-b)>1e-6 for a,b in zip(mean,values[-1])):
        raise ValueError(f"Last row is not a summary in {file}, check the columns.")
    result[group] = dict(source=file, first_column=start+1, n=len(values)-1,
                         precision=mean[1], recall=mean[2], f1=mean[3], iou=mean[0])
print(json.dumps(result, indent=2))
