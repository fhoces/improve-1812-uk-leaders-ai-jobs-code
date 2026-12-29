"""Compare our outputs with the numbers printed in the paper (test/printed_targets.tsv), by the frozen match rule:
within 4 percent in levels and the same direction, AND rounding to the printed digits (every target here has one to three
significant digits). The band is applied to the unrounded value (out/table1.csv, net.csv, logits.csv), not to the rounded
value of results.json: a value that rounds to the printed one but lies outside the band is a miss. Rounding is half up.
Meaningful only on the authors' answers; on made-up files it says so and compares nothing.
python3 test/compare_to_paper.py <out folder> [--real]
"""
import csv, os, sys
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

out = sys.argv[1]
if "--real" not in sys.argv:
    sys.exit("made-up input: the comparison with the paper is not meaningful. Add --real only for the authors' answers.")
flat = {}
for r in pd.read_csv(os.path.join(out, "table1.csv")).itertuples():
    flat[f"{r.group}/{r.outcome}"] = 100 * r.share
for r in pd.read_csv(os.path.join(out, "net.csv")).itertuples():
    flat[f"{r.group}/{r.net_class}"] = 100 * r.share
for r in pd.read_csv(os.path.join(out, "logits.csv")).itertuples():
    flat[r.outcome] = 100 * r.ame_AI


def half_up(x, digits):
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "printed_targets.tsv")), delimiter="\t"):
    t, got = float(r["printed"]), flat[r["key"]]
    digits = len(r["printed"].split(".")[1]) if "." in r["printed"] else 0
    ok = abs(got - t) <= 0.04 * abs(t) and (got > 0) == (t > 0) and half_up(got, digits) == t
    print(("MATCH" if ok else "MISS") + f"\t{r['key']}\t{got:.4f}\t{t}\t{r['where']}")
