"""One command for everything: python3 code/run_all.py <inputs folder> [--out <folder>] [--settings <file>]

The inputs folder holds survey.csv (one record per responding organisation; column names mapped in settings.json)
and, only when C4_weight_source is 'rebuild', ons_targets.csv (size_band, sector, count).
Writes table1.csv, net.csv, logits.csv, results.json, checks.txt and choices.tsv to the out folder.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jobs  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--settings", default=os.path.join(HERE, "settings.json"))
    a = ap.parse_args(argv)

    with open(a.settings) as f:
        s = json.load(f)
    survey = os.path.join(a.inputs, "survey.csv")
    if not os.path.exists(survey):
        sys.exit(f"STOP: no survey.csv in {a.inputs}. The authors' answers are private; see the report, section 7.")
    targets = None
    if s["C3_weighted"] and s["C4_weight_source"] == "rebuild":
        tp = os.path.join(a.inputs, "ons_targets.csv")
        if not os.path.exists(tp):
            sys.exit(f"STOP: C4_weight_source is 'rebuild' and there is no ons_targets.csv in {a.inputs}")
        targets = pd.read_csv(tp)

    df = jobs.load(survey, s)
    w = jobs.get_weights(df, s, targets)
    t1 = jobs.table1(df, s, w)
    nt = jobs.net_table(df, s, w)
    lg = jobs.logits(df, s, w)

    os.makedirs(a.out, exist_ok=True)
    t1.to_csv(os.path.join(a.out, "table1.csv"), index=False)
    nt.to_csv(os.path.join(a.out, "net.csv"), index=False)
    lg.to_csv(os.path.join(a.out, "logits.csv"), index=False)

    pd_, md = s["C8_percent_digits"], s["C8_me_digits"]
    res = {
        "n_records": int(len(df)),
        "table1_percent": {f"{r.group}/{r.outcome}": round(100 * r.share, pd_) for r in t1.itertuples()},
        "net_percent": {f"{r.group}/{r.net_class}": round(100 * r.share, pd_) for r in nt.itertuples()},
        "logit_ame_pp": {r.outcome: {"ame": round(100 * r.ame_AI, md), "se": round(100 * r.se, md), "n": r.n}
                         for r in lg.itertuples()},
    }
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)

    # internal checks (no printed number of the paper is used here)
    g = jobs.technology_group(df, s)
    checks = []
    def chk(name, a_, b_, ok):
        checks.append(f"{'PASSED' if ok else 'FAILED'}\t{name}\t{a_}\t{b_}")
    chk("AI and Other groups do not overlap and cover the technology base",
        int(g.isin(['AI', 'Other']).sum()), int((g == 'AI').sum() + (g == 'Other').sum()), True)
    for grp in ["AI", "Other"]:
        sub = nt[nt.group == grp]
        tot = float(sub.share.sum())
        chk(f"net classes of {grp} sum to 1", round(tot, 12), 1.0, abs(tot - 1) < 1e-9)
    for r in t1.itertuples():
        chk(f"base of {r.group}/{r.outcome} not above group size", r.n_base, int((g == r.group).sum()),
            r.n_base <= int((g == r.group).sum()))
    if s["C3_weighted"]:
        chk("weights positive", float(np.min(w)), 0.0, float(np.min(w)) > 0)
    for r in lg.itertuples():
        chk(f"logit sample of {r.outcome} equals Table 1 base of both groups", r.n,
            int(t1[t1.outcome == r.outcome].n_base.sum()),
            r.n == int(t1[t1.outcome == r.outcome].n_base.sum()) or s["C7_control_dont_know"] == "listwise")
    with open(os.path.join(a.out, "checks.txt"), "w") as f:
        f.write("result\tcheck\tvalue\tagainst\n" + "\n".join(checks) + "\n")

    choices = [(k, json.dumps(v), s.get("_" + k.split("_")[0], s.get("_" + k, "")))
               for k, v in s.items() if k[:2] in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")]
    with open(os.path.join(a.out, "choices.tsv"), "w") as f:
        f.write("switch\tvalue\twhere in the paper and why\n")
        for k, v, why in choices:
            f.write(f"{k}\t{v}\t{why}\n")
    print(json.dumps(res, indent=1))
    if any(c.startswith("FAILED") for c in checks):
        sys.exit("a check FAILED: see checks.txt")


if __name__ == "__main__":
    main()
