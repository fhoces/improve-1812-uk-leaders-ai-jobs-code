"""Made-up survey export that looks like the one the paper describes (section 3): 759 records, one per business leader,
in respondent order; an id, the post-stratification weight, controls coded as bands (9 = don't know where a leader might
not know), the technology question as 0/1 columns (two AI options, seven other options, 'other', 'none'), and the
three job questions with blanks where not asked. All probabilities are invented. No number printed by the paper is used.

python3 test/make_fake.py <out folder> [seed]   writes survey.csv and ons_targets.csv (made-up targets too).
"""
import os
import sys

import numpy as np
import pandas as pd


def make(seed=20261229, n=759):
    r = np.random.default_rng(seed)
    size = r.choice([1, 2, 3, 4], n, p=[0.37, 0.29, 0.19, 0.15])
    sector = r.choice([1, 2, 3], n, p=[0.68, 0.2, 0.12])
    df = pd.DataFrame({
        "id": np.arange(100001, 100001 + n),
        "size_band": size,
        "sector": sector,
        "org_age": r.choice([1, 2, 3, 4, 9], n, p=[0.12, 0.18, 0.3, 0.37, 0.03]),
        "revenue": r.choice([1, 2, 3, 4, 5, 9], n, p=[0.17, 0.2, 0.2, 0.14, 0.12, 0.17]),
        "industry": r.choice(np.arange(1, 9), n),
        "female_share": r.choice([1, 2, 3, 4], n),
        "older_share": r.choice([1, 2, 3, 4], n),
        "skills": r.choice([1, 2, 3, 4], n, p=[0.27, 0.19, 0.13, 0.41]),
        "computer_use": r.choice([1, 2, 3, 4], n, p=[0.1, 0.2, 0.3, 0.4]),
    })
    # AI adoption rises with size, private sector and computer use (invented)
    z = -2.3 + 0.35 * (size - 1) + 0.4 * (sector == 1) + 0.25 * (df.computer_use - 1)
    p_phys = 1 / (1 + np.exp(-(z - 0.3 + 0.5 * (df.industry == 3))))
    p_cog = 1 / (1 + np.exp(-z))
    t1 = r.random(n) < p_phys
    t2 = (r.random(n) < p_cog) | (t1 & (r.random(n) < 0.33))
    for j in range(1, 12):
        df[f"tech_{j}"] = 0
    df["tech_1"], df["tech_2"] = t1.astype(int), t2.astype(int)
    for j in range(3, 10):
        df[f"tech_{j}"] = (r.random(n) < 0.08 + 0.03 * j).astype(int)
    df["tech_10"] = (r.random(n) < 0.04).astype(int)
    anytech = df[[f"tech_{j}" for j in range(1, 11)]].sum(axis=1) > 0
    df["tech_11"] = (~anytech).astype(int)
    ai = t1 | t2

    pc = np.where(ai, 0.43, 0.13) + 0.04 * (size - 2)
    pd_ = np.where(ai, 0.38, 0.09) + 0.03 * (size - 2)
    def ans(p):
        u = r.random(n)
        a = np.where(u < p, 1, 2)
        a = np.where(r.random(n) < 0.05, 3, a)  # don't know
        return a.astype(float)
    cr, el = ans(pc), ans(pd_)
    ov = np.where((cr == 1) & (el == 1), r.choice([1, 2, 3, 4], n, p=[0.36, 0.34, 0.25, 0.05]), np.nan)
    cr[~anytech.to_numpy()] = np.nan
    el[~anytech.to_numpy()] = np.nan
    ov[~anytech.to_numpy()] = np.nan
    df["jobs_created"], df["jobs_eliminated"], df["jobs_overall"] = cr, el, ov

    # made-up population counts by size band x sector, and the weight as a survey firm would deliver it
    targets = pd.DataFrame([(a, b, int(c)) for a, row in zip([1, 2, 3, 4], [[160, 9, 30], [45, 6, 9], [9, 4, 3], [4, 3, 1]])
                            for b, c in zip([1, 2, 3], row)], columns=["size_band", "sector", "count"])
    cell = df.groupby(["size_band", "sector"]).size().rename("n").reset_index()
    cell = cell.merge(targets, on=["size_band", "sector"])
    cell["w"] = (cell["count"] / cell["count"].sum()) / (cell["n"] / cell["n"].sum())
    w = df.merge(cell[["size_band", "sector", "w"]], on=["size_band", "sector"], how="left")["w"].to_numpy()
    df.insert(1, "weight", np.round(w / w.mean(), 6))
    return df, targets


if __name__ == "__main__":
    out = sys.argv[1]
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261229
    os.makedirs(out, exist_ok=True)
    df, t = make(seed)
    df.to_csv(os.path.join(out, "survey.csv"), index=False)
    t.to_csv(os.path.join(out, "ons_targets.csv"), index=False)
    print(f"wrote {len(df)} made-up records to {out}")
