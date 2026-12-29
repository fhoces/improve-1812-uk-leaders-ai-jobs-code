"""Steps of Hunt, Sarkar and Warhurst (2022), sections 3.1 to 3.3, from a file of survey answers to:
Table 1 (job creation and destruction by AI / other technology), the net classes of page 7,
and the average marginal effects of AI in the binary logits of Table 2 (models 1 and 2).

Every open choice is read from settings.json (switches C1 to C8). Nothing here holds a number printed by the paper.
"""
import numpy as np
import pandas as pd


class InputError(Exception):
    pass


def load(path, s):
    df = pd.read_csv(path)
    c = s["columns"]
    need = [c["id"], c["weight"], c["jobs_created"], c["jobs_eliminated"], c["jobs_overall"]]
    need += c["tech_options"] + c["controls"]
    missing = [x for x in dict.fromkeys(need) if x not in df.columns]
    if missing:
        raise InputError(f"input file lacks columns: {missing}")
    if df[c["id"]].duplicated().any():
        raise InputError("respondent id is not unique: one record per organisation is expected")
    return df


def technology_group(df, s):
    """'AI', 'Other' or missing (introduced no technology in the base). Section 3.2 and the note to Table 1."""
    ai = (df[s["ai_options"]] == 1).any(axis=1)
    nonai_cols = list(s["other_tech_options"])
    if s["C1_other_option_counts_as_technology"]:
        nonai_cols.append(s["other_option"])
    nonai = (df[nonai_cols] == 1).any(axis=1)
    g = pd.Series(pd.NA, index=df.index, dtype="object")
    g[ai] = "AI"
    g[~ai & nonai] = "Other"
    return g


def poststrat_weights(df, s, targets):
    """Post-stratification on size band x sector cells (switch C4 = 'rebuild'). targets: columns size_band, sector, count."""
    c = s["columns"]
    keys = [c["size_band"], c["sector"]]
    t = targets.rename(columns={"size_band": keys[0], "sector": keys[1]})
    t = t.assign(t_share=t["count"] / t["count"].sum())[keys + ["t_share"]]
    n = df.groupby(keys).size().rename("n").reset_index()
    n["s_share"] = n["n"] / n["n"].sum()
    m = n.merge(t, on=keys, how="left", validate="one_to_one")
    if m["t_share"].isna().any():
        raise InputError("a sample cell has no target: " + m.loc[m["t_share"].isna(), keys].to_string(index=False))
    m["w"] = m["t_share"] / m["s_share"]
    w = df[keys].merge(m[keys + ["w"]], on=keys, how="left", validate="many_to_one")["w"].to_numpy()
    return w / w.mean()


def get_weights(df, s, targets=None):
    if not s["C3_weighted"]:
        return np.ones(len(df))
    if s["C4_weight_source"] == "file":
        w = df[s["columns"]["weight"]].to_numpy(dtype=float)
        if np.isnan(w).any() or (w <= 0).any():
            raise InputError("weight column has blanks or non-positive values")
        return w
    if s["C4_weight_source"] == "rebuild":
        if targets is None:
            raise InputError("C4_weight_source is 'rebuild' but no targets file was given (--targets)")
        return poststrat_weights(df, s, targets)
    raise InputError("C4_weight_source must be 'file' or 'rebuild'")


def answer_base(col, s):
    """Records that count in the base of a yes/no/don't know question (switch C2)."""
    k = s["codes"]
    ok = col.isin([k["yes"], k["no"]])
    if not s["C2_dont_know_out_of_base"]:
        ok = ok | (col == k["dont_know"])
    return ok


def wshare(flag, w):
    return float(np.sum(w * flag) / np.sum(w))


def table1(df, s, w):
    """Weighted share reporting job creation and job destruction, by group (Table 1, page 7)."""
    c, k = s["columns"], s["codes"]
    g = technology_group(df, s)
    rows = []
    for grp in ["AI", "Other"]:
        ing = (g == grp).to_numpy()
        for name, col in [("job_creation", c["jobs_created"]), ("job_destruction", c["jobs_eliminated"])]:
            base = ing & answer_base(df[col], s).to_numpy()
            yes = (df[col] == k["yes"]).to_numpy()[base]
            rows.append({"group": grp, "outcome": name, "n_base": int(base.sum()),
                         "share": wshare(yes, w[base])})
    return pd.DataFrame(rows)


def net_class(df, s):
    """'creation', 'destruction', 'no_change' or missing, as defined on page 6."""
    c, k = s["columns"], s["codes"]
    cr, el, ov = df[c["jobs_created"]], df[c["jobs_eliminated"]], df[c["jobs_overall"]]
    valid = answer_base(cr, s) & answer_base(el, s)
    cy, ey = cr == k["yes"], el == k["yes"]
    out = pd.Series(pd.NA, index=df.index, dtype="object")
    out[valid & cy & ~ey] = "creation"
    out[valid & ey & ~cy] = "destruction"
    out[valid & ~cy & ~ey] = "no_change"
    both = valid & cy & ey
    out[both & (ov == k["overall_more"])] = "creation"
    out[both & (ov == k["overall_fewer"])] = "destruction"
    out[both & (ov == k["overall_same"])] = "no_change"
    if s["C5_net_both_dont_know"] == "no_change":
        out[both & ~ov.isin([k["overall_more"], k["overall_fewer"], k["overall_same"]])] = "no_change"
    elif s["C5_net_both_dont_know"] != "drop":
        raise InputError("C5_net_both_dont_know must be 'drop' or 'no_change'")
    return out


def net_table(df, s, w):
    g = technology_group(df, s)
    nc = net_class(df, s)
    rows = []
    for grp in ["AI", "Other"]:
        base = ((g == grp) & nc.notna()).to_numpy()
        for cls in ["creation", "destruction", "no_change"]:
            flag = (nc == cls).to_numpy()[base]
            rows.append({"group": grp, "net_class": cls, "n_base": int(base.sum()), "share": wshare(flag, w[base])})
    return pd.DataFrame(rows)


# ---- binary logits, Table 2 models 1 and 2 ----

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def weighted_logit(X, y, w, small_sample=True, tol=1e-10, maxit=100):
    """Newton-Raphson for the weighted (pseudo-)likelihood; robust sandwich variance."""
    b = np.zeros(X.shape[1])
    for _ in range(maxit):
        p = _sigmoid(X @ b)
        grad = X.T @ (w * (y - p))
        H = (X * (w * p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H, grad)
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    else:
        raise RuntimeError("logit did not converge")
    p = _sigmoid(X @ b)
    Hinv = np.linalg.inv((X * (w * p * (1 - p))[:, None]).T @ X)
    sc = X * (w * (y - p))[:, None]
    V = Hinv @ (sc.T @ sc) @ Hinv
    n = len(y)
    if small_sample:
        V = V * n / (n - 1)
    return b, V


def ame_dummy(X, b, V, w, j):
    """Average marginal effect of the 0/1 column j (discrete change), weighted mean over the sample; delta-method s.e."""
    X1, X0 = X.copy(), X.copy()
    X1[:, j], X0[:, j] = 1.0, 0.0
    p1, p0 = _sigmoid(X1 @ b), _sigmoid(X0 @ b)
    sw = np.sum(w)
    ame = float(np.sum(w * (p1 - p0)) / sw)
    g = ((X1 * (w * p1 * (1 - p1))[:, None]) - (X0 * (w * p0 * (1 - p0))[:, None])).sum(axis=0) / sw
    return ame, float(np.sqrt(g @ V @ g))


def design(df, s, sample):
    c = s["columns"]
    d = df.loc[sample, c["controls"]].copy()
    parts = [pd.Series(1.0, index=d.index, name="const"),
             (technology_group(df, s)[sample] == "AI").astype(float).rename("AI_dummy")]
    for v in c["controls"]:
        dm = pd.get_dummies(d[v].astype("Int64").astype(str), prefix=v, drop_first=True, dtype=float)
        parts.append(dm)
    X = pd.concat(parts, axis=1)
    X = X.loc[:, (X != 0).any(axis=0)]
    return X


def logits(df, s, w):
    c, k = s["columns"], s["codes"]
    g = technology_group(df, s)
    in_groups = g.isin(["AI", "Other"])
    if s["C7_control_dont_know"] == "listwise":
        in_groups &= ~(df[c["controls"]] == s["control_dont_know_code"]).any(axis=1)
    elif s["C7_control_dont_know"] != "own_category":
        raise InputError("C7_control_dont_know must be 'own_category' or 'listwise'")
    lw = w if s["C6_logit_weighted"] else np.ones(len(df))
    rows = []
    for model, name, col in [(1, "job_destruction", c["jobs_eliminated"]), (2, "job_creation", c["jobs_created"])]:
        sample = (in_groups & answer_base(df[col], s)).to_numpy()
        X = design(df, s, sample)
        y = (df.loc[sample, col] == k["yes"]).to_numpy(dtype=float)
        b, V = weighted_logit(X.to_numpy(), y, lw[sample], small_sample=s["C6b_small_sample_factor"])
        j = list(X.columns).index("AI_dummy")
        ame, se = ame_dummy(X.to_numpy(), b, V, lw[sample], j)
        rows.append({"model": model, "outcome": name, "n": int(sample.sum()), "n_params": X.shape[1],
                     "ame_AI": ame, "se": se})
    return pd.DataFrame(rows)
