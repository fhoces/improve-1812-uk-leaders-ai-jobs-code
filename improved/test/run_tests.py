"""Tests of the code in code/ (or in the folder named by the variable CODE_DIR, used by plant_errors.py).
python3 test/run_tests.py     exit 0 when every test passes.
The expected values of the tiny file are worked by hand from tiny.csv (see the comment of each test).
"""
import copy
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("CODE_DIR", os.path.join(HERE, "..", "code"))
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import jobs  # noqa: E402
import make_fake  # noqa: E402

with open(os.path.join(CODE, "settings.json")) as f:
    S0 = json.load(f)
TINY = jobs.load(os.path.join(HERE, "tiny.csv"), S0)
RESULTS = []


def settings(**kw):
    s = copy.deepcopy(S0)
    s.update(kw)
    return s


def close(name, got, want, tol=1e-9):
    ok = bool(np.all(np.abs(np.asarray(got, float) - np.asarray(want, float)) < tol))
    RESULTS.append((ok, name, got, want))


def t1_values(s, df=TINY, targets=None):
    w = jobs.get_weights(df, s, targets)
    t = jobs.table1(df, s, w).set_index(["group", "outcome"])
    return t


def test_table1_weighted():
    # AI = rows 1,2,3,4,5,11. Creation base (row 4 don't know out): weights 2,1,1,1,1 = 6; yes rows 1,2,5,11 = 5.
    # Destruction base rows 1,2,3,4,5,11 = 2+1+1+3+1+1 = 9; yes rows 1,3,5,11 = 5.
    # Other = rows 6,7,8,9,12 (8 has only 'other'). Creation: 2+1+1+2+1 = 7, yes rows 7,12 = 2.
    # Destruction (row 9 don't know out): 2+1+1+1 = 5, yes rows 8,12 = 2.
    t = t1_values(S0)
    close("tiny weighted shares AI creation, AI destruction, Other creation, Other destruction",
          [t.loc[("AI", "job_creation"), "share"], t.loc[("AI", "job_destruction"), "share"],
           t.loc[("Other", "job_creation"), "share"], t.loc[("Other", "job_destruction"), "share"]],
          [5 / 6, 5 / 9, 2 / 7, 2 / 5])
    close("tiny bases (records)", list(t["n_base"]), [5, 6, 5, 4])


def test_table1_unweighted():
    # AI creation: 4 yes of 5; Other destruction: 2 yes of 4
    t = t1_values(settings(C3_weighted=False))
    close("tiny unweighted AI creation, Other destruction",
          [t.loc[("AI", "job_creation"), "share"], t.loc[("Other", "job_destruction"), "share"]], [4 / 5, 2 / 4])


def test_dont_know_in_base():
    # C2 false: row 4 (weight 3) counts as not yes: AI creation 5 of 9
    t = t1_values(settings(C2_dont_know_out_of_base=False))
    close("tiny C2 off: AI creation", t.loc[("AI", "job_creation"), "share"], 5 / 9)


def test_other_option():
    # C1 false: row 8 leaves the base. Other destruction: rows 6 (2), 7 (1), 12 (1, yes) = 1 of 4
    t = t1_values(settings(C1_other_option_counts_as_technology=False))
    close("tiny C1 off: Other destruction", t.loc[("Other", "job_destruction"), "share"], 1 / 4)


def test_net():
    # AI: row 1 both, more -> creation (2); row 2 creation (1); row 3 destruction (1); row 4 out (don't know);
    # row 5 both, fewer -> destruction (1); row 11 both, same -> no change (1). Total 6.
    # Other: row 6 no change (2); 7 creation (1); 8 destruction (1); 9 out; 12 both, overall don't know -> out. Total 4.
    w = jobs.get_weights(TINY, S0)
    n = jobs.net_table(TINY, S0, w).set_index(["group", "net_class"])["share"]
    close("tiny net AI creation, destruction, no change", [n[("AI", "creation")], n[("AI", "destruction")],
          n[("AI", "no_change")]], [3 / 6, 2 / 6, 1 / 6])
    close("tiny net Other creation, destruction, no change", [n[("Other", "creation")], n[("Other", "destruction")],
          n[("Other", "no_change")]], [1 / 4, 1 / 4, 2 / 4])
    s = settings(C5_net_both_dont_know="no_change")
    n = jobs.net_table(TINY, s, w).set_index(["group", "net_class"])["share"]
    close("tiny C5 no_change: Other net", [n[("Other", "creation")], n[("Other", "destruction")],
          n[("Other", "no_change")]], [1 / 5, 1 / 5, 3 / 5])


def test_poststrat():
    # cells (size, sector) each hold 3 of 12 records; targets 40, 20, 30, 10 of 100 -> weights 1.6, 0.8, 1.2, 0.4
    s = settings(C4_weight_source="rebuild")
    w = jobs.get_weights(TINY, s, pd.read_csv(os.path.join(HERE, "tiny_targets.csv")))
    want = [1.6, 0.8, 1.6, 0.8, 1.6, 0.8, 1.2, 0.4, 1.2, 0.4, 1.2, 0.4]
    close("tiny post-stratification weights by record", w, want)


def test_logit_against_statsmodels():
    import statsmodels.api as sm
    df, _ = make_fake.make()
    df = df.reset_index(drop=True)
    s = settings(C6_logit_weighted=False, C6b_small_sample_factor=False)
    g = jobs.technology_group(df, s)
    col = "jobs_created"
    sample = (g.isin(["AI", "Other"]) & jobs.answer_base(df[col], s)).to_numpy()
    X = jobs.design(df, s, sample)
    y = (df.loc[sample, col] == 1).to_numpy(float)
    b, V = jobs.weighted_logit(X.to_numpy(), y, np.ones(len(y)), small_sample=False)
    m = sm.Logit(y, X.to_numpy()).fit(disp=0, cov_type="HC0")
    close("unit weights: coefficients equal statsmodels Logit", b, m.params, 1e-6)
    j = list(X.columns).index("AI_dummy")
    ame, se = jobs.ame_dummy(X.to_numpy(), b, V, np.ones(len(y)), j)
    me = m.get_margeff(at="overall", dummy=True)
    close("unit weights: AME of AI equals statsmodels get_margeff", ame, me.margeff[j - 1], 1e-8)
    close("unit weights: robust s.e. of the AME equals statsmodels", se, me.margeff_se[j - 1], 1e-6)
    w = df["weight"].to_numpy()[sample]
    bw, _ = jobs.weighted_logit(X.to_numpy(), y, w)
    gw = sm.GLM(y, X.to_numpy(), family=sm.families.Binomial(), freq_weights=w).fit()
    close("weighted coefficients equal statsmodels GLM with weights", bw, gw.params, 1e-6)


def test_weighted_ame_through_logits():
    # Added by the second check: the weighted path of logits() (weighted fit AND weighted mean of the discrete changes)
    # against statsmodels GLM with var_weights and HC0 errors; the s.e. by a numerical delta method. Catches an AME
    # averaged without the weights and a logit fitted without them, which the unit-weight test above cannot see.
    import statsmodels.api as sm
    df, _ = make_fake.make()
    df = df.reset_index(drop=True)
    w = jobs.get_weights(df, S0)
    lg = jobs.logits(df, S0, w).set_index("outcome")
    g = jobs.technology_group(df, S0)
    for name, col in [("job_destruction", "jobs_eliminated"), ("job_creation", "jobs_created")]:
        sample = (g.isin(["AI", "Other"]) & jobs.answer_base(df[col], S0)).to_numpy()
        X = jobs.design(df, S0, sample).to_numpy()
        y = (df.loc[sample, col] == 1).to_numpy(float)
        ww = w[sample]
        m = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=ww).fit(cov_type="HC0")
        j = list(jobs.design(df, S0, sample).columns).index("AI_dummy")
        X1, X0 = X.copy(), X.copy()
        X1[:, j], X0[:, j] = 1.0, 0.0
        f = lambda b: np.sum(ww * (1 / (1 + np.exp(-X1 @ b)) - 1 / (1 + np.exp(-X0 @ b)))) / ww.sum()
        grad = np.array([(f(m.params + h) - f(m.params - h)) / 2e-6 for h in np.eye(len(m.params)) * 1e-6])
        n = len(y)
        se = np.sqrt(grad @ m.cov_params() @ grad * n / (n - 1))
        close(f"weighted AME of AI ({name}) through logits() equals statsmodels", lg.loc[name, "ame_AI"], f(m.params), 1e-8)
        close(f"weighted s.e. of the AME ({name}) equals statsmodels HC0 with n/(n-1), numerical delta",
              lg.loc[name, "se"], se, 1e-6)


def test_fake_end_to_end():
    run_all = os.path.join(CODE, "run_all.py")
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in"), os.path.join(d, "out")
        df, t = make_fake.make()
        os.makedirs(inp)
        df.to_csv(os.path.join(inp, "survey.csv"), index=False)
        t.to_csv(os.path.join(inp, "ons_targets.csv"), index=False)
        r = subprocess.run([sys.executable, run_all, inp, "--out", out], capture_output=True, text=True)
        RESULTS.append((r.returncode == 0, "made-up file: run_all ends without a failed check", r.returncode, 0))
        if r.returncode == 0:
            res = json.load(open(os.path.join(out, "results.json")))
            RESULTS.append((res["n_records"] == 759, "made-up file: 759 records read", res["n_records"], 759))
        s = settings(C4_weight_source="rebuild")
        wr = jobs.get_weights(jobs.load(os.path.join(inp, "survey.csv"), s), s, t)
        close("made-up file: rebuilt weights equal the delivered weight column", wr, df["weight"], 2e-6)
        r = subprocess.run([sys.executable, run_all, os.path.join(d, "nothing")], capture_output=True, text=True)
        RESULTS.append((r.returncode != 0 and "STOP" in r.stderr, "missing input: clear stop", r.returncode, "nonzero"))


if __name__ == "__main__":
    for t in [test_table1_weighted, test_table1_unweighted, test_dont_know_in_base, test_other_option, test_net,
              test_poststrat, test_logit_against_statsmodels, test_weighted_ame_through_logits, test_fake_end_to_end]:
        try:
            t()
        except Exception as e:  # an error is a failed test
            RESULTS.append((False, f"{t.__name__} raised {type(e).__name__}: {e}", "", ""))
    for ok, name, got, want in RESULTS:
        print(("PASSED" if ok else "FAILED") + "\t" + name + ("" if ok else f"\tgot {got}\twant {want}"))
    nf = sum(not r[0] for r in RESULTS)
    print(f"{len(RESULTS) - nf} passed, {nf} failed")
    sys.exit(1 if nf else 0)
