"""Plant one error at a time in a copy of code/ and check that test/run_tests.py fails on it.
python3 test/plant_errors.py     exit 0 when every planted error is caught.
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")

PLANTS = [
    ("P1 wrong filter: AI group from the cognitive option only", "jobs.py",
     'ai = (df[s["ai_options"]] == 1).any(axis=1)', 'ai = (df[s["ai_options"][1:]] == 1).any(axis=1)'),
    ("P2 wrong filter: other group does not exclude AI adopters", "jobs.py",
     'g[~ai & nonai] = "Other"', 'g[nonai] = "Other"'),
    ("P3 wrong weight: unweighted shares while weighted is chosen", "jobs.py",
     'w = df[s["columns"]["weight"]].to_numpy(dtype=float)', 'w = np.ones(len(df))'),
    ("P4 wrong base: don't know kept in the denominator", "jobs.py",
     'ok = col.isin([k["yes"], k["no"]])', 'ok = col.isin([k["yes"], k["no"], k["dont_know"]])'),
    ("P5 wrong aggregation: both, overall fewer, sent to net creation", "jobs.py",
     'out[both & (ov == k["overall_fewer"])] = "destruction"', 'out[both & (ov == k["overall_fewer"])] = "creation"'),
    ("P6 wrong key: weights attached to the wrong respondent (shifted one row)", "jobs.py",
     'w = df[s["columns"]["weight"]].to_numpy(dtype=float)', 'w = np.roll(df[s["columns"]["weight"]].to_numpy(dtype=float), 1)'),
    ("P7 wrong merge key: size band and sector swapped when the targets are matched to cells", "jobs.py",
     't = targets.rename(columns={"size_band": keys[0], "sector": keys[1]})',
     't = targets.rename(columns={"size_band": keys[1], "sector": keys[0]})'),
    ("P8 wrong marginal effect: AME at the mean of the covariates", "jobs.py",
     "p1, p0 = _sigmoid(X1 @ b), _sigmoid(X0 @ b)",
     "p1, p0 = _sigmoid(X1.mean(0) @ b) + 0 * X[:, 0], _sigmoid(X0.mean(0) @ b) + 0 * X[:, 0]"),
    # P9 and P10 added by the second check: both passed the tests before test_weighted_ame_through_logits was added.
    ("P9 wrong aggregation: AME averaged without the weights while the logit is weighted", "jobs.py",
     "ame = float(np.sum(w * (p1 - p0)) / sw)", "ame = float(np.mean(p1 - p0))"),
    ("P10 wrong weight: logit fitted unweighted while C6 says weighted", "jobs.py",
     'lw = w if s["C6_logit_weighted"] else np.ones(len(df))', "lw = np.ones(len(df))"),
]


def main():
    caught = 0
    for name, fname, old, new in PLANTS:
        with tempfile.TemporaryDirectory() as d:
            cdir = os.path.join(d, "code")
            shutil.copytree(CODE, cdir, ignore=shutil.ignore_patterns("__pycache__"))
            p = os.path.join(cdir, fname)
            src = open(p).read()
            if src.count(old) != 1:
                print(f"NOT PLANTED\t{name}: text found {src.count(old)} times")
                continue
            open(p, "w").write(src.replace(old, new))
            env = dict(os.environ, CODE_DIR=cdir, PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, os.path.join(HERE, "run_tests.py")], capture_output=True, text=True, env=env)
            failed = [l.split("\t")[1] for l in r.stdout.splitlines() if l.startswith("FAILED")]
            ok = r.returncode != 0
            caught += ok
            print(("CAUGHT" if ok else "MISSED") + f"\t{name}\t{len(failed)} tests failed: " + "; ".join(failed[:3]))
    print(f"{caught} of {len(PLANTS)} planted errors caught")
    sys.exit(0 if caught == len(PLANTS) else 1)


if __name__ == "__main__":
    main()
