# Improvement of "Measuring the impact of AI on jobs at the organization level: Lessons from a survey of UK business leaders" (Hunt, Sarkar and Warhurst)

Research Policy 51(2), 104425, 2022, https://doi.org/10.1016/j.respol.2021.104425

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written by the
census project from the paper, that computes the weighted shares of organisations reporting that new technology created or destroyed
jobs, for those that introduced AI and those that introduced other technology (Table 1), the net-change classes and the logit average
marginal effects. The survey answers are private, so the code has run only on made-up files; the published shares are not computed.
Everything is in `improved/`. It holds no file of the authors.

## Where to get the original materials

- **The paper**: https://doi.org/10.1016/j.respol.2021.104425.
- **The data**: the survey of UK business leaders behind the paper is not public. `improved/test/make_fake.py` writes a made-up file in
  the layout the code expects (the column names are ours).

## Running

Python 3 with numpy, pandas and statsmodels. From `improved/`:

    python3 code/run_all.py test/fake --out out
    python3 test/run_tests.py
    python3 test/plant_errors.py

The choices the paper leaves open are switches in `code/settings.json`.
