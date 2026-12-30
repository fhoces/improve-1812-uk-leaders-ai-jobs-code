# Improvement report: AI and jobs in a survey of UK business leaders

| | |
|---|---|
| Study | Measuring the impact of AI on jobs at the organization level: Lessons from a survey of UK business leaders |
| Authors | Wil Hunt, Sudipa Sarkar and Chris Warhurst, 2022 (Research Policy 51(2), 104425) |
| Version used | The authors' accepted manuscript on the Warwick Research Archive Portal, https://wrap.warwick.ac.uk/159966/ |
| Census score before | 2 of 6: method described in detail (a survey of 759 business leaders by a survey firm, its questions, weights and calculations are stated); no code or data published |
| Census score after | 3 of 6: code written from the paper, from the survey answers to the main result, tested on made-up files; mark "our code, never run on the authors' data" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5, under the census project's improvement protocol |
| Cost | 4.62 dollars at API list prices: 2.35 for the searches, the code and its checks and 2.27 for the second check and this repository |

## 1. Summary
The authors published no code and no data: the survey answers are private. This repository adds Python code, written from the paper, that goes from a file of survey answers to the main result (the weighted shares of organisations that report job creation and job destruction, for those that introduced AI and those that introduced other technology only), the net-change shares, and the marginal effects of the two binary logistic regressions. It has never run on the authors' answers, so it does not reproduce the published numbers; it states every step and every choice so that anyone with the answers can run the computation as the paper describes it.

## 2. What the authors published
The paper and its accepted manuscript. In the manuscript, Tables 1 and 2 are placeholders; the numbers used here are those printed in the text (pages 7 and 8). Searched on 29 December 2026: the manuscript's archive page (manuscript only); Crossref's record of the article (no data or supplement link); DataCite (no record); GitHub (no repository); the web, for the survey by its title (the CIPD report "People and machines: from hype to reality", 2019, and its technical report, whose files did not load for a script); the web, for a UK Data Service deposit (none found). The UK Data Service catalogue and the journal's supplementary appendix were not read.

## 3. What was improved
`code/jobs.py` holds the steps of sections 3.1 to 3.3 of the paper. It places each organisation in the AI group (either of the two AI options of the technology question, with or without other technologies) or in the other-technology group (any other technology and no AI). It computes the weighted share that reports job creation and job destruction in each group (Table 1, page 7), the net-change classes defined on page 6 (net creation, net destruction, no change), and the binary logistic regressions of job destruction and job creation on the AI indicator and the listed controls, with the average marginal effect of AI and its standard error (Table 2, models 1 and 2). It can also rebuild the post-stratification weight from population counts by size and sector.

`code/settings.json` holds every choice the paper leaves open as a named switch, with its place in the paper. `code/run_all.py` runs everything with one command and writes the tables, internal checks and the list of choices.

`test/` holds a made-up survey file of 759 records that looks like the one the paper describes, a small file whose results were worked out by hand, the tests, the planted errors, and a script that compares results with the printed numbers once the authors' answers are used.

## 4. How it was checked
- 21 tests pass: the shares, bases and net classes of the small file equal the values worked by hand, under the default choices and under four alternatives; the rebuilt weights equal those worked by hand; the regression code gives the same coefficients, average marginal effect and robust standard error as the statsmodels library at equal weights, and the same weighted coefficients; with the survey weights, the average marginal effect of AI and its standard error from the full regression step equal those built from statsmodels (added by the second check); the made-up file runs end to end with every internal check passed; a missing input stops with a clear message.
- 10 planted errors, each in a changed copy of the code, all make the tests fail: the AI group from one AI option only; the other group not excluding AI adopters; unweighted shares; "don't know" kept in the base; "both, overall fewer" counted as net creation; weights attached to the wrong respondent; size and sector swapped when population counts are matched to cells; the marginal effect taken at the means; the marginal effect averaged without the weights; the regression fitted without the weights. The last two passed the first version of the tests; the second check added the test that catches them.
- A second run from a clean copy gave identical outputs.
- A second check by another agent wrote its own made-up survey file and its own program from the paper and the frozen note, before reading this code. Each program, run on the other's file, gave the same shares, bases, net classes, marginal effects and standard errors (to four decimals), with the weight as delivered and with the weight rebuilt from population counts. The second check also corrected the script that compares results with the printed numbers: it now applies the 4 percent band to the unrounded values. No output on the made-up files changed.

## 5. What it does not do
It does not reproduce the 46 and 44 percent, or any other number of the paper: the survey answers are private and the code has never run on them. The numbers it prints in this repository come from made-up data and mean nothing about AI or jobs. The multinomial logistic regression (Table 2, models 3 and 4) and the bivariate probit of the appendix are not coded. The names of the survey's columns are ours, because the questionnaire is not public. If a control category predicts an outcome perfectly in the real answers, the regression stops with an error instead of dropping those records as some statistical packages do.

## 6. Choices the paper does not state
- Whether the "other" option alone places an organisation among those that introduced technology: yes.
- Whether "don't know" answers on job creation or destruction are in the base of Table 1: left out, as the paper states for Figure 1 and Table 2.
- Whether the regressions are weighted: yes, with robust standard errors and the usual small-sample factor.
- How a "don't know" on the overall effect is classed when both creation and destruction occurred: left out.
- How "don't know" on a control is handled: kept as its own category.
- The categories of the controls (given in an appendix table not seen): taken from the file.
Each is a switch in `code/settings.json`; `out/choices.tsv` lists them with their places in the paper.

## 7. How to get the data
The Investment in Work Technology Survey (2018) was designed by the authors with the Chartered Institute of Personnel and Development and run by YouGov. The answers are held by the authors and their partners; no public deposit was found. Anyone who obtains them maps the column names in `code/settings.json`. The post-stratification targets are the UK business population estimates for 2017 from the Department for Business, Energy and Industrial Strategy, needed only to rebuild the weight. The repository holds no data.

## 8. How to run it
Python 3.11 with pandas, numpy and statsmodels (tested with pandas 2.2.3, numpy 1.26.4, statsmodels 0.14.6).
- `python3 test/make_fake.py test/fake` writes the made-up files.
- `python3 code/run_all.py test/fake --out out` runs the computation.
- `python3 test/run_tests.py` and `python3 test/plant_errors.py` run the tests and the planted errors.
- With the real answers: `python3 code/run_all.py <folder with survey.csv>` then `python3 test/compare_to_paper.py out --real`.

## 9. Files
`code/` (the computation and its settings), `test/` (made-up files, the hand-worked file, tests, planted errors, printed numbers for the comparison), `out/` (outputs on the made-up files: tables, checks, choices). Nothing of the authors is included.

Note of the census project on the order of work: one switch, C6b (the robust variance of the logit times n/(n-1), as Stata does with probability weights), is in the settings and the list of choices but not in the note written before the first run. It changes standard errors by a factor of about 1.0008 and no estimate.
