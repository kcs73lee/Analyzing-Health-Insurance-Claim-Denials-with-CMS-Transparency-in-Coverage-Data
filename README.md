# Health Insurance Claim Denials: A Dashboard and Machine Learning Analysis of Public Insurer Data

A dashboard and a step-by-step Python coding report on real, insurer-reported health claim denial data. Research and portfolio use only. Not a billing, coding or compliance tool.

**View the dashboard online: https://kcs73lee.github.io/Health-Insurance-Claim-Denials-Dashboard-and-Machine-Learning-Analysis-of-Public-Data/**

The dashboard is the static site in `site/`, published with GitHub Pages. It also opens locally from `site/index.html`.

## Project summary
The main deliverable is an accessible dashboard built from real totals that health insurers reported to the U.S. government (the Centers for Medicare & Medicaid Services, or CMS, publishes them under its Transparency in Coverage rules; they cover ACA Marketplace plans, data years 2020 to 2024). About 1 in 5 claims is denied (16.6% to 21.3% by year), plans differ a lot (the middle 80 percent denied between 8% and 29%), and 33% to 44% of internal appeals were overturned. LightGBM, XGBoost and ridge regression were compared with simple guesses. Plan details alone could not predict a plan's denial rate for insurers the models had not seen, and adding the insurer's previous-year rate gave only a small gain within the margin of error. A coding report, [`report.md`](report.md), shows every step with its code, tables and graphs.

## Motivation
Denied claims cost providers rework time, delayed cash and write-offs. Teams that manage claims and appeals need to know how common denials are, what drives them and whether appeals work. Claim-level denial data is private health information, so the best real public source is aggregated counts per plan and per insurer. This project shows the workflow an analytics team would use: clean public data carefully, test models honestly against simple baselines, and present the results in plain language. The author comes from the payer and regulator side (managed care data validation), so data quality is treated as a first-class concern.

## Goals
- Use real public data wherever it exists and say where it does not.
- Compare machine learning (LightGBM, XGBoost, ridge regression) with simple guesses and report when the learning models do not help.
- Handle the data traps openly: suppressed values ("*", "**"), changed column layouts between yearly releases, and one column that means a denial reason in older files but a network total in newer ones.
- Present the findings in a simple dashboard that meets WCAG 2.2 level A and AA, with an introduction, light and dark themes, and a data table behind every chart.

## Impact
A team that manages claims and appeals gets a realistic picture of how common and how variable denials are, and that appeals often reverse them. The modelling result is a useful caution: with untuned models, plan labels such as state or metal level did not explain denial rates. Better-chosen models, more years and more informative features may do better (untested), but a practical predictor would most likely need claim-level detail that public data does not provide.

Data years 2020 to 2024:

| Measure | Value | What it means |
|---|---|---|
| Claims denied, all insurers | 16.6% to 21.3% by year (20.3% latest) | About 1 in 5 claims is denied on first review |
| Plan denial rate, 10th to 90th percentile | 8.5% to 29.1% (median 17.6%, 10,138 plans with 1,000+ claims) | Plans differ a lot |
| Internal appeals overturned | 33% to 44% by year | Many denials are reversed when challenged |
| Test A, plan details only, unseen insurers | Overall average misses by 5.51 points; LightGBM 6.26, XGBoost 6.22, ridge 5.56 | No learning model beat guessing the average; LightGBM was reliably worse (paired test) |
| Test B, forecast 2023 and 2024 with the insurer's previous-year rate | Overall average 5.06; LightGBM 4.73, ridge 4.93, XGBoost 5.41; repeating last year's rate 5.51 | Small gain at best; paired test finds no clear difference for any model |

## Tools and methods
What the project is made of:
- **Python 3.12** with pandas, scikit-learn (ridge), LightGBM, XGBoost and matplotlib, in `src/health_claim_denials/`.
- **Real data:** CMS Marketplace Public Use Files, Transparency in Coverage, releases 2022 to 2026. Raw files are not committed. `fetch_data` downloads each release over HTTPS (CMS offers one stable address per release and no query API that I could find) with retries, size and zip checks, and a `manifest.json` of URL, date and SHA-256 per file. Re-downloading the 2022 release gave a byte-identical file.
- **Counts:** 26,783 medical plan-year records, of which 11,153 have usable denial counts (the rest are suppressed or not reported), plus 862 insurer-year records covering about 1.95 billion claims. Dental plans are excluded.
- **Dashboard:** plain HTML, CSS and JavaScript in `site/`, with four charts that each have a data table, a model comparison section, and light and dark themes. Deployed by a GitHub Actions workflow.
- **Coding report:** `report.md` and 10 figures in `reports/figures/`, generated by `build_report` from `report_steps`, so the code shown and the output cannot disagree.

How it is built and checked:
- **Models:** ridge, LightGBM 4.7.0 and XGBoost 3.4.1 against baselines (overall average, state average, the insurer's previous-year rate). Test A holds out whole insurers (5-fold, grouped by issuer ID; grouping by company or brand name gave the same conclusion). Test B trains on data years 2021 and 2022 and forecasts 2023 and 2024. The 95 percent ranges come from resampling whole insurers, and models are compared with a paired bootstrap. The report also shows what a leaky test would have claimed.
- **Tests:** `tests/test_fetch_data.py` runs the downloader against a local server, not the internet. `tests/test_real_tic.py` covers the cleaning. `tests/test_site_accessibility.py` checks language, headings, landmarks, skip link, chart names, theme button and colour contrast in both themes.
- **Authorship:** drafted with assistance from Claude (Anthropic), then reviewed and edited by the author, who is responsible for the content.

## Limitations
- **Totals only.** There are no procedure, diagnosis or patient details, so the data cannot show which kinds of claims get denied.
- **Self-reported and unaudited.** Only HealthCare.gov-style exchange plans in 33 states, not employer plans, Medicare or Medicaid. CMS says denial counts are not a measure of insurer or plan quality.
- **Labels and counting.** "Data year" is the CMS release year minus 2, as CMS's page describes. It is not stated inside the files and I did not confirm it independently. Counting changed in the 2024 release (in-network and out-of-network reported separately and added here), so small year-to-year changes should not be over-read.
- **Partial reasons and concentration.** Only 3,589 of 6,954 plans in the 2024 to 2026 releases have denial reasons that add up, and "other reason" is the largest group. A few insurers dominate some counts: one filed most of the 2023 internal appeals, and five account for about two thirds of "other reason" denials. Insurer grouping uses issuer ID and crude name matching, so some overlap between related companies can remain.
- **Model results.** The ranges overlap heavily, so small gaps may be noise. Insurer and year explain 81 percent of plan variation here, but that describes the past and is not a forecast.
- **Not verified:** accessibility was tested structurally, by contrast calculation and at 320 pixels wide, but not with a screen reader or an automated audit tool. The published GitHub Pages site was confirmed to load but was not reviewed in a browser.

## Potential future work
1. Tune the models with nested, insurer-grouped cross-validation, and try models that share information across plans of the same insurer.
2. Add more data: the 2021 and 2027 releases exist at the same address pattern. Check the data-year labelling against another source.
3. Join more informative plan and insurer features from other public CMS files (whether plan IDs match was not checked).
4. Build a Tableau or Power BI version from the clean plan and insurer tables in `data/`.
5. If real claim-level data becomes available under a data use agreement, rerun the claim-level model on it.

## License
The written content (this README, `report.md`, the figures and the dashboard text) is licensed under [CC BY 4.0](LICENSE-CONTENT.txt): you may share and adapt it with credit. The code (`src/`, `tests/`, the dashboard scripts and styles, and `.github/`) is licensed under the [MIT License](LICENSE).
