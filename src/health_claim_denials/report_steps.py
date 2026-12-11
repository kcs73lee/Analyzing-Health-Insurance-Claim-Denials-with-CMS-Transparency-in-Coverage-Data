## The steps of the coding report, in order. build_report.py runs them and writes report.md.
## "# %% md" cells are text (each line starts with "# "); "# %% code" cells are real Python that is executed and shown.
## Helpers injected by the builder: show(df, fmt), note(text), fig_alt(alt, name), source(*functions).
# %% md
# # Report: Health Insurance Claim Denials in Public Data
#
# ## Project Overview
#
# This project analyses how often health insurers deny claims, how much plans differ, and whether machine learning can predict a plan's denial rate. A denied claim can leave a patient with an unexpected bill or a delay in care, and leaves providers and payers with rework and appeals. The practical aim is to give them an evidence-based picture: how common denials are, whether a given denial rate is typical or unusual compared with other plans, and how often a denial is reversed on appeal, since a denial is often not the final word. It uses real public data: insurer-reported claim and denial totals for ACA Marketplace health plans from the CMS "Transparency in Coverage" files (2022 to 2026 releases). Claim-level denial data is private, so these plan-level and insurer-level counts are the closest real public source. They are aggregated, self-reported and unaudited, not individual claims. The report follows the full workflow in Python, from retrieving and cleaning the data to modelling, validation and results, with the code and its output shown at every step.
#
# **Key results**
#
# <!--KEY_RESULTS-->
#
# **Disclaimer: Research and learning use only. This is not a billing, coding, compliance or clinical tool, and nothing here says anything about a particular insurer, plan or claim.**
#
# | Step | Description |
# |---|---|
# | 1 | Retrieve the data programmatically and record where it came from |
# | 2 | Load the raw CMS files |
# | 3 | Explore the raw data and find the traps in it |
# | 4 | Clean it into one row per plan and per insurer |
# | 5 | Explore the clean data: trend, reasons, spread, appeals |
# | 6 | Set up the machine learning task and guard against leakage |
# | 7 | Train and validate LightGBM, XGBoost and ridge regression against simple baselines |
# | 8 | Extra validation: where the model is wrong, what a leaky test would have claimed, and a company-level robustness check |
# | 9 | Results, limits and what was verified |
#
# **How to rebuild this report:** `PYTHONPATH=src python -m health_claim_denials.build_report` (Step 1 downloads the raw files itself the first time, so no manual download is needed; the first run on a fresh clone needs internet and takes a little longer).

# %% md
# ## Step 1. Find the Data Source and Retrieve the Data
#
# Data can be pulled from a source system (a database query, an internal service, a public endpoint), but it can also be downloaded and then read locally. Either way, doing it in a script makes the pull **repeatable**, records **where every file came from**, and lets a collaborator rebuild the whole dataset themselves.
#
# **The data source.** CMS publishes each yearly release at a stable HTTPS address: `https://download.cms.gov/marketplace-puf/<year>/transparency-in-coverage-puf.zip`.
#
# **Data retrieval steps:**
# - asks the server first (an HTTP `HEAD` request: size and last-modified date) without downloading anything;
# - downloads to a temporary `.part` file and renames it only when the size matches, with retries and a growing wait, so a dropped connection never leaves a half file that looks complete;
# - checks the zip is intact and holds exactly one Excel workbook, and unpacks only that file by bare name (a hostile path inside a zip cannot write elsewhere);
# - keeps a copy already on disk (and says so if the server's size has changed) unless forced to refresh;
# - writes `manifest.json` with the URL, size, last-modified date and SHA-256 fingerprint of every file, so the raw inputs of any result can be identified later.
#
# The imports and plotting style used by the whole report come first.

# %% code
## Imports and plotting style used by every later step.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.model_selection import GroupKFold, KFold
from health_claim_denials import fetch_data as F
from health_claim_denials import real_tic as T
from health_claim_denials import real_analysis as A

TEAL, ORANGE, GRAY, INK = "#0f766e", "#c2410c", "#6b7280", "#1f2937"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.grid": True, "grid.color": "#e5e7eb", "axes.axisbelow": True, "figure.facecolor": "white"})

# %% code
source(F.url_for, F.remote_info, F.download, F.extract_workbook, F.fetch_release, F.fetch_all)

# %% code
releases = F.fetch_all()   # downloads what is missing; keeps what is already there
manifest = pd.DataFrame(releases)
manifest["sha256"] = manifest["sha256"].str[:16] + "..."
show(manifest[["year", "status", "bytes", "last_modified", "sha256", "workbook"]], fmt={"bytes": "{:,}"})
print("source pattern:", F.url_for(0).replace("/0/", "/<year>/"))
print(f"{len(releases)} releases, {sum(r['bytes'] for r in releases) / 1e6:.1f} MB of zip files in data/real_tic/")

# %% md
# **Reproducibility check.** The strongest test of a retrieval script is that it rebuilds the data from nothing. This cell downloads the 2022 release again into a throwaway folder and compares its SHA-256 fingerprint with the copy used by the rest of the report. (If the machine is offline the check is skipped, and the report says so.)

# %% code
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    try:
        fresh = F.fetch_release(2022, raw=Path(tmp), force=True)
        kept = next(r for r in releases if r["year"] == 2022)
        print("fresh download :", fresh["sha256"])
        print("copy in use    :", kept["sha256"])
        same = fresh["sha256"] == kept["sha256"]
        print("identical:", same)
        note("The re-downloaded 2022 file is byte for byte identical to the copy this analysis uses, so the dataset can be rebuilt from the source." if same else
             "The re-downloaded 2022 file DIFFERS from the copy in use: CMS has replaced the file. Compare the fingerprints before trusting any number below.")
    except OSError as err:
        print("offline, check skipped:", err)

# %% md
# ## Step 2. Load the Raw Files
#
# Each release is an Excel workbook with one sheet per market (individual plans, small-business "SHOP" plans, and dental). `read_all` stacks every sheet into one long table and keeps the release year and the sheet name.

# %% code
raw = T.read_all()
print("rows read from every sheet:", len(raw), "| columns across all layouts:", raw.shape[1])

sheets = raw.groupby(["puf_year", "market"]).size().unstack(fill_value=0)
sheets["columns_with_data"] = pd.Series({y: int(g.notna().any().sum()) for y, g in raw.groupby("puf_year")})
show(sheets)

# %% md
# The 2022 and 2023 releases fill 32 columns and the 2024 and later releases fill 45 or 46. **CMS changed the layout between releases**, so the files cannot simply be stacked and used as they are.

# %% md
# ## Step 3. Explore the Raw Data and Find the Traps
#
# Before cleaning, look for anything that could silently give wrong numbers. Three things matter here: the layout change, suppressed values, and one confusing column name.
#
# ### 3a. What changed in the layout

# %% code
filled = {y: set(g.columns[g.notna().any()]) for y, g in raw.groupby("puf_year")}
only_new = sorted(filled[2024] - filled[2023])
only_old = sorted(filled[2023] - filled[2024])
print("columns filled in 2024 but not 2023:", len(only_new))
print("columns filled in 2023 but not 2024:", len(only_old))
print()
print("A few of the 2024+ columns that split claims by network:")
for c in [c for c in only_new if "Network" in c][:6]:
    print("  ", c)

# %% md
# From 2024 the claim counts are split into **in-network** and **out-of-network**; earlier releases give one total. The cleaning step has to add the two parts for 2024 and later.
#
# ### 3b. Suppressed and missing values
#
# CMS replaces small or unavailable counts with markers such as `*`, `**`, `***` and `N/A`. Those are text, not numbers, so they must become "missing" (never zero).

# %% code
MARKERS = ["*", "**", "***", "N/A"]
rows = []
for year, g in raw[raw["market"] != "Ind SADP"].groupby("puf_year"):
    col = "Plan_Number_Claims_Received_In_Network" if year >= 2024 else "Plan_Number_Claims_Received"
    text = g[col].astype(str).str.strip()
    rows.append({"puf_year": year, "plan_rows": len(g), "marker_text": text.isin(MARKERS).mean(),
                 "blank": g[col].isna().mean(), "usable_number": T.to_num(g[col]).notna().mean()})
quality = pd.DataFrame(rows)
show(quality, fmt={"marker_text": "{:.1%}", "blank": "{:.1%}", "usable_number": "{:.1%}"})
note(f"Between {quality.usable_number.min():.0%} and {quality.usable_number.max():.0%} of medical plan rows have a usable received-claims count in each release. The rest are suppressed or blank (the Excel reader already turns `N/A` into blank), so they cannot be used for rates.")

# %% md
# ### 3c. The column-name trap
#
# In the 2022 and 2023 files, `Plan_Number_Claims_Denied_Out_of_Network` is a **denial reason** ("denied because the service was out of network"). In the 2024 and later files the same name means **all claims denied that were out of network**. If the name is trusted without checking the year, the 2022 and 2023 denial rates come out far too low. This is how that mistake looks:

# %% code
kind = raw["QHP or SADP?"].combine_first(raw["QHP/SADP"]) if "QHP or SADP?" in raw else raw["QHP/SADP"]
medical = raw[kind.astype(str).str.upper().str.contains("QHP") & (raw["market"] != "Ind SADP")]

rows = []
for year in (2022, 2023):
    m = medical[medical["puf_year"] == year]
    received = T.pick(m, ["Plan_Number_Claims_Received"])
    right = T.pick(m, ["Plan_Number_Claims_Denied"])                  # the real total of denied claims
    wrong = T.pick(m, ["Plan_Number_Claims_Denied_Out_of_Network"])   # a reason column that only looks like a total
    ok = received.notna() & right.notna() & wrong.notna() & (received > 0)
    rows.append({"puf_year": year, "rate_with_right_column": right[ok].sum() / received[ok].sum(),
                 "rate_if_name_trusted": wrong[ok].sum() / received[ok].sum()})
show(pd.DataFrame(rows), fmt={"rate_with_right_column": "{:.1%}", "rate_if_name_trusted": "{:.1%}"})
ratios = [r["rate_with_right_column"] / r["rate_if_name_trusted"] for r in rows]
note(f"Trusting the column name would make denials look {min(ratios):.0f} to {max(ratios):.0f} times rarer than they are in those two releases. `real_tic.clean` therefore picks the columns by release year, and `tests/test_real_tic.py` has a regression test for exactly this case.")

# %% md
# ## Step 4. Clean the Data
#
# The cleaning code does five things: keep medical plans only, turn markers into missing values, add in-network and out-of-network parts for 2024 and later, map reason columns that changed names onto ten common categories, and compute the data year. Here is the real code (it is imported, not copied, so this is exactly what runs):

# %% code
source(T.to_num, T.pick, T.add_counts, T.clean)

# %% md
# Next, two tables are built. The **plan table** keeps plan-years with usable counts (claims received above zero, denied not above received). The **insurer table** has one row per insurer, state, market and year, because the insurer numbers repeat on every plan row of that insurer.

# %% code
source(T.plan_table, T.issuer_table)

# %% code
d = T.clean(raw)
plans = T.plan_table(d)
issuers = T.issuer_table(d)

has_rec = d.plan_received.notna()
has_both = has_rec & d.plan_denied.notna()
positive = has_both & (d.plan_received > 0)
usable = positive & (d.plan_denied <= d.plan_received)
funnel = pd.DataFrame({"step": ["Medical plan-year records", "have a received-claims count", "also have a denied-claims count",
                                "received is above zero", "denied is not above received (usable)"],
                       "plan_rows": [len(d), int(has_rec.sum()), int(has_both.sum()), int(positive.sum()), int(usable.sum())]})
show(funnel)
assert int(usable.sum()) == len(plans), "funnel and plan_table disagree"
print(f"\ninsurer-year rows: {len(issuers)} | states: {plans.state.nunique()} | insurers: {issuers.issuer_id.nunique()}")
note(f"Only {len(plans) / len(d):.0%} of plan records have usable counts (the rest are suppressed, blank or inconsistent), so plan-level results (the spread and the models) describe those plans, which may differ from the plans that did not report clearly. The national trend in Step 5 uses the insurer totals ({len(issuers)} insurer-years) instead, and Step 5a cross-checks it against the plan table.")

# %% code
by_year = pd.DataFrame({"all": d.groupby("data_year").size(), "usable": plans.groupby("data_year").size()})
by_year["not_usable"] = by_year["all"] - by_year["usable"]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.bar(by_year.index, by_year["usable"], color=TEAL, label="Usable for rates")
ax.bar(by_year.index, by_year["not_usable"], bottom=by_year["usable"], color="#d1d5db", hatch="//", edgecolor="white", label="Suppressed, blank or inconsistent")
for x, r in by_year.iterrows():
    ax.text(x, r["all"] + 80, f"{r['usable'] / r['all']:.0%} usable", ha="center")
ax.set(xlabel="Data year", ylabel="Plan records", title="How many plan records survive cleaning", ylim=(0, by_year["all"].max() * 1.15))
ax.set_xticks(by_year.index)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig_alt(f"Stacked bar chart by data year of medical plan records, with {int(usable.sum()):,} of {len(d):,} usable for denial rates.", "step4_cleaning_funnel")

# %% md
# ### Structure of the prepared tables
# The cleaned data is saved as two tidy tables (one row per plan-year, one row per insurer-year) so every later step starts from the same prepared files, not from the raw spreadsheets. This is the column list ("data dictionary") of the plan table, followed by a check that the saved files match what was just built.

# %% code
dictionary = pd.DataFrame({"column": plans.columns, "type": plans.dtypes.astype(str).to_numpy(),
                           "non_missing": plans.notna().sum().to_numpy(),
                           "example": ["(insurer name, not shown)" if c == "issuer_name" else str(plans[c].dropna().iloc[0]) for c in plans.columns]})
show(dictionary, fmt={"non_missing": "{:,}"})

for name, frame in {"tic_plans": plans, "tic_issuers": issuers}.items():
    path = T.ROOT / "data" / f"{name}.parquet"
    if path.exists():
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path), check_dtype=False)
        print(f"data/{name}.parquet: {len(frame):,} rows x {frame.shape[1]} columns, identical to the table just built")
    else:
        frame.to_parquet(path, index=False)
        print(f"data/{name}.parquet: saved ({len(frame):,} rows x {frame.shape[1]} columns)")

# %% md
# **Data year.** CMS says each release holds claims from two plan years earlier, so data year is the release year minus 2. That comes from the CMS description, not from anything inside the files, so it has not been confirmed independently.

# %% md
# ## Step 5. Explore the Clean Data
#
# Four questions: how common are denials and is it changing, why are claims denied, how much do plans differ, and do appeals work?
#
# ### 5a. How often are claims denied?
# The rate is **claims-weighted**: total denied divided by total received, so a big insurer counts for more than a small one.

# %% code
trend = pd.DataFrame(A.trend(issuers))
show(trend, fmt={"claims": "{:,.0f}", "denied": "{:,.0f}", "rate": "{:.1%}"})

fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.plot(trend.data_year, trend.rate * 100, marker="o", color=TEAL, lw=2)
for x, y in zip(trend.data_year, trend.rate * 100):
    ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 9), ha="center")
ax.set(ylim=(0, 30), xlabel="Data year", ylabel="Claims denied (%)", title="Share of claims denied, all reporting insurers")
ax.set_xticks(trend.data_year)
fig_alt("Line chart of the share of claims denied by data year: " + ", ".join(f"{int(a)} {b:.1%}" for a, b in zip(trend.data_year, trend.rate)) + ".", "step5a_trend")
note(f"About 1 in 5 claims is denied: from {trend.rate.min():.1%} ({int(trend.data_year[trend.rate.idxmin()])}) to {trend.rate.max():.1%} ({int(trend.data_year[trend.rate.idxmax()])}). The counting method changed in the 2024 release, so small year-to-year moves should not be over-read.")

# %% code
by_plan = plans.groupby("data_year").apply(lambda g: g.plan_denied.sum() / g.plan_received.sum(), include_groups=False)
cross = pd.DataFrame({"insurer_totals": trend.set_index("data_year").rate, "plan_table": by_plan})
cross["gap_points"] = (cross.insurer_totals - cross.plan_table) * 100
show(cross.reset_index(), fmt={"insurer_totals": "{:.1%}", "plan_table": "{:.1%}", "gap_points": "{:+.1f}"})
worst_year = cross.gap_points.abs().idxmax()
note(f"The national rate worked out two independent ways (from the insurer totals, and from the usable plan rows) agrees within {cross.gap_points.abs().drop(worst_year).max():.1f} points in every year except {int(worst_year)}, where the two differ by {cross.gap_points[worst_year]:+.1f} points. The plan table covers only plans with usable counts, so some difference is expected.")

# %% md
# ### 5b. Why are claims denied?
# Only the 2024 and later releases use ten reason categories, and only rows whose reasons add up to the denied total (within 10 percent) are used.

# %% code
reasons, n_ok, n_all = A.reasons(plans)
rs = pd.DataFrame(reasons)
show(rs, fmt={"share": "{:.1%}", "claims": "{:,.0f}"})

fig, ax = plt.subplots(figsize=(7.5, 3.8))
rs_plot = rs.iloc[::-1]
ax.barh(rs_plot.reason, rs_plot.share * 100, color=TEAL)
for i, s in enumerate(rs_plot.share * 100):
    ax.text(s + 0.4, i, f"{s:.1f}%", va="center")
ax.set(xlabel="Share of denied claims (%)", title="Reasons given for denial (2024 to 2026 releases)", xlim=(0, rs.share.max() * 100 + 6))
ax.grid(axis="y", visible=False)
fig_alt("Horizontal bar chart of denial reasons; largest is " + f"{rs.reason[0]} at {rs.share[0]:.1%}, then {rs.reason[1]} at {rs.share[1]:.1%}.", "step5b_reasons")
note(f"Only {n_ok:,} of {n_all:,} plan rows in these releases have reason counts that add up, and the largest group is \"{rs.reason[0]}\" ({rs.share[0]:.0%}), which says little. Treat the split as a rough guide.")

# %% code
pr = plans[plans.puf_year >= 2024].copy()
rcols = list(A.REASON_LABELS)
pr["rsum"] = pr[rcols].sum(axis=1, min_count=1)
used = pr[(pr.rsum / pr.plan_denied).between(0.9, 1.1)]
other = used.groupby("issuer_id").reason_other.sum().sort_values(ascending=False)
by_insurer = used.groupby("issuer_id")[rcols].sum()
by_insurer = by_insurer.div(by_insurer.sum(axis=1), axis=0)
overall_other = rs.loc[rs.reason == "Other reason", "share"].iloc[0]
note(f"These reason counts come from {used.issuer_id.nunique()} insurers and are very uneven. The five insurers with the most \"Other reason\" denials account for {other.iloc[:5].sum() / other.sum():.0%} of all of them, {int((by_insurer.reason_other >= 0.5).sum())} insurers give \"Other reason\" for half or more of their denials, and the typical (median) insurer's \"Other\" share is {by_insurer.reason_other.median():.0%}. The pooled {overall_other:.0%} therefore reflects the largest insurers more than a typical one.")

# %% md
# ### 5c. How much do plans differ?
# Plans with at least 1,000 claims (so one or two claims cannot swing the rate).

# %% code
sp = A.spread(plans)
big = plans[plans.plan_received >= 1000]
bins = pd.DataFrame(sp["bins"])
print(f"plans with 1,000+ claims: {sp['n']:,}")
print(f"10th percentile {sp['p10']:.1%} | median {sp['median']:.1%} | 90th percentile {sp['p90']:.1%}")

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.bar((bins.lo + bins.hi) / 2 * 100, bins.plans, width=4.6, color=TEAL)
top = bins.plans.max()
for v, lab, ls, side, height in [(sp["p10"], "10th", ":", "right", 1.0), (sp["median"], "median", "-", "center", 1.1), (sp["p90"], "90th", ":", "left", 1.0)]:
    ax.axvline(v * 100, color=ORANGE, ls=ls, lw=2)
    ax.text(v * 100 + {"right": -0.6, "center": 0, "left": 0.6}[side], top * height, f"{lab} {v:.1%}", color=INK, va="bottom", ha=side)
ax.set(xlabel="Plan denial rate (%, last bar is 60% and above)", ylabel="Number of plans", title="Plans differ widely in how often claims are denied", ylim=(0, top * 1.22))
fig_alt(f"Histogram of denial rates across {sp['n']:,} plans; the middle 80 percent lie between {sp['p10']:.1%} and {sp['p90']:.1%}, median {sp['median']:.1%}.", "step5c_spread")
ext = {t: big[big.denial_rate >= t] for t in (0.6, 0.8)}
note(f"{len(ext[0.6])} of the {sp['n']:,} plans ({len(ext[0.6]) / sp['n']:.2%}) deny 60% or more of their claims, and {len(ext[0.8])} plans from {ext[0.8].issuer_id.nunique()} insurers deny 80% or more. Such extremes may be real or reporting quirks. They are kept in the analysis, and they are the worst misses of the model in Step 8c.")

# %% md
# Is that spread explained by what kind of plan it is? Two views, with all data years pooled.
#
# **First view: the denial rate for each type of plan.** Each row is one value of one plan attribute, and the claims-weighted denial rate of the plans that have it. The attributes are **metal level** (the plan tier: Bronze, Silver, Gold, Platinum, Catastrophic, and "Bronze Expanded", a variant of the bronze tier), **plan type** (how the plan's provider network and referrals work: HMO, PPO, EPO, POS) and **market** (Individual, or small-business SHOP). The three blocks each cover the same 10,138 plans, so the `plans` column adds up to the same total in each block.
#
# **Second view: how much of the plan-to-plan spread each attribute explains.** If knowing a plan's attribute told you its denial rate, its group would explain most of the spread. This is the claims-weighted R squared: the share of the variation between plans that disappears when each plan is replaced by its group's average. It describes the data we have; it is not a forecast.

# %% code
## Claims-weighted denial rate for each value of one plan attribute (plans with 1,000+ claims).
def group_rates(col):
    g = big.groupby(col).agg(plans=("plan_id", "size"), claims=("plan_received", "sum"), denied=("plan_denied", "sum"))
    g["rate"] = g["denied"] / g["claims"]
    return g.reset_index().rename(columns={col: "group"}).assign(label=col)

labels = pd.concat([group_rates(c) for c in ["metal", "plan_type", "market"]])
show(labels[["label", "group", "plans", "rate"]].rename(columns={"label": "plan_attribute", "group": "value", "rate": "denial_rate"}).reset_index(drop=True),
     fmt={"denial_rate": "{:.1%}"})
states = group_rates("state").sort_values("rate")

# %% code
y_all, w_all = big.denial_rate.to_numpy(), big.plan_received.to_numpy()
total_ss = np.sum(w_all * (y_all - np.average(y_all, weights=w_all)) ** 2)


## Share of the plan-to-plan variation explained by knowing a plan's group (one column name, or a list of them).
def share_explained(keys):
    key = big[keys].astype(str).agg("|".join, axis=1) if isinstance(keys, list) else big[keys].astype(str)
    g = big.assign(wy=y_all * w_all, w=w_all).groupby(key.to_numpy())[["wy", "w"]].transform("sum")
    return 1 - np.sum(w_all * (y_all - (g["wy"] / g["w"]).to_numpy()) ** 2) / total_ss


explained = pd.DataFrame({"what_is_known_about_the_plan": ["Market", "Metal level", "Plan type", "State", "Insurer", "Insurer and year"],
                          "share_of_variation_explained": [share_explained(k) for k in ["market", "metal", "plan_type", "state", "issuer_id", ["issuer_id", "data_year"]]]})
show(explained, fmt={"share_of_variation_explained": "{:.1%}"})
e = explained.set_index("what_is_known_about_the_plan").share_of_variation_explained
assert abs(e["Insurer and year"] - A.insurer_share(plans)) < 1e-9, "disagrees with the insurer-and-year figure used elsewhere"
note(f"Plan type, metal level and market each explain little ({e['Plan type']:.1%}, {e['Metal level']:.1%} and {e['Market']:.1%}). State explains {e['State']:.0%}, which probably reflects which insurers operate there: the insurer alone explains {e['Insurer']:.0%}, and the insurer together with the year {e['Insurer and year']:.0%}. Step 7 tests whether such labels can predict denial rates for insurers not yet seen.")

# %% code
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.scatter(range(len(states)), states.rate * 100, s=np.clip(states.claims / states.claims.max() * 160, 12, 160), color=TEAL)
ax.axhline(sp["median"] * 100, color=ORANGE, ls="-", lw=1.5)
ax.text(len(states) - 1, sp["median"] * 100 + 0.6, "median plan", ha="right", color=INK)
ax.set(xlabel=f"{len(states)} states, lowest to highest (dot size = claims)", ylabel="Claims denied (%)", title="Denial rate by state (plans with 1,000+ claims)", ylim=(0, 40))
ax.set_xticks([])
fig_alt(f"Dot chart of the claims-weighted denial rate in {len(states)} states, from {states.rate.min():.1%} to {states.rate.max():.1%}.", "step5c_states")

# %% md
# ### 5d. Which insurers are behind the spread?
# Plans of the same insurer tend to look alike. This chart shows each plan (one dot) for the 12 insurers with the most claims in the latest data year. Insurers are labelled A to L instead of by name, because CMS says these numbers are not a measure of quality.

# %% code
latest = big[big.data_year == big.data_year.max()]
top = latest.groupby("issuer_id").plan_received.sum().nlargest(12).index
sub = latest[latest.issuer_id.isin(top)].copy()
order = sub.groupby("issuer_id").denial_rate.median().sort_values().index
code = {iid: chr(65 + i) for i, iid in enumerate(order)}
sub["insurer"] = sub.issuer_id.map(code)

rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for iid, letter in code.items():
    r = sub[sub.issuer_id == iid].denial_rate * 100
    ax.scatter(ord(letter) - 65 + rng.uniform(-0.18, 0.18, len(r)), r, s=18, color=TEAL, alpha=0.8)
ax.set_xticks(range(12), list(code.values()))
ax.set(xlabel="Insurer (anonymised, ordered by median plan rate)", ylabel="Plan denial rate (%)", title=f"Plan denial rates inside the 12 largest insurers, data year {int(big.data_year.max())}")
fig_alt("Dot plot of plan denial rates for the 12 largest insurers; insurers differ clearly and plans inside an insurer are often close together.", "step5d_insurers")
share = A.insurer_share(plans)
note(f"Knowing only the insurer and the year explains {share:.0%} of the plan-to-plan variation (weighted R squared). That describes the past; it is not a forecast. It also hints at the modelling problem in Step 6: labels such as state or metal level do not identify the insurer.")

# %% md
# ### 5e. Do appeals work?
# Share of **internal appeals** (asking the insurer to look again) that ended with the denial overturned.

# %% code
ap = issuers.groupby("data_year").agg(denied=("issuer_denied", "sum"), filed=("int_filed", "sum"), overturned=("int_over", "sum")).reset_index()
ap["overturned_share"] = ap.overturned / ap.filed
ap["appeals_per_100_denials"] = ap.filed / ap.denied * 100
show(ap, fmt={"denied": "{:,.0f}", "filed": "{:,.0f}", "overturned": "{:,.0f}", "overturned_share": "{:.1%}", "appeals_per_100_denials": "{:.2f}"})

fig, ax = plt.subplots(figsize=(7.5, 3.3))
ax.bar(ap.data_year, ap.overturned_share * 100, color=TEAL)
for x, v in zip(ap.data_year, ap.overturned_share * 100):
    ax.text(x, v + 1, f"{v:.0f}%", ha="center")
ax.set(ylim=(0, 60), xlabel="Data year", ylabel="Internal appeals overturned (%)", title="Share of internal appeals that reversed the denial")
ax.set_xticks(ap.data_year)
fig_alt("Bar chart of the share of internal appeals overturned by data year, between " + f"{ap.overturned_share.min():.0%} and {ap.overturned_share.max():.0%}.", "step5e_appeals")
note(f"{ap.overturned_share.min():.0%} to {ap.overturned_share.max():.0%} of internal appeals reversed the denial, but only about {ap.appeals_per_100_denials.min():.1f} to {ap.appeals_per_100_denials.max():.1f} appeals are filed per 100 denials, so most denials are never appealed. Appeals that get filed are probably not a random sample of denials.")

# %% code
rows = []
for year, g in issuers.groupby("data_year"):
    g = g.sort_values("int_filed", ascending=False)
    rest = g.iloc[1:]
    rows.append({"data_year": year, "appeals_filed": g.int_filed.sum(), "largest_filer_share": g.int_filed.iloc[0] / g.int_filed.sum(),
                 "overturned_all": g.int_over.sum() / g.int_filed.sum(), "overturned_without_largest_filer": rest.int_over.sum() / rest.int_filed.sum()})
conc_ap = pd.DataFrame(rows)
show(conc_ap, fmt={"appeals_filed": "{:,.0f}", "largest_filer_share": "{:.0%}", "overturned_all": "{:.1%}", "overturned_without_largest_filer": "{:.1%}"})
top = conc_ap.loc[conc_ap.largest_filer_share.idxmax()]
appeal_flag = ""
if top.largest_filer_share > 0.3:
    appeal_flag = f" The {int(top.data_year)} figure is inflated by a single insurer that filed {top.largest_filer_share:.0%} of that year's appeals."
note(f"In {int(top.data_year)} one insurer filed {top.largest_filer_share:.0%} of all internal appeals, so that year's appeals per 100 denials mostly reflects that one insurer. Leaving the largest filer out of every year, the overturned share ranges from {conc_ap.overturned_without_largest_filer.min():.0%} to {conc_ap.overturned_without_largest_filer.max():.0%} (all insurers: {conc_ap.overturned_all.min():.0%} to {conc_ap.overturned_all.max():.0%}), so the overturn result is not driven by one insurer.")

# %% md
# ## Step 6. Set Up the Machine Learning Task
#
# **Question.** Can plan details alone predict a plan's denial rate? The details are state, metal level (bronze, silver and so on), plan type (HMO, PPO and so on), market, whether the insurer is new to the exchange, and year. The target is the plan's denial rate, with each plan **weighted by its number of claims**.
#
# **Models.** Ridge regression (a straight-line model with a penalty), LightGBM and XGBoost (both gradient-boosted decision trees). Their settings are fixed in advance, not tuned on the test data.
#
# **Baselines (no learning).** Always guess the overall average; guess the plan's state average; guess the plan repeats its insurer's rate from the previous year. A model is only useful if it beats these.
#
# **Two tests, because one would mislead:**
# - **Test A, a brand-new insurer.** Five-fold cross-validation **grouped by issuer ID** (the insurer's registered ID): every plan with the same issuer ID is in the same fold, so the model is always scored on issuer IDs it never saw. One company can have several issuer IDs, so Step 8f repeats the test holding out whole companies. Without grouping, the model could memorise insurers (see Step 8).
# - **Test B, the future.** Train on data years 2021 and 2022, test on 2023 and 2024, with the insurer's own previous-year rate as an extra feature.
#
# **Metric.** Weighted mean absolute error in **percentage points** (typical size of the miss), with a 95 percent range from resampling whole insurers 400 times (so insurers with many plans do not make the range look tighter than it is). R squared is measured against guessing the overall average (above 0 is better than the average).
#
# The real code for the models and the metric:

# %% code
source(A.make_models, A.mae_ci, A.score_row)

# %% md
# **Leakage check.** Before trusting any score, prove the splits are clean: no issuer ID on both sides in Test A (Step 8f also holds out whole companies), and no row in both training and test years in Test B.

# %% code
p = plans[plans.plan_received >= 1000].reset_index(drop=True)
rows = []
for k, (tr, te) in enumerate(GroupKFold(5).split(p, groups=p.issuer_id), 1):
    shared = set(p.issuer_id[tr]) & set(p.issuer_id[te])
    assert not shared, "an insurer is in both train and test"
    rows.append({"fold": k, "train_plans": len(tr), "test_plans": len(te), "test_insurers": p.issuer_id[te].nunique(), "insurers_in_both": len(shared)})
show(pd.DataFrame(rows))

prev = issuers[["data_year", "market", "state", "issuer_id", "denial_rate"]].copy()
prev["data_year"] += 1
pb = plans[plans.plan_received >= 1000].merge(prev.rename(columns={"denial_rate": "prev_rate"}), on=["data_year", "market", "state", "issuer_id"])
train_years, test_years = sorted(int(v) for v in pb[pb.data_year <= 2022].data_year.unique()), sorted(int(v) for v in pb[pb.data_year >= 2023].data_year.unique())
assert max(train_years) < min(test_years)
print(f"\nTest B: train years {train_years} ({(pb.data_year <= 2022).sum():,} plans), test years {test_years} ({(pb.data_year >= 2023).sum():,} plans)")
print("Test B plans need the insurer's previous-year rate, so fewer plans qualify than in Test A.")

# %% md
# ## Step 7. Train and Validate
#
# ### 7a. Test A: a brand-new insurer
# This is the code that runs the test (it is the real function):

# %% code
source(A.model_unseen)

# %% code
## Dot chart of each model's typical miss with its 95 percent range. Gray squares are baselines, teal circles are learning models.
def plot_models(rows, title, name):
    rows = sorted(rows, key=lambda r: r["mae"])
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(rows) + 1.6))
    for i, r in enumerate(rows):
        ml = r["kind"] == "Machine learning"
        ax.errorbar(r["mae"], i, xerr=[[r["mae"] - r["mae_ci"][0]], [r["mae_ci"][1] - r["mae"]]], fmt="o" if ml else "s",
                    color=TEAL if ml else GRAY, capsize=4, ms=7)
        ax.text(r["mae_ci"][1] + 0.1, i, f"{r['mae']:.2f}", va="center")
    ax.set_yticks(range(len(rows)), [r["model"] for r in rows])
    ax.invert_yaxis()
    ax.set(xlabel="Typical miss in percentage points (lower is better), with 95% range", title=title, xlim=(0, max(r["mae_ci"][1] for r in rows) + 1.2))
    ax.legend(handles=[Line2D([], [], marker="o", color=TEAL, ls="", label="Machine learning"), Line2D([], [], marker="s", color=GRAY, ls="", label="Baseline (no learning)")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig_alt(title + ": " + "; ".join(f"{r['model']} {r['mae']:.2f}" for r in rows) + " percentage points.", name)


## Table of one test: typical miss with range, and R squared against the overall average.
def result_table(rows):
    t = pd.DataFrame([{"model": r["model"], "type": r["kind"], "typical_miss_pts": f"{r['mae']:.2f} ({r['mae_ci'][0]:.2f} to {r['mae_ci'][1]:.2f})", "r2_vs_average": r["r2"]} for r in rows])
    show(t, fmt={"r2_vs_average": "{:+.3f}"})


ua = A.model_unseen(plans)
print(f"Test A: {ua['n_plans']:,} plans from {ua['n_insurers']} insurers")
result_table(ua["rows"])
plot_models(ua["rows"], "Test A: plans of insurers the model has never seen", "step7a_test_a")
best_a = min(ua["rows"], key=lambda r: r["mae"])
avg_a = next(r for r in ua["rows"] if r["model"] == "Overall average")
note(f"Best on Test A is \"{best_a['model']}\" at {best_a['mae']:.2f} points; guessing the overall average gives {avg_a['mae']:.2f}. " + ("No learning model beat the simple average." if best_a["kind"] == "Baseline" else "A learning model did beat the baselines."))

# %% md
# ### 7b. Test B: forecast the next years

# %% code
source(A.model_forecast)

# %% code
uf = A.model_forecast(plans, issuers)
print(f"Test B: trained on {uf['n_train']:,} plans (data years 2021 and 2022), tested on {uf['n_test']:,} plans (2023 and 2024)")
result_table(uf["rows"])
plot_models(uf["rows"], "Test B: forecasting 2023 and 2024", "step7b_test_b")
best_b = min(uf["rows"], key=lambda r: r["mae"])
avg_b = next(r for r in uf["rows"] if r["model"] == "Overall average")
last = next(r for r in uf["rows"] if r["model"] == "Insurer's rate last year")
note(f"Best on Test B is \"{best_b['model']}\" at {best_b['mae']:.2f} points versus {avg_b['mae']:.2f} for the overall average (range {best_b['mae_ci'][0]:.2f} to {best_b['mae_ci'][1]:.2f}). "
     f"Repeating the insurer's last-year rate misses by {last['mae']:.2f}, worse than the average. The ranges overlap, so a gap of a few tenths of a point is within noise.")

# %% md
# ## Step 8. Extra Validation: Where Is the Model Wrong?
#
# A single average error hides problems. This step re-creates the Test A predictions for LightGBM (and checks they match the numbers above exactly), then looks at calibration, subgroups, the worst misses, and a deliberately wrong "leaky" test to show why grouping by insurer matters.

# %% code
cat = ["state", "metal", "plan_type", "market"]
Xt = p[cat + ["issuer_new", "data_year"]].copy()
for c in cat:
    Xt[c] = Xt[c].astype("category")
y, w, g = p.denial_rate.to_numpy(), p.plan_received.to_numpy(), p.issuer_id

oof, base = np.zeros(len(p)), np.zeros(len(p))
for tr, te in GroupKFold(5).split(Xt, y, g):
    m = A.make_models()["LightGBM"]
    m.fit(Xt.iloc[tr], y[tr], sample_weight=w[tr])
    oof[te] = m.predict(Xt.iloc[te])
    base[te] = np.average(y[tr], weights=w[tr])

wmae = lambda pred, mask=slice(None): float(np.average(abs(y - pred)[mask], weights=w[mask]) * 100)
lgb_row = next(r for r in ua["rows"] if r["model"] == "LightGBM")
assert abs(wmae(oof) - lgb_row["mae"]) < 1e-9, "re-created predictions differ from the Test A result"
print(f"LightGBM Test A typical miss re-created: {wmae(oof):.4f} points (matches {lgb_row['mae']:.4f})")
print(f"Overall-average baseline: {wmae(base):.4f} points")

# %% md
# ### 8a. Calibration: are predictions the right size?
# Plans are sorted by predicted rate into ten equal groups. If the model were useful, the predicted and actual averages would rise together along the diagonal.

# %% code
dec = pd.qcut(pd.Series(oof), 10, duplicates="drop")
cal = pd.DataFrame({"pred": oof * w, "act": y * w, "w": w, "decile": dec}).groupby("decile", observed=True).agg(pred=("pred", "sum"), act=("act", "sum"), w=("w", "sum"), plans=("w", "size"))
cal["predicted"], cal["actual"] = cal.pred / cal.w, cal.act / cal.w
cal = cal.reset_index(drop=True)
cal.index = cal.index + 1
cal.insert(0, "group", cal.index)
show(cal[["group", "plans", "predicted", "actual"]].reset_index(drop=True), fmt={"predicted": "{:.1%}", "actual": "{:.1%}"})

fig, ax = plt.subplots(figsize=(5.2, 4.6))
lim = (min(cal.predicted.min(), cal.actual.min()) - 0.02, max(cal.predicted.max(), cal.actual.max()) + 0.02)
ax.plot(lim, lim, color=GRAY, ls="--", label="perfect")
ax.scatter(cal.predicted, cal.actual, color=TEAL, s=45, label="LightGBM, ten groups", zorder=3)
ax.set(xlim=lim, ylim=lim, xlabel="Average predicted denial rate", ylabel="Average actual denial rate", title="Calibration on unseen insurers")
ax.xaxis.set_major_locator(plt.MultipleLocator(0.05))
ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend(frameon=False, loc="upper left")
fig_alt("Calibration chart: average predicted versus actual denial rate in ten groups for unseen insurers, compared with the perfect diagonal.", "step8a_calibration")
corr = np.corrcoef(cal.predicted, cal.actual)[0, 1]
wider = (cal.predicted.max() - cal.predicted.min()) > (cal.actual.max() - cal.actual.min())
note(f"Predictions span {cal.predicted.min():.1%} to {cal.predicted.max():.1%}, but the actual averages in those ten groups span only {cal.actual.min():.1%} to {cal.actual.max():.1%} (correlation of the ten points {corr:.2f}). " + ("The model is overconfident: it separates plans much more than reality does, and the group it rates highest, " + f"{cal.predicted.iloc[-1]:.1%}, actually averaged {cal.actual.iloc[-1]:.1%}." if wider else "The model's spread is no wider than reality's."))

# %% md
# ### 8b. Subgroups: who does the model fail?
# Typical miss for LightGBM versus the plain average inside each subgroup. A positive difference means the model is **worse** than guessing the average there.

# %% code
size_band = pd.cut(pd.Series(w), [999, 10_000, 100_000, np.inf], labels=["1,000 to 10,000 claims", "10,000 to 100,000", "over 100,000"])
groups = {"metal level": p.metal, "market": p.market, "plan size": size_band, "data year": p.data_year}
rows = []
for gname, series in groups.items():
    for level in sorted(series.dropna().unique().tolist(), key=str):
        mask = (series == level).to_numpy()
        if mask.sum() >= 30:
            rows.append({"subgroup": gname, "level": str(level), "plans": int(mask.sum()), "lightgbm": wmae(oof, mask), "average": wmae(base, mask)})
sub = pd.DataFrame(rows)
sub["lightgbm_minus_average"] = sub.lightgbm - sub.average
show(sub, fmt={"lightgbm": "{:.2f}", "average": "{:.2f}", "lightgbm_minus_average": "{:+.2f}"})
worse = sub[sub.lightgbm_minus_average > 0]
note(f"LightGBM is worse than the plain average in {len(worse)} of {len(sub)} subgroups (largest gap {sub.lightgbm_minus_average.max():+.2f} points) and better in {len(sub) - len(worse)} (largest gain {sub.lightgbm_minus_average.min():+.2f}). Subgroups with fewer than 30 plans are left out.")

# %% md
# ### 8c. The biggest misses

# %% code
err = pd.DataFrame({"state": p.state, "metal": p.metal, "data_year": p.data_year, "claims": w, "actual": y, "predicted": oof})
err["miss_points"] = (err.predicted - err.actual) * 100
show(err.reindex(err.miss_points.abs().sort_values(ascending=False).index).head(8).reset_index(drop=True),
     fmt={"claims": "{:,.0f}", "actual": "{:.1%}", "predicted": "{:.1%}", "miss_points": "{:+.1f}", "data_year": "{:d}"})
big_miss = (err.miss_points.abs() > 20).mean()
note(f"{big_miss:.1%} of plans are missed by more than 20 points. The worst misses are plans with actual denial rates of {err.actual.nlargest(8).min():.0%} or more while the model predicted about {err.predicted.loc[err.actual.nlargest(8).index].median():.0%}. Such extreme rates may be real or may be reporting quirks; the data cannot tell which, and plan labels do not predict them.")

# %% md
# ### 8d. What a leaky test would have claimed
# The wrong way to test: split plans **at random** and give the model the insurer's ID. Other plans of the same insurer and year are then in the training data, so the model just remembers the insurer. This is shown only to demonstrate the trap. **Do not read it as a real result.**

# %% code
Xl = Xt.copy()
Xl["issuer_id"] = p.issuer_id.astype("category")
leaky = np.zeros(len(p))
for tr, te in KFold(5, shuffle=True, random_state=0).split(Xl):
    m = A.make_models()["LightGBM"]
    m.fit(Xl.iloc[tr], y[tr], sample_weight=w[tr])
    leaky[te] = m.predict(Xl.iloc[te])
res = pd.DataFrame({"test": ["Honest: unseen insurers (Test A)", "Wrong: random split, insurer ID given"],
                    "lightgbm_typical_miss_pts": [wmae(oof), wmae(leaky)]})
show(res, fmt={"lightgbm_typical_miss_pts": "{:.2f}"})
note(f"The leaky test reports a miss of {wmae(leaky):.2f} points, far better than the honest {wmae(oof):.2f}, and would have made the model look strong. It cannot be used for a plan from an insurer that is not in the data, which is why Test A groups by insurer.")

# %% md
# ### 8e. Is each model really better or worse than the average? A paired comparison
# Overlapping ranges in Step 7 are a cautious test, because every model is scored on the same plans. A **paired** comparison resamples whole insurers (1,000 times) and measures the **difference in typical miss between a model and the overall average**. If the 95 percent range of the difference stays below zero the model is reliably better; above zero reliably worse; across zero, no clear difference.

# %% code
## Difference in weighted typical miss (model minus average, percentage points) with a 95 percent range from resampling whole insurers.
def paired_diff(y, model, ref, w, groups, n=1000, seed=0):
    gi = pd.factorize(groups)[0]
    k = gi.max() + 1
    a, b, d = np.bincount(gi, w * abs(y - model), k), np.bincount(gi, w * abs(y - ref), k), np.bincount(gi, w, k)
    idx = np.random.default_rng(seed).integers(0, k, (n, k))
    diffs = (a[idx].sum(1) - b[idx].sum(1)) / d[idx].sum(1) * 100
    return float((a.sum() - b.sum()) / d.sum() * 100), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


## Re-create the Test B predictions (same split and features as A.model_forecast) so they can be compared pair by pair.
pbm = pb.reset_index(drop=True)
Xb = pbm[cat + ["issuer_new", "prev_rate"]].copy()
for c in cat:
    Xb[c] = Xb[c].astype("category")
Xdb = pd.get_dummies(pbm[cat + ["issuer_new", "prev_rate"]], columns=cat, dtype=float)
yb, wb, gb = pbm.denial_rate.to_numpy(), pbm.plan_received.to_numpy(), pbm.issuer_id
tr_b, te_b = np.where(pbm.data_year <= 2022)[0], np.where(pbm.data_year >= 2023)[0]
pred_b = A.fit_predict(A.make_models(), Xb, Xdb, yb, wb, tr_b, te_b)
avg_b_pred = np.full(len(te_b), np.average(yb[tr_b], weights=wb[tr_b]))
lgb_b = next(r for r in uf["rows"] if r["model"] == "LightGBM")
assert abs(float(np.average(abs(yb[te_b] - pred_b["LightGBM"]), weights=wb[te_b]) * 100) - lgb_b["mae"]) < 1e-9, "Test B re-creation differs"

rows = [dict(test="A: unseen insurers", model="LightGBM", **dict(zip(["difference", "low", "high"], paired_diff(y, oof, base, w, g))))]
for name in ["Ridge regression", "LightGBM", "XGBoost"]:
    rows.append(dict(test="B: forecast", model=name, **dict(zip(["difference", "low", "high"], paired_diff(yb[te_b], pred_b[name], avg_b_pred, wb[te_b], gb.iloc[te_b])))))
pd_tbl = pd.DataFrame(rows)
pd_tbl["verdict"] = np.where(pd_tbl.high < 0, "reliably better", np.where(pd_tbl.low > 0, "reliably worse", "no clear difference"))
show(pd_tbl, fmt={"difference": "{:+.2f}", "low": "{:+.2f}", "high": "{:+.2f}"})
note("Negative means better than guessing the average. " + "; ".join(f"{r.model} in test {r.test[0]}: {r.difference:+.2f} points ({r.low:+.2f} to {r.high:+.2f}), {r.verdict}" for r in pd_tbl.itertuples()) + ".")

# %% md
# ### 8f. Robustness: hold out whole companies, not just issuer IDs
# Test A holds out issuer IDs, but one company can sell under several IDs (often one per state). Plans of the same company in different folds could make the models look better than they should on a truly new insurer. This repeats Test A holding out **all IDs of a company together**, matched by name, and then by **brand** (the first word of the name), which is stricter but may lump together unrelated companies that share a first word, such as "Blue". Name matching is crude, so some overlap between related companies can remain.

# %% code
company = plans.issuer_name.str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.strip()
shared_ids = plans[plans.plan_received >= 1000].assign(company=company).groupby("company").issuer_id.nunique()
print(f"issuer IDs: {plans[plans.plan_received >= 1000].issuer_id.nunique()} | companies by name: {shared_ids.shape[0]} | companies with more than one issuer ID: {int((shared_ids > 1).sum())}")
keys = {"company name": company, "brand (first word of name)": company.str.split().str[0]}
results = {"issuer ID (Test A above)": ua}
for label, key in keys.items():
    results[label] = A.model_unseen(plans.assign(issuer_id=key))
robust = pd.DataFrame({label: {r["model"]: f"{r['mae']:.2f} ({r['mae_ci'][0]:.2f} to {r['mae_ci'][1]:.2f})" for r in res["rows"]} for label, res in results.items()})
robust.loc["groups held out together"] = [res["n_insurers"] for res in results.values()]
show(robust.rename_axis("typical miss in points (95% range)"))
wins = []
for label, res in results.items():
    base_mae = next(r for r in res["rows"] if r["model"] == "Overall average")["mae"]
    wins += [f"{r['model']} ({label})" for r in res["rows"] if r["kind"] == "Machine learning" and r["mae"] < base_mae]
robust_ok = not wins
note(("Under all three groupings no learning model has a lower typical miss than guessing the overall average, so the Test A conclusion does not depend on how insurers are grouped. " if robust_ok else
      "Some learning models beat the overall average under at least one grouping: " + ", ".join(wins) + ". The Test A conclusion depends on the grouping. ")
     + "The ranges widen as the groups get coarser, as expected with fewer independent groups.")

# %% md
# ## Step 9. Results, Limits and What Was Verified

# %% code
first, last_y = trend.iloc[0], trend.iloc[-1]
summary = pd.DataFrame([
    {"question": "How often are claims denied?", "result": f"{trend.rate.min():.1%} to {trend.rate.max():.1%} by data year ({last_y.rate:.1%} in {int(last_y.data_year)})"},
    {"question": "How much do plans differ?", "result": f"Middle 80 percent of plans: {sp['p10']:.1%} to {sp['p90']:.1%} (median {sp['median']:.1%}, {sp['n']:,} plans with 1,000+ claims)"},
    {"question": "Do appeals work?", "result": f"{ap.overturned_share.min():.0%} to {ap.overturned_share.max():.0%} of internal appeals overturned the denial"},
    {"question": "Test A: plan details only, unseen insurers", "result": f"Best \"{best_a['model']}\" {best_a['mae']:.2f} points vs overall average {avg_a['mae']:.2f}"},
    {"question": "Test B: forecast 2023 and 2024", "result": f"Best \"{best_b['model']}\" {best_b['mae']:.2f} points vs overall average {avg_b['mae']:.2f}; last year's rate {last['mae']:.2f}; paired comparison: " + ", ".join(f"{r.model} {r.verdict}" for r in pd_tbl[pd_tbl.test.str.startswith("B")].itertuples())},
])
show(summary)

# %% md
# **Conclusion.** About one claim in five is denied, plans differ a lot, and a large share of the appeals that are filed succeed. Machine learning on the labels that real public data provides (state, metal level, plan type, market, year) did **not** beat simply guessing the average: on insurers the model had never seen, LightGBM was reliably **worse** than the average (paired comparison, Step 8e). When forecasting later years with the insurer's own previous-year rate added, no model was reliably better or worse than the average; the best point estimate was a small gain that is inside the margin of error. Most of the variation sits with **which insurer** and **which year**, which plan labels cannot see. This is a result for these models, with settings fixed in advance, on these features and this much data. It is not proof that prediction is impossible: tuned or better-chosen models, more years of data and more informative features could do better and might lead to more useful insights, but those are ideas to test (see below), not findings. A model that is actually useful for a team that manages claims and denials would most likely need claim-level detail (procedure, diagnosis, payer rules, documentation), which is private and not in this data.
#
# ### What Could Improve the Results
# These are ideas to test, not findings. Each would have to be judged with the same leakage-safe validation used here, and tuning must never touch the test data.
# - **Tune and refine the models.** Search the settings (for example stronger regularisation, fewer trees) inside each training fold, using insurer-grouped cross-validation. Also try models that share information across plans of the same insurer, or that predict the change from last year's rate instead of the rate itself.
# - **Use more data.** CMS also publishes 2021 and 2027 releases at the same address pattern, which are not used here. More years would give the forecast test enough power to tell a small real gain from noise. Layout changes between releases would need the same care as in Step 4.
# - **Add more informative features.** Insurer-level details (size, number of plans, market share) are the most promising, because the insurer and year explain most of the variation. Other public CMS files describe the same plans, such as plan attributes and rates, and might be joined by plan ID (whether the IDs match was not checked).
# - **Use claim-level data** (procedure, diagnosis, payer rules, documentation) where it can be accessed lawfully. This is where denial prediction is done in practice, and it is not available in public data.
#
# ### Limitations
# - **Totals only.** No procedure, diagnosis or patient details, so this cannot say which kinds of claims are denied.
# - **Self-reported and unaudited.** Exchange plans in 33 states only; not employer plans, Medicare or Medicaid. CMS says these counts are not a measure of plan or insurer quality.
# - **Size.** There are over ten thousand usable plan rows, but not tens of thousands.
# - **Data year** is the release year minus 2, from the CMS description; it was not confirmed inside the files.
# - **The counting method changed in 2024** (in-network and out-of-network added up here), so small year-to-year changes may be artefacts.
# - **Denial reasons are partial and dominated by a few insurers** (see Step 5b).
# - **Model results:** the 95 percent ranges overlap heavily, so small differences between models cannot be told apart from noise (the paired comparison in Step 8e is the sharper test). Hyperparameters were fixed in advance, not tuned, so a tuned model might do better. The calibration check in Step 8 shows the models predict wider differences than actually occur, which is the pattern that regularisation can help, but it also suggests the plan details carry little information, so tuning alone may not be enough. Tuning would have to use nested, insurer-grouped cross-validation to be trusted.
# - **Appeals** are a self-selected sample of denials, and one insurer filed most of the 2023 appeals (Step 5e).
# - **Insurer grouping is imperfect.** Test A holds out issuer IDs, and one company can have several. Step 8f repeats the test by company and brand name, which is crude name matching, so some overlap between related companies can remain.
# - **Plan-level results cover only plans with usable counts** (Step 4), and a few plans have extreme rates that may be reporting quirks (Step 5c).
# - **The source files can change.** CMS can replace a file at its address. The fingerprints in Step 1 identify the exact files used here, and the check in Step 1 shows whether the server still serves the same 2022 file.
#
# ### Verified
# - **Verified by code in this report:** the 2022 release re-downloads byte for byte identical (Step 1); no issuer ID is in both train and test in Test A (and Step 8f holds out whole companies and brands); Test B trains only on earlier years; the cleaned counts add up as shown in Step 4; the Test A numbers were re-created independently in Step 8 and match; the report numbers match `reports/real_metrics.json` (next cell); regression tests cover the column-name trap.

# %% code
import json
saved = json.loads((T.ROOT / "reports" / "real_metrics.json").read_text())
checks = {
    "trend rates": np.allclose([r["rate"] for r in saved["trend"]], trend.rate),
    "reason shares": np.allclose([r["share"] for r in saved["reasons"]], rs.share),
    "spread percentiles": np.allclose([saved["spread"][k] for k in ("p10", "median", "p90")], [sp["p10"], sp["median"], sp["p90"]]),
    "Test A numbers": np.allclose([r["mae"] for r in saved["unseen"]["rows"]], [r["mae"] for r in ua["rows"]]),
    "Test B numbers": np.allclose([r["mae"] for r in saved["forecast"]["rows"]], [r["mae"] for r in uf["rows"]]),
    "plan rows": saved["counts"]["plan_rows"] == len(plans),
    "insurer rows": saved["counts"]["issuer_rows"] == len(issuers),
}
for k, v in checks.items():
    print(f"{'match' if v else 'DIFFERENT'}: {k}")
assert all(checks.values()), "this report and reports/real_metrics.json disagree"
print("\nLibrary versions:", saved["versions"])

# %% code
## Key results for the summary at the top of the report, written from the values computed above so they cannot go stale.
row_a = pd_tbl[pd_tbl.test.str.startswith("A")].iloc[0]
verdicts = pd_tbl[pd_tbl.test.str.startswith("B")].set_index("model").verdict
verdicts_b = f"{verdicts.iloc[0]} for all {len(verdicts)} models" if verdicts.nunique() == 1 else ", ".join(f"{m} {v}" for m, v in verdicts.items())
kind_a = "a no-learning baseline" if best_a["kind"] == "Baseline" else "a machine learning model"
any_better = bool((pd_tbl.verdict == "reliably better").any())
robust_txt = " The same holds when whole companies or brands are held out together (Step 8f)." if robust_ok else " Under company or brand grouping the picture changes (see Step 8f)."
key_results_md = "\n".join([
    f"- **Denials:** across {len(plans):,} usable plan-years from {issuers.issuer_id.nunique()} insurers in {plans.state.nunique()} states (data years {int(trend.data_year.min())} to {int(trend.data_year.max())}), about 1 in 5 claims is denied ({trend.rate.min():.1%} to {trend.rate.max():.1%} by year). The middle 80 percent of plans deny between {sp['p10']:.1%} and {sp['p90']:.1%}, and the insurer and year alone explain {share:.0%} of that variation.",
    f"- **Appeals:** {ap.overturned_share.min():.0%} to {ap.overturned_share.max():.0%} of internal appeals reversed the denial, but only about {ap.appeals_per_100_denials.min():.1f} to {ap.appeals_per_100_denials.max():.1f} appeals are filed per 100 denials.{appeal_flag}",
    f"- **Predicting for insurers the models had never seen** (from state, metal level, plan type, market and year): best was \"{best_a['model']}\" ({kind_a}) at a typical miss of {best_a['mae']:.2f} percentage points against {avg_a['mae']:.2f} for guessing the overall average; LightGBM was reliably worse than the average ({row_a.difference:+.2f} points, 95% range {row_a.low:+.2f} to {row_a.high:+.2f}).{robust_txt}",
    f"- **Forecasting 2023 and 2024** with the insurer's previous-year rate added: best \"{best_b['model']}\" at {best_b['mae']:.2f} points against {avg_b['mae']:.2f} for the average; paired comparison with the average: {verdicts_b}.",
    "- **Bottom line:** " + ("at least one model was reliably better than guessing the average (see Step 8e). " if any_better else "no learning model was reliably better than guessing the average on these plan details. That does not prove prediction is impossible. ")
    + "Tuned or better-chosen models, more years of data and more informative features may do better, but none of that was tested here (see Step 9). A practical predictor would most likely need claim-level detail, which is private.",
])
print(key_results_md)
