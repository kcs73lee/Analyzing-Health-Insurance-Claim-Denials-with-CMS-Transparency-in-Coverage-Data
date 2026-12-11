# Report: Health Insurance Claim Denials in Public Data

## Project Overview

This project analyses how often health insurers deny claims, how much plans differ, and whether machine learning can predict a plan's denial rate. A denied claim can leave a patient with an unexpected bill or a delay in care, and leaves providers and payers with rework and appeals. The practical aim is to give them an evidence-based picture: how common denials are, whether a given denial rate is typical or unusual compared with other plans, and how often a denial is reversed on appeal, since a denial is often not the final word. It uses real public data: insurer-reported claim and denial totals for ACA Marketplace health plans from the CMS "Transparency in Coverage" files (2022 to 2026 releases). Claim-level denial data is private, so these plan-level and insurer-level counts are the closest real public source. They are aggregated, self-reported and unaudited, not individual claims. The report follows the full workflow in Python, from retrieving and cleaning the data to modelling, validation and results, with the code and its output shown at every step.

**Key results**

- **Denials:** across 11,153 usable plan-years from 226 insurers in 33 states (data years 2020 to 2024), about 1 in 5 claims is denied (16.6% to 21.3% by year). The middle 80 percent of plans deny between 8.5% and 29.1%, and the insurer and year alone explain 81% of that variation.
- **Appeals:** 33% to 44% of internal appeals reversed the denial, but only about 0.1 to 0.4 appeals are filed per 100 denials. The 2023 figure is inflated by a single insurer that filed 58% of that year's appeals.
- **Predicting for insurers the models had never seen** (from state, metal level, plan type, market and year): best was "State average" (a no-learning baseline) at a typical miss of 5.50 percentage points against 5.51 for guessing the overall average; LightGBM was reliably worse than the average (+0.74 points, 95% range +0.20 to +1.30). The same holds when whole companies or brands are held out together (Step 8f).
- **Forecasting 2023 and 2024** with the insurer's previous-year rate added: best "LightGBM" at 4.73 points against 5.06 for the average; paired comparison with the average: no clear difference for all 3 models.
- **Bottom line:** no learning model was reliably better than guessing the average on these plan details. That does not prove prediction is impossible. Tuned or better-chosen models, more years of data and more informative features may do better, but none of that was tested here (see Step 9). A practical predictor would most likely need claim-level detail, which is private.

**Disclaimer: Research and learning use only. This is not a billing, coding, compliance or clinical tool, and nothing here says anything about a particular insurer, plan or claim.**

| Step | Description |
|---|---|
| 1 | Retrieve the data programmatically and record where it came from |
| 2 | Load the raw CMS files |
| 3 | Explore the raw data and find the traps in it |
| 4 | Clean it into one row per plan and per insurer |
| 5 | Explore the clean data: trend, reasons, spread, appeals |
| 6 | Set up the machine learning task and guard against leakage |
| 7 | Train and validate LightGBM, XGBoost and ridge regression against simple baselines |
| 8 | Extra validation: where the model is wrong, what a leaky test would have claimed, and a company-level robustness check |
| 9 | Results, limits and what was verified |

**How to rebuild this report:** `PYTHONPATH=src python -m health_claim_denials.build_report` (Step 1 downloads the raw files itself the first time, so no manual download is needed; the first run on a fresh clone needs internet and takes a little longer).

## Step 1. Find the Data Source and Retrieve the Data

Data can be pulled from a source system (a database query, an internal service, a public endpoint), but it can also be downloaded and then read locally. Either way, doing it in a script makes the pull **repeatable**, records **where every file came from**, and lets a collaborator rebuild the whole dataset themselves.

**The data source.** CMS publishes each yearly release at a stable HTTPS address: `https://download.cms.gov/marketplace-puf/<year>/transparency-in-coverage-puf.zip`.

**Data retrieval steps:**
- asks the server first (an HTTP `HEAD` request: size and last-modified date) without downloading anything;
- downloads to a temporary `.part` file and renames it only when the size matches, with retries and a growing wait, so a dropped connection never leaves a half file that looks complete;
- checks the zip is intact and holds exactly one Excel workbook, and unpacks only that file by bare name (a hostile path inside a zip cannot write elsewhere);
- keeps a copy already on disk (and says so if the server's size has changed) unless forced to refresh;
- writes `manifest.json` with the URL, size, last-modified date and SHA-256 fingerprint of every file, so the raw inputs of any result can be identified later.

The imports and plotting style used by the whole report come first.

```python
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
```

```python
source(F.url_for, F.remote_info, F.download, F.extract_workbook, F.fetch_release, F.fetch_all)
```

Source, `src/health_claim_denials/fetch_data.py`:

```python
def url_for(year: int, base: str = BASE) -> str:
    return f"{base}/{year}/transparency-in-coverage-puf.zip"
```

Source, `src/health_claim_denials/fetch_data.py`:

```python
def remote_info(url: str, timeout: int = 30):
    try:
        with urlopen(Request(url, headers=HEADERS, method="HEAD"), timeout=timeout) as r:
            return {"bytes": int(r.headers.get("Content-Length", -1)), "last_modified": r.headers.get("Last-Modified", "")}
    except (URLError, TimeoutError, OSError):
        return None
```

Source, `src/health_claim_denials/fetch_data.py`:

```python
def download(url: str, dest: Path, tries: int = 3, timeout: int = 60) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=timeout) as r, open(part, "wb") as f:
                expected = int(r.headers.get("Content-Length", -1))
                shutil.copyfileobj(r, f)
            got = part.stat().st_size
            if got == 0 or (expected >= 0 and got != expected):
                raise OSError(f"incomplete download: got {got} bytes, expected {expected}")
            os.replace(part, dest)
            return got
        except (URLError, TimeoutError, OSError):
            part.unlink(missing_ok=True)
            if attempt == tries:
                raise
            time.sleep(2 ** attempt)
```

Source, `src/health_claim_denials/fetch_data.py`:

```python
def extract_workbook(zip_path: Path, out_dir: Path) -> str:
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"corrupt member in {zip_path.name}: {bad}")
        books = [n for n in z.namelist() if n.lower().endswith(".xlsx") and not n.endswith("/")]
        if len(books) != 1:
            raise ValueError(f"expected one .xlsx in {zip_path.name}, found {books}")
        name = Path(books[0]).name
        with z.open(books[0]) as src, open(out_dir / name, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return name
```

Source, `src/health_claim_denials/fetch_data.py`:

```python
def fetch_release(year: int, raw: Path = RAW, base: str = BASE, force: bool = False) -> dict:
    url, folder = url_for(year, base), raw / str(year)
    zip_path, info = folder / "puf.zip", remote_info(url_for(year, base))
    if zip_path.exists() and not force:
        status = "cached" if info is None or info["bytes"] in (-1, zip_path.stat().st_size) else "cached, remote changed"
    else:
        download(url, zip_path)
        status = "downloaded"
    workbook = extract_workbook(zip_path, folder)
    return {"year": year, "url": url, "status": status, "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path),
            "last_modified": (info or {}).get("last_modified", ""), "workbook": workbook}
```

Source, `src/health_claim_denials/fetch_data.py`:

```python
def fetch_all(years=YEARS, raw: Path = RAW, base: str = BASE, force: bool = False) -> list:
    rows = [fetch_release(y, raw, base, force) for y in years]
    raw.mkdir(parents=True, exist_ok=True)
    manifest = {"source": base, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "releases": rows}
    (raw / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rows
```

```python
releases = F.fetch_all()   # downloads what is missing; keeps what is already there
manifest = pd.DataFrame(releases)
manifest["sha256"] = manifest["sha256"].str[:16] + "..."
show(manifest[["year", "status", "bytes", "last_modified", "sha256", "workbook"]], fmt={"bytes": "{:,}"})
print("source pattern:", F.url_for(0).replace("/0/", "/<year>/"))
print(f"{len(releases)} releases, {sum(r['bytes'] for r in releases) / 1e6:.1f} MB of zip files in data/real_tic/")
```

| year | status | bytes | last_modified | sha256 | workbook |
|---|---|---|---|---|---|
| 2022 | cached | 705,983 | Wed, 30 Mar 2022 13:10:58 GMT | fe983554bd6b01b5... | Transparency_in_Coverage_PUF.xlsx |
| 2023 | cached | 925,465 | Tue, 25 Oct 2022 21:16:55 GMT | 0a3c167fc484cff3... | Transparency_in_Coverage_PUF.xlsx |
| 2024 | cached | 995,022 | Mon, 27 Oct 2025 15:45:21 GMT | 64adb2cb99150f56... | Transparency_In_Coverage_PUF.xlsx |
| 2025 | cached | 1,050,914 | Mon, 27 Oct 2025 15:45:56 GMT | c69605b318642977... | transparency-in-coverage-puf.xlsx |
| 2026 | cached | 999,595 | Tue, 28 Oct 2025 19:24:13 GMT | bcdc435e97bcd954... | Transparency_in_Coverage_PUF.xlsx |

Output:

```text
source pattern: https://download.cms.gov/marketplace-puf/<year>/transparency-in-coverage-puf.zip
5 releases, 4.7 MB of zip files in data/real_tic/
```

**Reproducibility check.** The strongest test of a retrieval script is that it rebuilds the data from nothing. This cell downloads the 2022 release again into a throwaway folder and compares its SHA-256 fingerprint with the copy used by the rest of the report. (If the machine is offline the check is skipped, and the report says so.)

```python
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
```

Output:

```text
fresh download : fe983554bd6b01b59fb6c62475c9d454487652e5df606585bd242f3e7479dc6a
copy in use    : fe983554bd6b01b59fb6c62475c9d454487652e5df606585bd242f3e7479dc6a
identical: True
```

> **Finding:** The re-downloaded 2022 file is byte for byte identical to the copy this analysis uses, so the dataset can be rebuilt from the source.

## Step 2. Load the Raw Files

Each release is an Excel workbook with one sheet per market (individual plans, small-business "SHOP" plans, and dental). `read_all` stacks every sheet into one long table and keeps the release year and the sheet name.

```python
raw = T.read_all()
print("rows read from every sheet:", len(raw), "| columns across all layouts:", raw.shape[1])

sheets = raw.groupby(["puf_year", "market"]).size().unstack(fill_value=0)
sheets["columns_with_data"] = pd.Series({y: int(g.notna().any().sum()) for y, g in raw.groupby("puf_year")})
show(sheets)
```

Output:

```text
rows read from every sheet: 30241 | columns across all layouts: 57
```

| puf_year | Ind QHP | Ind SADP | SHOP | columns_with_data |
|---|---|---|---|---|
| 2022 | 5,152 | 668 | 259 | 32 |
| 2023 | 6,764 | 698 | 256 | 32 |
| 2024 | 5,050 | 727 | 287 | 45 |
| 2025 | 4,541 | 699 | 184 | 46 |
| 2026 | 4,159 | 652 | 145 | 46 |

The 2022 and 2023 releases fill 32 columns and the 2024 and later releases fill 45 or 46. **CMS changed the layout between releases**, so the files cannot simply be stacked and used as they are.

## Step 3. Explore the Raw Data and Find the Traps

Before cleaning, look for anything that could silently give wrong numbers. Three things matter here: the layout change, suppressed values, and one confusing column name.

### 3a. What changed in the layout

```python
filled = {y: set(g.columns[g.notna().any()]) for y, g in raw.groupby("puf_year")}
only_new = sorted(filled[2024] - filled[2023])
only_old = sorted(filled[2023] - filled[2024])
print("columns filled in 2024 but not 2023:", len(only_new))
print("columns filled in 2023 but not 2024:", len(only_old))
print()
print("A few of the 2024+ columns that split claims by network:")
for c in [c for c in only_new if "Network" in c][:6]:
    print("  ", c)
```

Output:

```text
columns filled in 2024 but not 2023: 23
columns filled in 2023 but not 2024: 10

A few of the 2024+ columns that split claims by network:
   Issuer_Claims_Denied_In_Network
   Issuer_Claims_Denied_Out_of_Network
   Issuer_Claims_Received_In_Network
   Issuer_Claims_Received_Out_of_Network
   Issuer_Claims_Resubmitted_In_Network
   Issuer_Claims_Resubmitted_Out_of_Network
```

From 2024 the claim counts are split into **in-network** and **out-of-network**; earlier releases give one total. The cleaning step has to add the two parts for 2024 and later.

### 3b. Suppressed and missing values

CMS replaces small or unavailable counts with markers such as `*`, `**`, `***` and `N/A`. Those are text, not numbers, so they must become "missing" (never zero).

```python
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
```

| puf_year | plan_rows | marker_text | blank | usable_number |
|---|---|---|---|---|
| 2022 | 5,411 | 0.4% | 60.4% | 39.1% |
| 2023 | 7,020 | 0.2% | 66.7% | 33.2% |
| 2024 | 5,337 | 4.0% | 60.6% | 35.4% |
| 2025 | 4,725 | 0.3% | 44.4% | 55.3% |
| 2026 | 4,304 | 0.1% | 37.4% | 62.5% |

> **Finding:** Between 33% and 62% of medical plan rows have a usable received-claims count in each release. The rest are suppressed or blank (the Excel reader already turns `N/A` into blank), so they cannot be used for rates.

### 3c. The column-name trap

In the 2022 and 2023 files, `Plan_Number_Claims_Denied_Out_of_Network` is a **denial reason** ("denied because the service was out of network"). In the 2024 and later files the same name means **all claims denied that were out of network**. If the name is trusted without checking the year, the 2022 and 2023 denial rates come out far too low. This is how that mistake looks:

```python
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
```

| puf_year | rate_with_right_column | rate_if_name_trusted |
|---|---|---|
| 2022 | 18.2% | 0.8% |
| 2023 | 17.1% | 1.3% |

> **Finding:** Trusting the column name would make denials look 13 to 22 times rarer than they are in those two releases. `real_tic.clean` therefore picks the columns by release year, and `tests/test_real_tic.py` has a regression test for exactly this case.

## Step 4. Clean the Data

The cleaning code does five things: keep medical plans only, turn markers into missing values, add in-network and out-of-network parts for 2024 and later, map reason columns that changed names onto ten common categories, and compute the data year. Here is the real code (it is imported, not copied, so this is exactly what runs):

```python
source(T.to_num, T.pick, T.add_counts, T.clean)
```

Source, `src/health_claim_denials/real_tic.py`:

```python
def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
```

Source, `src/health_claim_denials/real_tic.py`:

```python
def pick(df: pd.DataFrame, names) -> pd.Series:
    for n in names:
        if n in df.columns:
            return to_num(df[n])
    return pd.Series(np.nan, index=df.index)
```

Source, `src/health_claim_denials/real_tic.py`:

```python
def add_counts(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.add(b, fill_value=0).where(a.notna() | b.notna())
```

Source, `src/health_claim_denials/real_tic.py`:

```python
def clean(raw: pd.DataFrame):
    kind = raw["QHP or SADP?"].combine_first(raw["QHP/SADP"]) if "QHP or SADP?" in raw else raw["QHP/SADP"]
    d = raw[kind.astype(str).str.upper().str.contains("QHP") & (raw["market"] != "Ind SADP")].copy()
    d["data_year"] = d["puf_year"] - LAG
    d["state"], d["issuer_id"], d["plan_id"] = d["State"], d["Issuer_ID"].astype(str), d["Plan_ID"].astype(str)
    d["issuer_name"], d["plan_type"], d["metal"] = d["Issuer_Name"], d["Plan_Type"], d["Metal_Level"]
    d["market"] = d["market"].map({"Ind QHP": "Individual", "SHOP": "Small business (SHOP)"})
    new = d.get("Is_Issuer_New_to_Exchange?(Yes_or_No)", pd.Series(index=d.index, dtype=object)).combine_first(
        d.get("Is_Issuer_New_to_Exchange? (Yes_or_No)", pd.Series(index=d.index, dtype=object)))
    d["issuer_new"] = (new.astype(str).str.lower() == "yes").astype("int8")

    ## Plan level: 2024+ releases split claims by network (add them up); 2022-23 releases give one total.
    ## Careful: "Plan_Number_Claims_Denied_Out_of_Network" is a denial REASON in 2022-23 but a network total in 2024+.
    split = d["puf_year"] >= 2024
    d["plan_received"] = np.where(split, add_counts(pick(d, ["Plan_Number_Claims_Received_In_Network"]), pick(d, ["Plan_Number_Claims_Received_Out_of_Network"])),
                                  pick(d, ["Plan_Number_Claims_Received"]))
    d["plan_denied"] = np.where(split, add_counts(pick(d, ["Plan_Number_Claims_Denied_In_Network"]), pick(d, ["Plan_Number_Claims_Denied_Out_of_Network"])),
                                pick(d, ["Plan_Number_Claims_Denied"]))
    for k, names in REASONS.items():
        d[k] = pick(d, names)

    ## Issuer level (repeated on every plan row of the issuer, so it is de-duplicated later).
    d["issuer_received"] = np.where(split, add_counts(pick(d, ["Issuer_Claims_Received_In_Network"]), pick(d, ["Issuer_Claims_Received_Out_of_Network"])),
                                    pick(d, ["Issuer_Claims_Received"]))
    d["issuer_denied"] = np.where(split, add_counts(pick(d, ["Issuer_Claims_Denied_In_Network"]), pick(d, ["Issuer_Claims_Denied_Out_of_Network"])),
                                  pick(d, ["Issuer_Claims_Denials"]))
    for k, n in {"int_filed": "Issuer_Internal_Appeals_Filed", "int_over": "Issuer_Number_Internal_Appeals_Overturned",
                 "ext_filed": "Issuer_External_Appeals_Filed", "ext_over": "Issuer_Number_External_Appeals_Overturned"}.items():
        d[k] = pick(d, [n])
    keep = ["puf_year", "data_year", "market", "state", "issuer_id", "issuer_name", "plan_id", "plan_type", "metal", "issuer_new",
            "plan_received", "plan_denied", *REASONS, "issuer_received", "issuer_denied", "int_filed", "int_over", "ext_filed", "ext_over"]
    return d[keep].reset_index(drop=True)
```

Next, two tables are built. The **plan table** keeps plan-years with usable counts (claims received above zero, denied not above received). The **insurer table** has one row per insurer, state, market and year, because the insurer numbers repeat on every plan row of that insurer.

```python
source(T.plan_table, T.issuer_table)
```

Source, `src/health_claim_denials/real_tic.py`:

```python
def plan_table(d: pd.DataFrame) -> pd.DataFrame:
    p = d[d["plan_received"].notna() & d["plan_denied"].notna() & (d["plan_received"] > 0) & (d["plan_denied"] <= d["plan_received"])].copy()
    p["denial_rate"] = p["plan_denied"] / p["plan_received"]
    return p.drop(columns=["issuer_received", "issuer_denied", "int_filed", "int_over", "ext_filed", "ext_over"]).reset_index(drop=True)
```

Source, `src/health_claim_denials/real_tic.py`:

```python
def issuer_table(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["data_year", "puf_year", "market", "state", "issuer_id", "issuer_name", "issuer_received", "issuer_denied", "int_filed", "int_over", "ext_filed", "ext_over"]
    i = d[cols].drop_duplicates(subset=["data_year", "market", "state", "issuer_id"])
    i = i[i["issuer_received"].notna() & i["issuer_denied"].notna() & (i["issuer_received"] > 0) & (i["issuer_denied"] <= i["issuer_received"])].copy()
    i["denial_rate"] = i["issuer_denied"] / i["issuer_received"]
    return i.reset_index(drop=True)
```

```python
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
```

| step | plan_rows |
|---|---|
| Medical plan-year records | 26,783 |
| have a received-claims count | 11,648 |
| also have a denied-claims count | 11,466 |
| received is above zero | 11,155 |
| denied is not above received (usable) | 11,153 |

Output:

```text

insurer-year rows: 862 | states: 33 | insurers: 226
```

> **Finding:** Only 42% of plan records have usable counts (the rest are suppressed, blank or inconsistent), so plan-level results (the spread and the models) describe those plans, which may differ from the plans that did not report clearly. The national trend in Step 5 uses the insurer totals (862 insurer-years) instead, and Step 5a cross-checks it against the plan table.

```python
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
```

![Stacked bar chart by data year of medical plan records, with 11,153 of 26,783 usable for denial rates.](reports/figures/step4_cleaning_funnel.png)

### Structure of the prepared tables
The cleaned data is saved as two tidy tables (one row per plan-year, one row per insurer-year) so every later step starts from the same prepared files, not from the raw spreadsheets. This is the column list ("data dictionary") of the plan table, followed by a check that the saved files match what was just built.

```python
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
```

| column | type | non_missing | example |
|---|---|---|---|
| puf_year | int64 | 11,153 | 2022 |
| data_year | int64 | 11,153 | 2020 |
| market | str | 11,153 | Individual |
| state | str | 11,153 | AK |
| issuer_id | str | 11,153 | 77963 |
| issuer_name | str | 11,153 | (insurer name, not shown) |
| plan_id | str | 11,153 | 77963AK0010001 |
| plan_type | str | 11,153 | PPO |
| metal | str | 11,153 | Gold |
| issuer_new | int8 | 11,153 | 0 |
| plan_received | float64 | 11,153 | 2573.0 |
| plan_denied | float64 | 11,153 | 181.0 |
| reason_referral | float64 | 10,111 | 20.0 |
| reason_out_of_network | float64 | 5,857 | 37.0 |
| reason_excluded | float64 | 10,212 | 37.0 |
| reason_not_medically_necessary | float64 | 5,409 | 21.0 |
| reason_behavioral_health_necessity | float64 | 8,411 | 0.0 |
| reason_benefit_limit | float64 | 5,736 | 272.0 |
| reason_not_covered | float64 | 5,927 | 1674.0 |
| reason_experimental | float64 | 4,365 | 140.0 |
| reason_administrative | float64 | 6,513 | 2891.0 |
| reason_other | float64 | 10,787 | 152.0 |
| denial_rate | float64 | 11,153 | 0.07034589972794403 |

Output:

```text
data/tic_plans.parquet: 11,153 rows x 23 columns, identical to the table just built
data/tic_issuers.parquet: 862 rows x 13 columns, identical to the table just built
```

**Data year.** CMS says each release holds claims from two plan years earlier, so data year is the release year minus 2. That comes from the CMS description, not from anything inside the files, so it has not been confirmed independently.

## Step 5. Explore the Clean Data

Four questions: how common are denials and is it changing, why are claims denied, how much do plans differ, and do appeals work?

### 5a. How often are claims denied?
The rate is **claims-weighted**: total denied divided by total received, so a big insurer counts for more than a small one.

```python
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
```

| data_year | issuers | claims | denied | rate |
|---|---|---|---|---|
| 2020 | 156 | 242,593,135 | 44,314,382 | 18.3% |
| 2021 | 175 | 303,479,281 | 50,478,972 | 16.6% |
| 2022 | 183 | 404,421,326 | 72,882,205 | 18.0% |
| 2023 | 184 | 488,985,598 | 104,115,857 | 21.3% |
| 2024 | 164 | 511,128,470 | 103,764,491 | 20.3% |

![Line chart of the share of claims denied by data year: 2020 18.3%, 2021 16.6%, 2022 18.0%, 2023 21.3%, 2024 20.3%.](reports/figures/step5a_trend.png)

> **Finding:** About 1 in 5 claims is denied: from 16.6% (2021) to 21.3% (2023). The counting method changed in the 2024 release, so small year-to-year moves should not be over-read.

```python
by_plan = plans.groupby("data_year").apply(lambda g: g.plan_denied.sum() / g.plan_received.sum(), include_groups=False)
cross = pd.DataFrame({"insurer_totals": trend.set_index("data_year").rate, "plan_table": by_plan})
cross["gap_points"] = (cross.insurer_totals - cross.plan_table) * 100
show(cross.reset_index(), fmt={"insurer_totals": "{:.1%}", "plan_table": "{:.1%}", "gap_points": "{:+.1f}"})
worst_year = cross.gap_points.abs().idxmax()
note(f"The national rate worked out two independent ways (from the insurer totals, and from the usable plan rows) agrees within {cross.gap_points.abs().drop(worst_year).max():.1f} points in every year except {int(worst_year)}, where the two differ by {cross.gap_points[worst_year]:+.1f} points. The plan table covers only plans with usable counts, so some difference is expected.")
```

| data_year | insurer_totals | plan_table | gap_points |
|---|---|---|---|
| 2020 | 18.3% | 17.9% | +0.4 |
| 2021 | 16.6% | 16.9% | -0.3 |
| 2022 | 18.0% | 17.7% | +0.4 |
| 2023 | 21.3% | 19.9% | +1.3 |
| 2024 | 20.3% | 20.3% | +0.1 |

> **Finding:** The national rate worked out two independent ways (from the insurer totals, and from the usable plan rows) agrees within 0.4 points in every year except 2023, where the two differ by +1.3 points. The plan table covers only plans with usable counts, so some difference is expected.

### 5b. Why are claims denied?
Only the 2024 and later releases use ten reason categories, and only rows whose reasons add up to the denied total (within 10 percent) are used.

```python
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
```

| reason | share | claims |
|---|---|---|
| Other reason | 47.4% | 46,416,958 |
| Administrative reason | 21.4% | 20,960,942 |
| Service not covered (excluded) | 11.6% | 11,355,842 |
| Referral required | 4.9% | 4,753,705 |
| Out of network | 4.7% | 4,577,117 |
| Member not covered | 4.1% | 4,042,078 |
| Benefit limit reached | 3.3% | 3,270,145 |
| Not medically necessary | 1.9% | 1,871,474 |
| Not medically necessary (mental health) | 0.6% | 550,164 |
| Experimental or cosmetic | 0.1% | 116,116 |

![Horizontal bar chart of denial reasons; largest is Other reason at 47.4%, then Administrative reason at 21.4%.](reports/figures/step5b_reasons.png)

> **Finding:** Only 3,589 of 6,954 plan rows in these releases have reason counts that add up, and the largest group is "Other reason" (47%), which says little. Treat the split as a rough guide.

```python
pr = plans[plans.puf_year >= 2024].copy()
rcols = list(A.REASON_LABELS)
pr["rsum"] = pr[rcols].sum(axis=1, min_count=1)
used = pr[(pr.rsum / pr.plan_denied).between(0.9, 1.1)]
other = used.groupby("issuer_id").reason_other.sum().sort_values(ascending=False)
by_insurer = used.groupby("issuer_id")[rcols].sum()
by_insurer = by_insurer.div(by_insurer.sum(axis=1), axis=0)
overall_other = rs.loc[rs.reason == "Other reason", "share"].iloc[0]
note(f"These reason counts come from {used.issuer_id.nunique()} insurers and are very uneven. The five insurers with the most \"Other reason\" denials account for {other.iloc[:5].sum() / other.sum():.0%} of all of them, {int((by_insurer.reason_other >= 0.5).sum())} insurers give \"Other reason\" for half or more of their denials, and the typical (median) insurer's \"Other\" share is {by_insurer.reason_other.median():.0%}. The pooled {overall_other:.0%} therefore reflects the largest insurers more than a typical one.")
```

> **Finding:** These reason counts come from 125 insurers and are very uneven. The five insurers with the most "Other reason" denials account for 66% of all of them, 33 insurers give "Other reason" for half or more of their denials, and the typical (median) insurer's "Other" share is 32%. The pooled 47% therefore reflects the largest insurers more than a typical one.

### 5c. How much do plans differ?
Plans with at least 1,000 claims (so one or two claims cannot swing the rate).

```python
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
```

Output:

```text
plans with 1,000+ claims: 10,138
10th percentile 8.5% | median 17.6% | 90th percentile 29.1%
```

![Histogram of denial rates across 10,138 plans; the middle 80 percent lie between 8.5% and 29.1%, median 17.6%.](reports/figures/step5c_spread.png)

> **Finding:** 23 of the 10,138 plans (0.23%) deny 60% or more of their claims, and 7 plans from 3 insurers deny 80% or more. Such extremes may be real or reporting quirks. They are kept in the analysis, and they are the worst misses of the model in Step 8c.

Is that spread explained by what kind of plan it is? Two views, with all data years pooled.

**First view: the denial rate for each type of plan.** Each row is one value of one plan attribute, and the claims-weighted denial rate of the plans that have it. The attributes are **metal level** (the plan tier: Bronze, Silver, Gold, Platinum, Catastrophic, and "Bronze Expanded", a variant of the bronze tier), **plan type** (how the plan's provider network and referrals work: HMO, PPO, EPO, POS) and **market** (Individual, or small-business SHOP). The three blocks each cover the same 10,138 plans, so the `plans` column adds up to the same total in each block.

**Second view: how much of the plan-to-plan spread each attribute explains.** If knowing a plan's attribute told you its denial rate, its group would explain most of the spread. This is the claims-weighted R squared: the share of the variation between plans that disappears when each plan is replaced by its group's average. It describes the data we have; it is not a forecast.

```python
## Claims-weighted denial rate for each value of one plan attribute (plans with 1,000+ claims).
def group_rates(col):
    g = big.groupby(col).agg(plans=("plan_id", "size"), claims=("plan_received", "sum"), denied=("plan_denied", "sum"))
    g["rate"] = g["denied"] / g["claims"]
    return g.reset_index().rename(columns={col: "group"}).assign(label=col)

labels = pd.concat([group_rates(c) for c in ["metal", "plan_type", "market"]])
show(labels[["label", "group", "plans", "rate"]].rename(columns={"label": "plan_attribute", "group": "value", "rate": "denial_rate"}).reset_index(drop=True),
     fmt={"denial_rate": "{:.1%}"})
states = group_rates("state").sort_values("rate")
```

| plan_attribute | value | plans | denial_rate |
|---|---|---|---|
| metal | Bronze | 1,914 | 20.7% |
| metal | Bronze Expanded | 1,772 | 16.5% |
| metal | Catastrophic | 266 | 22.1% |
| metal | Gold | 2,462 | 17.9% |
| metal | Platinum | 109 | 15.3% |
| metal | Silver | 3,615 | 19.0% |
| plan_type | EPO | 2,703 | 17.7% |
| plan_type | HMO | 5,194 | 20.2% |
| plan_type | POS | 622 | 15.4% |
| plan_type | PPO | 1,619 | 18.2% |
| market | Individual | 9,949 | 18.8% |
| market | Small business (SHOP) | 189 | 15.7% |

```python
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
```

| what_is_known_about_the_plan | share_of_variation_explained |
|---|---|
| Market | 0.0% |
| Metal level | 2.3% |
| Plan type | 3.5% |
| State | 15.0% |
| Insurer | 36.8% |
| Insurer and year | 80.9% |

> **Finding:** Plan type, metal level and market each explain little (3.5%, 2.3% and 0.0%). State explains 15%, which probably reflects which insurers operate there: the insurer alone explains 37%, and the insurer together with the year 81%. Step 7 tests whether such labels can predict denial rates for insurers not yet seen.

```python
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.scatter(range(len(states)), states.rate * 100, s=np.clip(states.claims / states.claims.max() * 160, 12, 160), color=TEAL)
ax.axhline(sp["median"] * 100, color=ORANGE, ls="-", lw=1.5)
ax.text(len(states) - 1, sp["median"] * 100 + 0.6, "median plan", ha="right", color=INK)
ax.set(xlabel=f"{len(states)} states, lowest to highest (dot size = claims)", ylabel="Claims denied (%)", title="Denial rate by state (plans with 1,000+ claims)", ylim=(0, 40))
ax.set_xticks([])
fig_alt(f"Dot chart of the claims-weighted denial rate in {len(states)} states, from {states.rate.min():.1%} to {states.rate.max():.1%}.", "step5c_states")
```

![Dot chart of the claims-weighted denial rate in 33 states, from 6.7% to 25.9%.](reports/figures/step5c_states.png)

### 5d. Which insurers are behind the spread?
Plans of the same insurer tend to look alike. This chart shows each plan (one dot) for the 12 insurers with the most claims in the latest data year. Insurers are labelled A to L instead of by name, because CMS says these numbers are not a measure of quality.

```python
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
```

![Dot plot of plan denial rates for the 12 largest insurers; insurers differ clearly and plans inside an insurer are often close together.](reports/figures/step5d_insurers.png)

> **Finding:** Knowing only the insurer and the year explains 81% of the plan-to-plan variation (weighted R squared). That describes the past; it is not a forecast. It also hints at the modelling problem in Step 6: labels such as state or metal level do not identify the insurer.

### 5e. Do appeals work?
Share of **internal appeals** (asking the insurer to look again) that ended with the denial overturned.

```python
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
```

| data_year | denied | filed | overturned | overturned_share | appeals_per_100_denials |
|---|---|---|---|---|---|
| 2020 | 44,314,382 | 64,003 | 23,509 | 36.7% | 0.14 |
| 2021 | 50,478,972 | 94,674 | 38,570 | 40.7% | 0.19 |
| 2022 | 72,882,205 | 112,979 | 48,414 | 42.9% | 0.16 |
| 2023 | 104,115,857 | 381,406 | 166,643 | 43.7% | 0.37 |
| 2024 | 103,764,491 | 270,198 | 89,099 | 33.0% | 0.26 |

![Bar chart of the share of internal appeals overturned by data year, between 33% and 44%.](reports/figures/step5e_appeals.png)

> **Finding:** 33% to 44% of internal appeals reversed the denial, but only about 0.1 to 0.4 appeals are filed per 100 denials, so most denials are never appealed. Appeals that get filed are probably not a random sample of denials.

```python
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
```

| data_year | appeals_filed | largest_filer_share | overturned_all | overturned_without_largest_filer |
|---|---|---|---|---|
| 2020 | 64,003 | 7% | 36.7% | 38.3% |
| 2021 | 94,674 | 7% | 40.7% | 41.6% |
| 2022 | 112,979 | 8% | 42.9% | 42.9% |
| 2023 | 381,406 | 58% | 43.7% | 41.9% |
| 2024 | 270,198 | 14% | 33.0% | 34.5% |

> **Finding:** In 2023 one insurer filed 58% of all internal appeals, so that year's appeals per 100 denials mostly reflects that one insurer. Leaving the largest filer out of every year, the overturned share ranges from 35% to 43% (all insurers: 33% to 44%), so the overturn result is not driven by one insurer.

## Step 6. Set Up the Machine Learning Task

**Question.** Can plan details alone predict a plan's denial rate? The details are state, metal level (bronze, silver and so on), plan type (HMO, PPO and so on), market, whether the insurer is new to the exchange, and year. The target is the plan's denial rate, with each plan **weighted by its number of claims**.

**Models.** Ridge regression (a straight-line model with a penalty), LightGBM and XGBoost (both gradient-boosted decision trees). Their settings are fixed in advance, not tuned on the test data.

**Baselines (no learning).** Always guess the overall average; guess the plan's state average; guess the plan repeats its insurer's rate from the previous year. A model is only useful if it beats these.

**Two tests, because one would mislead:**
- **Test A, a brand-new insurer.** Five-fold cross-validation **grouped by issuer ID** (the insurer's registered ID): every plan with the same issuer ID is in the same fold, so the model is always scored on issuer IDs it never saw. One company can have several issuer IDs, so Step 8f repeats the test holding out whole companies. Without grouping, the model could memorise insurers (see Step 8).
- **Test B, the future.** Train on data years 2021 and 2022, test on 2023 and 2024, with the insurer's own previous-year rate as an extra feature.

**Metric.** Weighted mean absolute error in **percentage points** (typical size of the miss), with a 95 percent range from resampling whole insurers 400 times (so insurers with many plans do not make the range look tighter than it is). R squared is measured against guessing the overall average (above 0 is better than the average).

The real code for the models and the metric:

```python
source(A.make_models, A.mae_ci, A.score_row)
```

Source, `src/health_claim_denials/real_analysis.py`:

```python
def make_models():
    return {"Ridge regression": Ridge(alpha=10.0),
            "LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, random_state=0, verbose=-1),
            "XGBoost": xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=5, tree_method="hist", enable_categorical=True, random_state=0)}
```

Source, `src/health_claim_denials/real_analysis.py`:

```python
def mae_ci(y, pred, w, groups, n=400, seed=0):
    g = pd.factorize(groups)[0]
    num, den = np.bincount(g, w * abs(y - pred)), np.bincount(g, w)
    idx = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    vals = num[idx].sum(axis=1) / den[idx].sum(axis=1) * 100
    return float(num.sum() / den.sum() * 100), [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
```

Source, `src/health_claim_denials/real_analysis.py`:

```python
def score_row(name, kind, desc, y, pred, w, groups, ref):
    mae, ci = mae_ci(y, pred, w, groups)
    ss = lambda a: float(np.sum(w * (y - a) ** 2))
    return {"model": name, "kind": kind, "what": desc, "mae": mae, "mae_ci": ci, "r2": 1 - ss(pred) / ss(ref)}
```

**Leakage check.** Before trusting any score, prove the splits are clean: no issuer ID on both sides in Test A (Step 8f also holds out whole companies), and no row in both training and test years in Test B.

```python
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
```

| fold | train_plans | test_plans | test_insurers | insurers_in_both |
|---|---|---|---|---|
| 1 | 8,110 | 2,028 | 38 | 0 |
| 2 | 8,110 | 2,028 | 46 | 0 |
| 3 | 8,111 | 2,027 | 45 | 0 |
| 4 | 8,111 | 2,027 | 46 | 0 |
| 5 | 8,110 | 2,028 | 47 | 0 |

Output:

```text

Test B: train years [2021, 2022] (3,437 plans), test years [2023, 2024] (4,524 plans)
Test B plans need the insurer's previous-year rate, so fewer plans qualify than in Test A.
```

## Step 7. Train and Validate

### 7a. Test A: a brand-new insurer
This is the code that runs the test (it is the real function):

```python
source(A.model_unseen)
```

Source, `src/health_claim_denials/real_analysis.py`:

```python
def model_unseen(plans: pd.DataFrame):
    p = plans[plans["plan_received"] >= 1000].reset_index(drop=True)
    cat = ["state", "metal", "plan_type", "market"]
    Xt = p[cat + ["issuer_new", "data_year"]].copy()
    for c in cat: Xt[c] = Xt[c].astype("category")
    Xd = pd.get_dummies(p[cat + ["issuer_new", "data_year"]].astype({"data_year": "float"}), columns=cat, dtype=float)
    y, w, g = p["denial_rate"].to_numpy(), p["plan_received"].to_numpy(), p["issuer_id"]
    preds = {k: np.zeros(len(p)) for k in ["Overall average", "State average", *make_models()]}
    for tr, te in GroupKFold(5).split(Xt, y, g):
        preds["Overall average"][te] = np.average(y[tr], weights=w[tr])
        st = pd.Series(y[tr] * w[tr]).groupby(p["state"].to_numpy()[tr]).sum() / pd.Series(w[tr]).groupby(p["state"].to_numpy()[tr]).sum()
        preds["State average"][te] = p["state"].iloc[te].map(st).fillna(np.average(y[tr], weights=w[tr])).to_numpy()
        for k, v in fit_predict(make_models(), Xt, Xd, y, w, tr, te).items(): preds[k][te] = v
    ref = preds["Overall average"]
    rows = [score_row(k, "Baseline" if "average" in k else "Machine learning", WHAT[k], y, v, w, g, ref) for k, v in preds.items()]
    return {"n_plans": int(len(p)), "n_insurers": int(g.nunique()), "rows": rows}
```

```python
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
```

Output:

```text
Test A: 10,138 plans from 222 insurers
```

| model | type | typical_miss_pts | r2_vs_average |
|---|---|---|---|
| Overall average | Baseline | 5.51 (4.95 to 6.08) | +0.000 |
| State average | Baseline | 5.50 (4.89 to 6.11) | -0.002 |
| Ridge regression | Machine learning | 5.56 (4.90 to 6.22) | -0.022 |
| LightGBM | Machine learning | 6.26 (5.57 to 6.96) | -0.281 |
| XGBoost | Machine learning | 6.22 (5.62 to 6.85) | -0.315 |

![Test A: plans of insurers the model has never seen: State average 5.50; Overall average 5.51; Ridge regression 5.56; XGBoost 6.22; LightGBM 6.26 percentage points.](reports/figures/step7a_test_a.png)

> **Finding:** Best on Test A is "State average" at 5.50 points; guessing the overall average gives 5.51. No learning model beat the simple average.

### 7b. Test B: forecast the next years

```python
source(A.model_forecast)
```

Source, `src/health_claim_denials/real_analysis.py`:

```python
def model_forecast(plans: pd.DataFrame, issuers: pd.DataFrame):
    prev = issuers[["data_year", "market", "state", "issuer_id", "denial_rate"]].copy()
    prev["data_year"] += 1
    p = plans[plans["plan_received"] >= 1000].merge(prev.rename(columns={"denial_rate": "prev_rate"}), on=["data_year", "market", "state", "issuer_id"], how="inner").reset_index(drop=True)
    cat = ["state", "metal", "plan_type", "market"]
    Xt = p[cat + ["issuer_new", "prev_rate"]].copy()
    for c in cat: Xt[c] = Xt[c].astype("category")
    Xd = pd.get_dummies(p[cat + ["issuer_new", "prev_rate"]], columns=cat, dtype=float)
    y, w, g = p["denial_rate"].to_numpy(), p["plan_received"].to_numpy(), p["issuer_id"]
    tr, te = np.where(p["data_year"] <= 2022)[0], np.where(p["data_year"] >= 2023)[0]
    preds = {"Overall average": np.full(len(te), np.average(y[tr], weights=w[tr])), "Insurer's rate last year": p["prev_rate"].to_numpy()[te]}
    preds.update(fit_predict(make_models(), Xt, Xd, y, w, tr, te))
    ref = preds["Overall average"]
    rows = [score_row(k, "Baseline" if k in ("Overall average", "Insurer's rate last year") else "Machine learning", WHAT[k], y[te], v, w[te], g.iloc[te], ref) for k, v in preds.items()]
    return {"n_train": int(len(tr)), "n_test": int(len(te)), "rows": rows}
```

```python
uf = A.model_forecast(plans, issuers)
print(f"Test B: trained on {uf['n_train']:,} plans (data years 2021 and 2022), tested on {uf['n_test']:,} plans (2023 and 2024)")
result_table(uf["rows"])
plot_models(uf["rows"], "Test B: forecasting 2023 and 2024", "step7b_test_b")
best_b = min(uf["rows"], key=lambda r: r["mae"])
avg_b = next(r for r in uf["rows"] if r["model"] == "Overall average")
last = next(r for r in uf["rows"] if r["model"] == "Insurer's rate last year")
note(f"Best on Test B is \"{best_b['model']}\" at {best_b['mae']:.2f} points versus {avg_b['mae']:.2f} for the overall average (range {best_b['mae_ci'][0]:.2f} to {best_b['mae_ci'][1]:.2f}). "
     f"Repeating the insurer's last-year rate misses by {last['mae']:.2f}, worse than the average. The ranges overlap, so a gap of a few tenths of a point is within noise.")
```

Output:

```text
Test B: trained on 3,437 plans (data years 2021 and 2022), tested on 4,524 plans (2023 and 2024)
```

| model | type | typical_miss_pts | r2_vs_average |
|---|---|---|---|
| Overall average | Baseline | 5.06 (4.30 to 5.93) | +0.000 |
| Insurer's rate last year | Baseline | 5.51 (4.55 to 6.65) | -0.494 |
| Ridge regression | Machine learning | 4.93 (4.17 to 5.81) | +0.123 |
| LightGBM | Machine learning | 4.73 (4.18 to 5.52) | +0.079 |
| XGBoost | Machine learning | 5.41 (4.40 to 6.82) | -0.204 |

![Test B: forecasting 2023 and 2024: LightGBM 4.73; Ridge regression 4.93; Overall average 5.06; XGBoost 5.41; Insurer's rate last year 5.51 percentage points.](reports/figures/step7b_test_b.png)

> **Finding:** Best on Test B is "LightGBM" at 4.73 points versus 5.06 for the overall average (range 4.18 to 5.52). Repeating the insurer's last-year rate misses by 5.51, worse than the average. The ranges overlap, so a gap of a few tenths of a point is within noise.

## Step 8. Extra Validation: Where Is the Model Wrong?

A single average error hides problems. This step re-creates the Test A predictions for LightGBM (and checks they match the numbers above exactly), then looks at calibration, subgroups, the worst misses, and a deliberately wrong "leaky" test to show why grouping by insurer matters.

```python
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
```

Output:

```text
LightGBM Test A typical miss re-created: 6.2556 points (matches 6.2556)
Overall-average baseline: 5.5134 points
```

### 8a. Calibration: are predictions the right size?
Plans are sorted by predicted rate into ten equal groups. If the model were useful, the predicted and actual averages would rise together along the diagonal.

```python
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
```

| group | plans | predicted | actual |
|---|---|---|---|
| 1 | 1,019 | 9.5% | 15.0% |
| 2 | 1,016 | 13.2% | 16.1% |
| 3 | 1,020 | 15.5% | 18.5% |
| 4 | 1,014 | 17.2% | 18.8% |
| 5 | 1,003 | 18.8% | 19.1% |
| 6 | 1,011 | 19.9% | 21.3% |
| 7 | 1,013 | 21.2% | 20.3% |
| 8 | 1,020 | 22.2% | 20.4% |
| 9 | 1,011 | 23.7% | 18.1% |
| 10 | 1,011 | 27.3% | 18.0% |

![Calibration chart: average predicted versus actual denial rate in ten groups for unseen insurers, compared with the perfect diagonal.](reports/figures/step8a_calibration.png)

> **Finding:** Predictions span 9.5% to 27.3%, but the actual averages in those ten groups span only 15.0% to 21.3% (correlation of the ten points 0.59). The model is overconfident: it separates plans much more than reality does, and the group it rates highest, 27.3%, actually averaged 18.0%.

### 8b. Subgroups: who does the model fail?
Typical miss for LightGBM versus the plain average inside each subgroup. A positive difference means the model is **worse** than guessing the average there.

```python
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
```

| subgroup | level | plans | lightgbm | average | lightgbm_minus_average |
|---|---|---|---|---|---|
| metal level | Bronze | 1,914 | 5.52 | 4.65 | +0.87 |
| metal level | Bronze Expanded | 1,772 | 6.28 | 5.90 | +0.38 |
| metal level | Catastrophic | 266 | 8.70 | 7.27 | +1.43 |
| metal level | Gold | 2,462 | 5.95 | 5.12 | +0.82 |
| metal level | Platinum | 109 | 4.86 | 5.25 | -0.38 |
| metal level | Silver | 3,615 | 6.47 | 5.70 | +0.77 |
| market | Individual | 9,949 | 6.25 | 5.51 | +0.74 |
| market | Small business (SHOP) | 189 | 7.74 | 6.41 | +1.33 |
| plan size | 1,000 to 10,000 claims | 3,053 | 7.56 | 7.34 | +0.23 |
| plan size | 10,000 to 100,000 | 4,723 | 6.55 | 6.28 | +0.27 |
| plan size | over 100,000 | 2,362 | 6.20 | 5.38 | +0.82 |
| data year | 2020 | 1,781 | 8.35 | 6.89 | +1.47 |
| data year | 2021 | 1,987 | 7.38 | 7.08 | +0.30 |
| data year | 2022 | 1,696 | 6.08 | 5.34 | +0.73 |
| data year | 2023 | 2,253 | 5.79 | 4.90 | +0.89 |
| data year | 2024 | 2,421 | 4.90 | 4.38 | +0.52 |

> **Finding:** LightGBM is worse than the plain average in 15 of 16 subgroups (largest gap +1.47 points) and better in 1 (largest gain -0.38). Subgroups with fewer than 30 plans are left out.

### 8c. The biggest misses

```python
err = pd.DataFrame({"state": p.state, "metal": p.metal, "data_year": p.data_year, "claims": w, "actual": y, "predicted": oof})
err["miss_points"] = (err.predicted - err.actual) * 100
show(err.reindex(err.miss_points.abs().sort_values(ascending=False).index).head(8).reset_index(drop=True),
     fmt={"claims": "{:,.0f}", "actual": "{:.1%}", "predicted": "{:.1%}", "miss_points": "{:+.1f}", "data_year": "{:d}"})
big_miss = (err.miss_points.abs() > 20).mean()
note(f"{big_miss:.1%} of plans are missed by more than 20 points. The worst misses are plans with actual denial rates of {err.actual.nlargest(8).min():.0%} or more while the model predicted about {err.predicted.loc[err.actual.nlargest(8).index].median():.0%}. Such extreme rates may be real or may be reporting quirks; the data cannot tell which, and plan labels do not predict them.")
```

| state | metal | data_year | claims | actual | predicted | miss_points |
|---|---|---|---|---|---|---|
| TX | Bronze Expanded | 2020 | 7,296 | 88.1% | 18.0% | -70.1 |
| NE | Silver | 2023 | 8,023 | 84.9% | 18.6% | -66.3 |
| TN | Silver | 2020 | 4,881 | 83.3% | 17.6% | -65.7 |
| NE | Silver | 2024 | 1,768 | 88.7% | 23.8% | -64.9 |
| TN | Bronze Expanded | 2020 | 5,882 | 81.0% | 16.7% | -64.3 |
| TN | Bronze Expanded | 2020 | 3,716 | 80.3% | 16.7% | -63.7 |
| TN | Bronze Expanded | 2020 | 4,577 | 79.7% | 16.7% | -63.0 |
| TN | Silver | 2020 | 7,345 | 79.2% | 17.6% | -61.6 |

> **Finding:** 4.2% of plans are missed by more than 20 points. The worst misses are plans with actual denial rates of 80% or more while the model predicted about 18%. Such extreme rates may be real or may be reporting quirks; the data cannot tell which, and plan labels do not predict them.

### 8d. What a leaky test would have claimed
The wrong way to test: split plans **at random** and give the model the insurer's ID. Other plans of the same insurer and year are then in the training data, so the model just remembers the insurer. This is shown only to demonstrate the trap. **Do not read it as a real result.**

```python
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
```

| test | lightgbm_typical_miss_pts |
|---|---|
| Honest: unseen insurers (Test A) | 6.26 |
| Wrong: random split, insurer ID given | 2.49 |

> **Finding:** The leaky test reports a miss of 2.49 points, far better than the honest 6.26, and would have made the model look strong. It cannot be used for a plan from an insurer that is not in the data, which is why Test A groups by insurer.

### 8e. Is each model really better or worse than the average? A paired comparison
Overlapping ranges in Step 7 are a cautious test, because every model is scored on the same plans. A **paired** comparison resamples whole insurers (1,000 times) and measures the **difference in typical miss between a model and the overall average**. If the 95 percent range of the difference stays below zero the model is reliably better; above zero reliably worse; across zero, no clear difference.

```python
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
```

| test | model | difference | low | high | verdict |
|---|---|---|---|---|---|
| A: unseen insurers | LightGBM | +0.74 | +0.20 | +1.30 | reliably worse |
| B: forecast | Ridge regression | -0.14 | -0.83 | +0.53 | no clear difference |
| B: forecast | LightGBM | -0.33 | -0.97 | +0.28 | no clear difference |
| B: forecast | XGBoost | +0.35 | -0.33 | +1.16 | no clear difference |

> **Finding:** Negative means better than guessing the average. LightGBM in test A: +0.74 points (+0.20 to +1.30), reliably worse; Ridge regression in test B: -0.14 points (-0.83 to +0.53), no clear difference; LightGBM in test B: -0.33 points (-0.97 to +0.28), no clear difference; XGBoost in test B: +0.35 points (-0.33 to +1.16), no clear difference.

### 8f. Robustness: hold out whole companies, not just issuer IDs
Test A holds out issuer IDs, but one company can sell under several IDs (often one per state). Plans of the same company in different folds could make the models look better than they should on a truly new insurer. This repeats Test A holding out **all IDs of a company together**, matched by name, and then by **brand** (the first word of the name), which is stricter but may lump together unrelated companies that share a first word, such as "Blue". Name matching is crude, so some overlap between related companies can remain.

```python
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
```

Output:

```text
issuer IDs: 222 | companies by name: 175 | companies with more than one issuer ID: 19
```

| typical miss in points (95% range) | issuer ID (Test A above) | company name | brand (first word of name) |
|---|---|---|---|
| Overall average | 5.51 (4.95 to 6.08) | 5.52 (4.89 to 6.15) | 5.50 (4.89 to 6.45) |
| State average | 5.50 (4.89 to 6.11) | 5.67 (4.95 to 6.33) | 5.45 (4.70 to 6.55) |
| Ridge regression | 5.56 (4.90 to 6.22) | 5.65 (4.87 to 6.44) | 5.69 (4.98 to 6.79) |
| LightGBM | 6.26 (5.57 to 6.96) | 6.25 (5.52 to 7.02) | 6.20 (5.60 to 7.15) |
| XGBoost | 6.22 (5.62 to 6.85) | 6.42 (5.76 to 7.14) | 6.25 (5.70 to 7.34) |
| groups held out together | 222 | 175 | 87 |

> **Finding:** Under all three groupings no learning model has a lower typical miss than guessing the overall average, so the Test A conclusion does not depend on how insurers are grouped. The ranges widen as the groups get coarser, as expected with fewer independent groups.

## Step 9. Results, Limits and What Was Verified

```python
first, last_y = trend.iloc[0], trend.iloc[-1]
summary = pd.DataFrame([
    {"question": "How often are claims denied?", "result": f"{trend.rate.min():.1%} to {trend.rate.max():.1%} by data year ({last_y.rate:.1%} in {int(last_y.data_year)})"},
    {"question": "How much do plans differ?", "result": f"Middle 80 percent of plans: {sp['p10']:.1%} to {sp['p90']:.1%} (median {sp['median']:.1%}, {sp['n']:,} plans with 1,000+ claims)"},
    {"question": "Do appeals work?", "result": f"{ap.overturned_share.min():.0%} to {ap.overturned_share.max():.0%} of internal appeals overturned the denial"},
    {"question": "Test A: plan details only, unseen insurers", "result": f"Best \"{best_a['model']}\" {best_a['mae']:.2f} points vs overall average {avg_a['mae']:.2f}"},
    {"question": "Test B: forecast 2023 and 2024", "result": f"Best \"{best_b['model']}\" {best_b['mae']:.2f} points vs overall average {avg_b['mae']:.2f}; last year's rate {last['mae']:.2f}; paired comparison: " + ", ".join(f"{r.model} {r.verdict}" for r in pd_tbl[pd_tbl.test.str.startswith("B")].itertuples())},
])
show(summary)
```

| question | result |
|---|---|
| How often are claims denied? | 16.6% to 21.3% by data year (20.3% in 2024) |
| How much do plans differ? | Middle 80 percent of plans: 8.5% to 29.1% (median 17.6%, 10,138 plans with 1,000+ claims) |
| Do appeals work? | 33% to 44% of internal appeals overturned the denial |
| Test A: plan details only, unseen insurers | Best "State average" 5.50 points vs overall average 5.51 |
| Test B: forecast 2023 and 2024 | Best "LightGBM" 4.73 points vs overall average 5.06; last year's rate 5.51; paired comparison: Ridge regression no clear difference, LightGBM no clear difference, XGBoost no clear difference |

**Conclusion.** About one claim in five is denied, plans differ a lot, and a large share of the appeals that are filed succeed. Machine learning on the labels that real public data provides (state, metal level, plan type, market, year) did **not** beat simply guessing the average: on insurers the model had never seen, LightGBM was reliably **worse** than the average (paired comparison, Step 8e). When forecasting later years with the insurer's own previous-year rate added, no model was reliably better or worse than the average; the best point estimate was a small gain that is inside the margin of error. Most of the variation sits with **which insurer** and **which year**, which plan labels cannot see. This is a result for these models, with settings fixed in advance, on these features and this much data. It is not proof that prediction is impossible: tuned or better-chosen models, more years of data and more informative features could do better and might lead to more useful insights, but those are ideas to test (see below), not findings. A model that is actually useful for a team that manages claims and denials would most likely need claim-level detail (procedure, diagnosis, payer rules, documentation), which is private and not in this data.

### What Could Improve the Results
These are ideas to test, not findings. Each would have to be judged with the same leakage-safe validation used here, and tuning must never touch the test data.
- **Tune and refine the models.** Search the settings (for example stronger regularisation, fewer trees) inside each training fold, using insurer-grouped cross-validation. Also try models that share information across plans of the same insurer, or that predict the change from last year's rate instead of the rate itself.
- **Use more data.** CMS also publishes 2021 and 2027 releases at the same address pattern, which are not used here. More years would give the forecast test enough power to tell a small real gain from noise. Layout changes between releases would need the same care as in Step 4.
- **Add more informative features.** Insurer-level details (size, number of plans, market share) are the most promising, because the insurer and year explain most of the variation. Other public CMS files describe the same plans, such as plan attributes and rates, and might be joined by plan ID (whether the IDs match was not checked).
- **Use claim-level data** (procedure, diagnosis, payer rules, documentation) where it can be accessed lawfully. This is where denial prediction is done in practice, and it is not available in public data.

### Limitations
- **Totals only.** No procedure, diagnosis or patient details, so this cannot say which kinds of claims are denied.
- **Self-reported and unaudited.** Exchange plans in 33 states only; not employer plans, Medicare or Medicaid. CMS says these counts are not a measure of plan or insurer quality.
- **Size.** There are over ten thousand usable plan rows, but not tens of thousands.
- **Data year** is the release year minus 2, from the CMS description; it was not confirmed inside the files.
- **The counting method changed in 2024** (in-network and out-of-network added up here), so small year-to-year changes may be artefacts.
- **Denial reasons are partial and dominated by a few insurers** (see Step 5b).
- **Model results:** the 95 percent ranges overlap heavily, so small differences between models cannot be told apart from noise (the paired comparison in Step 8e is the sharper test). Hyperparameters were fixed in advance, not tuned, so a tuned model might do better. The calibration check in Step 8 shows the models predict wider differences than actually occur, which is the pattern that regularisation can help, but it also suggests the plan details carry little information, so tuning alone may not be enough. Tuning would have to use nested, insurer-grouped cross-validation to be trusted.
- **Appeals** are a self-selected sample of denials, and one insurer filed most of the 2023 appeals (Step 5e).
- **Insurer grouping is imperfect.** Test A holds out issuer IDs, and one company can have several. Step 8f repeats the test by company and brand name, which is crude name matching, so some overlap between related companies can remain.
- **Plan-level results cover only plans with usable counts** (Step 4), and a few plans have extreme rates that may be reporting quirks (Step 5c).
- **The source files can change.** CMS can replace a file at its address. The fingerprints in Step 1 identify the exact files used here, and the check in Step 1 shows whether the server still serves the same 2022 file.

### Verified
- **Verified by code in this report:** the 2022 release re-downloads byte for byte identical (Step 1); no issuer ID is in both train and test in Test A (and Step 8f holds out whole companies and brands); Test B trains only on earlier years; the cleaned counts add up as shown in Step 4; the Test A numbers were re-created independently in Step 8 and match; the report numbers match `reports/real_metrics.json` (next cell); regression tests cover the column-name trap.

```python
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
```

Output:

```text
match: trend rates
match: reason shares
match: spread percentiles
match: Test A numbers
match: Test B numbers
match: plan rows
match: insurer rows

Library versions: {'lightgbm': '4.7.0', 'xgboost': '3.4.1', 'scikit_learn': '1.9.1'}
```

```python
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
```

Output:

```text
- **Denials:** across 11,153 usable plan-years from 226 insurers in 33 states (data years 2020 to 2024), about 1 in 5 claims is denied (16.6% to 21.3% by year). The middle 80 percent of plans deny between 8.5% and 29.1%, and the insurer and year alone explain 81% of that variation.
- **Appeals:** 33% to 44% of internal appeals reversed the denial, but only about 0.1 to 0.4 appeals are filed per 100 denials. The 2023 figure is inflated by a single insurer that filed 58% of that year's appeals.
- **Predicting for insurers the models had never seen** (from state, metal level, plan type, market and year): best was "State average" (a no-learning baseline) at a typical miss of 5.50 percentage points against 5.51 for guessing the overall average; LightGBM was reliably worse than the average (+0.74 points, 95% range +0.20 to +1.30). The same holds when whole companies or brands are held out together (Step 8f).
- **Forecasting 2023 and 2024** with the insurer's previous-year rate added: best "LightGBM" at 4.73 points against 5.06 for the average; paired comparison with the average: no clear difference for all 3 models.
- **Bottom line:** no learning model was reliably better than guessing the average on these plan details. That does not prove prediction is impossible. Tuned or better-chosen models, more years of data and more informative features may do better, but none of that was tested here (see Step 9). A practical predictor would most likely need claim-level detail, which is private.
```
