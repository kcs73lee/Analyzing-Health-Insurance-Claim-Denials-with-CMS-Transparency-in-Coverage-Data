## Real-data build: reads the CMS Transparency in Coverage PUF (insurer-reported ACA Marketplace claims
## and denials, 5 releases) and writes two clean tables: one row per plan-year and one per issuer-year.
## This is REAL, public, aggregated data (counts per plan), not claim-level records.
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "real_tic"
LAG = 2   ## CMS says each PUF holds claims from two plan years earlier (taken from the CMS page, not stated inside the files)

## Denial reason columns that mean the same thing in every release (name in 2024+ files, name in 2022-23 files).
REASONS = {
    "reason_referral": ["Plan_Number_Claims_Denied_Referral_Required"],
    "reason_out_of_network": ["Plan_Number_Claims_Denied_Due_To_Out_Of_Network", "Plan_Number_Claims_Denied_Out_of_Network"],
    "reason_excluded": ["Plan_Number_Claims_Denied_Services_Excluded"],
    "reason_not_medically_necessary": ["Plan_Number_Claims_Denied_Not_Medically_Necessary_Excluding_Behavioral_Health",
                                       "Plan_Number_Claims_Denied_Not_Medically_Necessary_Excl_Behavioral_Health"],
    "reason_behavioral_health_necessity": ["Plan_Number_Claims_Denied_Not_Medically_Necessary_Behavioral_Health_Only"],
    "reason_benefit_limit": ["Plan_Number_Claims_Denied_Due_To_Enrolle_Benefit_Limit_Reached"],
    "reason_not_covered": ["Plan_Number_Claims_Denied_Due_To_Member_Not_Covered"],
    "reason_experimental": ["Plan_Number_Claims_Denied_Due_To_Investigational_Experimental_Cosmetic_Proceduce"],
    "reason_administrative": ["Plan_Number_Claims_Denied_Due_To_Administrative_Reason"],
    "reason_other": ["Plan_Number_Claims_Denied_Other"],
}


## Turn a cell into a number; the CMS markers "*", "**", "***" and "N/A" (not available or suppressed) become missing.
def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


## First column from a list of candidate names that exists, as numbers; all missing if none exists.
def pick(df: pd.DataFrame, names) -> pd.Series:
    for n in names:
        if n in df.columns:
            return to_num(df[n])
    return pd.Series(np.nan, index=df.index)


## Add two count columns, treating a missing value as zero only when the other is present (never both missing).
def add_counts(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.add(b, fill_value=0).where(a.notna() | b.notna())


## Read every sheet of every release into one long table with cleaned column names.
def read_all(raw: Path = RAW) -> pd.DataFrame:
    frames = []
    for f in sorted(raw.glob("*/*.xlsx")):
        year = int(f.parent.name)
        xl = pd.ExcelFile(f)
        for sheet in xl.sheet_names[1:]:
            d = xl.parse(sheet, header=2)
            d.columns = [re.sub(r'["\s]+$', "", str(c)) for c in d.columns]
            d["puf_year"], d["market"] = year, sheet.split(" - ")[1]
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


## Standardise one row per plan-year (medical plans only, dental excluded) with harmonised counts.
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


## Plan table: keep rows with usable counts (received above zero, denied not above received).
def plan_table(d: pd.DataFrame) -> pd.DataFrame:
    p = d[d["plan_received"].notna() & d["plan_denied"].notna() & (d["plan_received"] > 0) & (d["plan_denied"] <= d["plan_received"])].copy()
    p["denial_rate"] = p["plan_denied"] / p["plan_received"]
    return p.drop(columns=["issuer_received", "issuer_denied", "int_filed", "int_over", "ext_filed", "ext_over"]).reset_index(drop=True)


## Issuer table: one row per issuer, state, market and year (the issuer numbers repeat across plan rows).
def issuer_table(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["data_year", "puf_year", "market", "state", "issuer_id", "issuer_name", "issuer_received", "issuer_denied", "int_filed", "int_over", "ext_filed", "ext_over"]
    i = d[cols].drop_duplicates(subset=["data_year", "market", "state", "issuer_id"])
    i = i[i["issuer_received"].notna() & i["issuer_denied"].notna() & (i["issuer_received"] > 0) & (i["issuer_denied"] <= i["issuer_received"])].copy()
    i["denial_rate"] = i["issuer_denied"] / i["issuer_received"]
    return i.reset_index(drop=True)


## Build and save both tables; returns them.
def build():
    d = clean(read_all())
    plans, issuers = plan_table(d), issuer_table(d)
    (ROOT / "data" / "tic_counts.json").write_text(json.dumps({"medical_plan_records": int(len(d))}))
    plans.to_parquet(ROOT / "data" / "tic_plans.parquet", index=False)
    issuers.to_parquet(ROOT / "data" / "tic_issuers.parquet", index=False)
    return d, plans, issuers


if __name__ == "__main__":
    d, p, i = build()
    print("medical plan-year records:", len(d), "| usable plan rows:", len(p), "| usable issuer rows:", len(i))
    print(p.groupby("data_year").agg(plans=("plan_id", "size"), claims=("plan_received", "sum"), denied=("plan_denied", "sum")))
    print(i.groupby("data_year").agg(issuers=("issuer_id", "size"), claims=("issuer_received", "sum"), denied=("issuer_denied", "sum")))
