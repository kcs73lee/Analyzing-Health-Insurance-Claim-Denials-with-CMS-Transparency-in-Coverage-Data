## Real-data analysis: national trend, denial reasons, spread across plans, appeal outcomes, and a small
## plan-level model. Writes reports/real_metrics.json (the numbers the simple dashboard shows).
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from health_claim_denials import real_tic as T

ROOT = T.ROOT
REASON_LABELS = {"reason_referral": "Referral required", "reason_out_of_network": "Out of network", "reason_excluded": "Service not covered (excluded)",
                 "reason_not_medically_necessary": "Not medically necessary", "reason_behavioral_health_necessity": "Not medically necessary (mental health)",
                 "reason_benefit_limit": "Benefit limit reached", "reason_not_covered": "Member not covered", "reason_experimental": "Experimental or cosmetic",
                 "reason_administrative": "Administrative reason", "reason_other": "Other reason"}


## Claims-weighted denial rate per data year from the issuer table (all issuers, all claims they reported).
def trend(issuers: pd.DataFrame):
    g = issuers.groupby("data_year").agg(issuers=("issuer_id", "size"), claims=("issuer_received", "sum"), denied=("issuer_denied", "sum"))
    g["rate"] = g["denied"] / g["claims"]
    return g.reset_index().to_dict("records")


## Share of denied claims by reason, 2024+ releases only (their 10 categories), complete rows only.
def reasons(plans: pd.DataFrame):
    p = plans[plans["puf_year"] >= 2024].copy()
    cols = list(REASON_LABELS)
    p["rsum"] = p[cols].sum(axis=1, min_count=1)
    ok = p[(p["rsum"] / p["plan_denied"]).between(0.9, 1.1)]
    tot = ok[cols].sum()
    out = [{"reason": REASON_LABELS[c], "share": float(tot[c] / tot.sum()), "claims": float(tot[c])} for c in cols]
    return sorted(out, key=lambda r: -r["share"]), len(ok), len(p)


## Spread of plan denial rates (plans with at least 1,000 claims), in 5-point bins, plus percentiles.
def spread(plans: pd.DataFrame):
    p = plans[plans["plan_received"] >= 1000]
    bins = np.arange(0, 0.65, 0.05)
    h, _ = np.histogram(p["denial_rate"].clip(upper=0.6499), bins=bins)
    q = p["denial_rate"].quantile([.1, .5, .9]).to_dict()
    return {"bins": [{"lo": float(a), "hi": float(b), "plans": int(n)} for a, b, n in zip(bins[:-1], bins[1:], h)],
            "p10": q[.1], "median": q[.5], "p90": q[.9], "n": int(len(p))}


## Share of internal appeals that were overturned (the denial was reversed), by data year.
def appeals(issuers: pd.DataFrame):
    g = issuers.groupby("data_year").agg(filed=("int_filed", "sum"), over=("int_over", "sum"), claims=("issuer_received", "sum"))
    g["rate"] = g["over"] / g["filed"]
    g["filed_per_1000_denials"] = 0.0
    return g.reset_index().to_dict("records")


## Weighted mean absolute error (in percentage points) with a 95 percent range from resampling whole insurers.
def mae_ci(y, pred, w, groups, n=400, seed=0):
    g = pd.factorize(groups)[0]
    num, den = np.bincount(g, w * abs(y - pred)), np.bincount(g, w)
    idx = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    vals = num[idx].sum(axis=1) / den[idx].sum(axis=1) * 100
    return float(num.sum() / den.sum() * 100), [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


## Turn one set of predictions into a table row: typical miss with range, and R squared against guessing the average.
def score_row(name, kind, desc, y, pred, w, groups, ref):
    mae, ci = mae_ci(y, pred, w, groups)
    ss = lambda a: float(np.sum(w * (y - a) ** 2))
    return {"model": name, "kind": kind, "what": desc, "mae": mae, "mae_ci": ci, "r2": 1 - ss(pred) / ss(ref)}


## Fresh copies of the three learning models (ridge linear regression, LightGBM, XGBoost) for a given feature table.
def make_models():
    return {"Ridge regression": Ridge(alpha=10.0),
            "LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, random_state=0, verbose=-1),
            "XGBoost": xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, min_child_weight=5, tree_method="hist", enable_categorical=True, random_state=0)}


WHAT = {"Overall average": "Guess the same overall rate for every plan (no learning).", "State average": "Guess the average rate of the plan's state (no learning).",
        "Insurer's rate last year": "Guess that a plan repeats its insurer's rate from the year before (no learning).",
        "Ridge regression": "A straight-line model with a penalty that keeps it simple.", "LightGBM": "Many small decision trees added one after another (gradient boosting).",
        "XGBoost": "Another gradient-boosted trees library, a close cousin of LightGBM."}


## Fit every model on a train split and predict a test split (X for trees, dummies for ridge).
def fit_predict(models, Xtree, Xdum, y, w, tr, te):
    out = {}
    for name, m in models.items():
        X = Xdum if name == "Ridge regression" else Xtree
        m.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        out[name] = m.predict(X.iloc[te])
    return out


## Task A: use only plan details (state, metal level, plan type, market, new insurer, year) to predict a plan's denial rate for insurers the model has never seen.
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


## Task B: forecast 2023 and 2024 plan denial rates, training on 2021 and 2022, when the insurer's own previous-year rate is known.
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


## Descriptive only (not a prediction): share of plan-to-plan variation that is just "which insurer and year".
def insurer_share(plans: pd.DataFrame):
    p = plans[plans["plan_received"] >= 1000].reset_index(drop=True)
    y, w = p["denial_rate"].to_numpy(), p["plan_received"].to_numpy()
    im = p.assign(wy=y * w, w=w).groupby(["issuer_id", "data_year"])[["wy", "w"]].transform("sum")
    ss = lambda a: float(np.sum(w * (y - a) ** 2))
    return 1 - ss((im["wy"] / im["w"]).to_numpy()) / ss(np.full(len(p), np.average(y, weights=w)))


## Run every analysis and write reports/real_metrics.json.
def main():
    plans, issuers = pd.read_parquet(ROOT / "data" / "tic_plans.parquet"), pd.read_parquet(ROOT / "data" / "tic_issuers.parquet")
    rs, ok, tot = reasons(plans)
    total = json.loads((ROOT / "data" / "tic_counts.json").read_text())["medical_plan_records"]
    out = {"counts": {"medical_plan_records": total, "plan_rows": int(len(plans)), "issuer_rows": int(len(issuers)), "plan_claims": float(plans["plan_received"].sum()),
                      "issuer_claims": float(issuers["issuer_received"].sum()), "reason_rows_used": ok, "reason_rows_total": tot,
                      "states": int(plans["state"].nunique()), "issuers": int(issuers["issuer_id"].nunique())},
           "trend": trend(issuers), "reasons": rs, "spread": spread(plans), "appeals": appeals(issuers), "unseen": model_unseen(plans), "forecast": model_forecast(plans, issuers), "issuer_year_share": insurer_share(plans),
           "versions": {"lightgbm": lgb.__version__, "xgboost": xgb.__version__, "scikit_learn": sklearn.__version__}}
    (ROOT / "reports" / "real_metrics.json").write_text(json.dumps(out, indent=2))
    for k in ("unseen", "forecast"):
        print(k, [(r["model"], round(r["mae"], 2), round(r["r2"], 3)) for r in out[k]["rows"]])
    print(out["issuer_year_share"], out["versions"])
    print([(r["data_year"], round(r["rate"], 3)) for r in out["trend"]], [(r["reason"], round(r["share"], 3)) for r in rs[:5]])
    print(out["spread"]["p10"], out["spread"]["median"], out["spread"]["p90"], [(r["data_year"], round(r["rate"], 3)) for r in out["appeals"]])


if __name__ == "__main__":
    main()
