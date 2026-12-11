## Regression tests for the real-data build (CMS Transparency in Coverage PUF).
import numpy as np
import pandas as pd
from health_claim_denials import real_tic as T


## Minimal raw frame shaped like the 2022-23 release, where "Denied_Out_of_Network" is a REASON column.
def old_release():
    return pd.DataFrame({"puf_year": [2023], "market": ["Ind QHP"], "QHP/SADP": ["QHP"], "State": ["AK"], "Issuer_ID": [1], "Issuer_Name": ["A"],
                         "Plan_ID": ["p1"], "Plan_Type": ["PPO"], "Metal_Level": ["Silver"], "Plan_Number_Claims_Received": ["259,304"],
                         "Plan_Number_Claims_Denied": [59633], "Plan_Number_Claims_Denied_Out_of_Network": [143],
                         "Plan_Number_Claims_Denied_Other": [59490], "Issuer_Claims_Received": [603348], "Issuer_Claims_Denials": [143208]})


## Bug found 2026-12-10: the reason column was added as a network total, giving a 0.2 percent denial rate instead of 23.
def test_old_release_out_of_network_is_a_reason_not_a_total():
    d = T.clean(old_release())
    assert d.loc[0, "plan_denied"] == 59633 and d.loc[0, "reason_out_of_network"] == 143


## Suppression markers (*, **, ***, N/A) must become missing, not zero, and commas must parse.
def test_suppressed_markers_are_missing():
    s = T.to_num(pd.Series(["*", "**", "***", "N/A", "1,234", 5]))
    assert s.isna().tolist() == [True, True, True, True, False, False] and s.iloc[4] == 1234


## In 2024+ releases the in- and out-of-network counts are added together.
def test_new_release_adds_networks():
    r = old_release().drop(columns=["Plan_Number_Claims_Received", "Plan_Number_Claims_Denied"]).assign(
        puf_year=2025, **{"QHP or SADP?": "QHP", "Plan_Number_Claims_Received_In_Network": 90, "Plan_Number_Claims_Received_Out_of_Network": 10,
                          "Plan_Number_Claims_Denied_In_Network": 15, "Plan_Number_Claims_Denied_Out_of_Network": 5})
    d = T.clean(r)
    assert d.loc[0, "plan_received"] == 100 and d.loc[0, "plan_denied"] == 20


## Rows with denied above received, or zero received, are dropped from the plan table.
def test_plan_table_drops_impossible_rows():
    d = pd.DataFrame({"plan_received": [100, 100, 0, np.nan], "plan_denied": [10, 150, 0, 5]})
    for c in ("issuer_received", "issuer_denied", "int_filed", "int_over", "ext_filed", "ext_over"): d[c] = 0
    assert len(T.plan_table(d)) == 1
