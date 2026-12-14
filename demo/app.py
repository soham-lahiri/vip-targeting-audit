import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="VIP Audit Lab", layout="wide")

# ---------- load what the notebook saved ----------
models = joblib.load("demo_models.joblib")
vip = pd.read_csv("vip_test.csv")
examples = pd.read_csv("example_bettors.csv", index_col=0)
feature_cols = models["feature_cols"]


def transform(df):
    # same transform as the notebook
    X = np.log1p(df[feature_cols].clip(lower=0))
    X["bets_growth"] = np.sign(df["bets_growth"]) * np.log1p(df["bets_growth"].abs())
    X["total_lost"] = np.sign(df["total_lost"]) * np.log1p(df["total_lost"].abs())
    return X


def audit_row(th):
    # drop VIP picks whose predicted risk is at or above the threshold
    kept = vip[vip["risk"] < th]
    return {
        "VIPs kept": len(kept),
        "Flagged bettors left": int(kept["RG_case"].sum()),
        "Observed losses kept (%)": round(kept["future_loss"].sum() / vip["future_loss"].sum() * 100, 1),
        "Predicted losses kept (%)": round(kept["pred_loss"].sum() / vip["pred_loss"].sum() * 100, 1),
    }


st.title("VIP Audit Lab")
st.write("A loss model picks the top 10% of new bettors as VIPs. This app checks how many of those picks "
         "a risk model flags, and what excluding them costs. Built on the iTeam's trained models (test cohort: 787 bettors).")

tab1, tab2 = st.tabs(["1 · Threshold audit", "2 · Score a bettor"])

# ---------- tab 1: threshold audit ----------
with tab1:
    st.subheader("Exclude high-risk VIP picks")
    choice = st.select_slider(
        "Drop VIP picks with predicted risk at or above:",
        options=["None", 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60],
        value="None",
    )
    th = 1.01 if choice == "None" else choice
    row = audit_row(th)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("VIPs kept (of 78)", row["VIPs kept"])
    c2.metric("Flagged bettors left", row["Flagged bettors left"])
    c3.metric("Predicted losses kept", f'{row["Predicted losses kept (%)"]}%')
    c4.metric("Observed losses kept", f'{row["Observed losses kept (%)"]}%')
    if row["VIPs kept"] > 0:
        share = row["Flagged bettors left"] / row["VIPs kept"] * 100
        st.write(f"**{share:.0f}%** of the remaining VIP picks are still flagged bettors.")

    # every threshold at once, for the charts and table
    table = pd.DataFrame([audit_row(t) for t in [1.01, 0.95, 0.90, 0.85, 0.80, 0.75]],
                         index=["None", "≥ 0.95", "≥ 0.90", "≥ 0.85", "≥ 0.80", "≥ 0.75"])
    table.index.name = "Exclusion"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5))
    ax1.bar(table.index, table["Flagged bettors left"], color="tab:orange")
    ax1.set_title("Flagged bettors left in VIP picks")
    ax2.bar(table.index, table["Predicted losses kept (%)"], color="tab:blue")
    ax2.set_title("Predicted VIP losses kept (%)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Exclusion threshold")
        ax.bar_label(ax.containers[0])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    plt.tight_layout()
    st.pyplot(fig)
    st.dataframe(table)
    st.caption("0.90 / 0.85 / 0.80 were chosen on the validation cohort. Retrospective comparison on a case-control "
               "sample: not the revenue effect of changing promotions. Observed losses can go below 0% when the "
               "remaining VIPs won money.")

# ---------- tab 2: score a bettor ----------
with tab2:
    st.subheader("Score a bettor from their first 30 days")
    preset = st.selectbox("Start from a real test-set bettor or enter your own:",
                          ["Quiet bettor (missed by models)", "Heavy bettor (caught by both)", "Custom"])
    start = examples.loc[preset] if preset != "Custom" else examples.iloc[0]

    a, b = st.columns(2)
    with a:
        active_days = st.number_input("Active days (1-30)", 1, 30, int(start["active_days"]))
        total_bets = st.number_input("Total bets", 0, 100000, int(start["total_bets"]))
        total_staked = st.number_input("Total staked (€)", 0.0, 1e7, float(round(start["total_staked"], 2)))
        total_lost = st.number_input("Net lost (€, negative = won)", -1e7, 1e7, float(round(start["total_lost"], 2)))
    with b:
        n_products = st.number_input("Products used (1-4)", 1, 4, int(start["n_products"]))
        share_live = st.slider("Share of live bets", 0.0, 1.0, float(round(start["share_live"], 2)))
        bets_growth = st.number_input("Bets growth (2nd half − 1st half)", -100000, 100000, int(start["bets_growth"]))
        daily_bets_std = st.number_input("Daily bets std. dev.", 0.0, 10000.0, float(round(start["daily_bets_std"], 2)))

    bettor = pd.DataFrame([{
        "active_days": active_days, "total_bets": total_bets, "total_staked": total_staked,
        "total_lost": total_lost, "n_products": n_products,
        "bets_per_day": total_bets / active_days,
        "stake_per_bet": total_staked / total_bets if total_bets > 0 else 0,
        "share_live": share_live, "bets_growth": bets_growth, "daily_bets_std": daily_bets_std,
    }])
    X = transform(bettor)

    rf_risk = models["rf"].predict_proba(X)[0, 1]
    lr_risk = models["log_reg"].predict_proba(models["scaler"].transform(X))[0, 1]
    rule_flag = bettor["bets_per_day"][0] > models["rule_cut"]
    pred_loss = models["rf_reg"].predict(X)[0]
    is_vip = pred_loss >= models["vip_cutoff"]

    st.divider()
    def status(flag, yes, no):
        return f"**{yes}**" if flag else no

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Risk score (random forest)", f"{rf_risk:.2f}")
    r1.markdown(status(rf_risk >= models["rf_t"], "High risk", "Not flagged"))
    r2.metric("Logistic regression", f"{lr_risk:.2f}")
    r2.markdown(status(lr_risk >= models["lr_t"], "High risk", "Not flagged"))
    r3.metric(f"Bets per day (rule: > {models['rule_cut']:.2f})", f"{bettor['bets_per_day'][0]:.1f}")
    r3.markdown(status(rule_flag, "High risk", "Not flagged"))
    r4.metric("Predicted loss, days 30–209", f"€{pred_loss:,.0f}")
    r4.markdown(status(is_vip, "VIP pick (top 10%)", "Not a VIP pick"))

    if rule_flag and rf_risk < models["rf_t"]:
        st.info("The simple rule flags this bettor but the model does not: a quiet bettor the model misses.")
    if is_vip and rf_risk >= models["rf_t"]:
        st.warning("The VIP model would target this bettor and the risk model flags them: the overlap this audit measures.")
    if preset.startswith("Quiet"):
        st.caption("In reality this bettor was flagged about six months later and lost €3,034 in days 30–209.")
