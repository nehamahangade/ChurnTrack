"""
ChurnTrack dashboard.

Five views, ordered the way a retention meeting actually runs:

    Overview   -> how much revenue is at risk, and where
    Accounts   -> who exactly, ranked by value at risk
    Drivers    -> why they are leaving (SHAP)
    Planner    -> what to do and who to fund, under a real budget
    Model      -> can we trust the numbers

Charts follow the validated palette in app/theme.py. Risk severity is an
ordinal one-hue ramp; retention plays use fixed categorical slots; every
single-measure ranked bar is one colour with no legend.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import theme as T  # noqa: E402
from churntrack.config import get_config  # noqa: E402
from churntrack.retention.impact import (  # noqa: E402
    DISCLAIMER,
    add_value_at_risk,
    experiment_design,
    portfolio_summary,
)
from churntrack.retention.recommend import RetentionRecommender  # noqa: E402
from churntrack.utils.io import load_table  # noqa: E402

st.set_page_config(
    page_title="ChurnTrack — Retention Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
      .stApp {{ background: {T.PLANE}; }}
      .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }}

      .ct-tile {{
          background: {T.SURFACE}; border: 1px solid {T.BORDER}; border-radius: 12px;
          padding: 16px 18px; height: 100%;
          box-shadow: 0 1px 2px rgba(50,16,23,0.05);
      }}
      .ct-tile-label {{
          color: {T.INK_MUTED}; font-size: 0.78rem; letter-spacing: .04em;
          text-transform: uppercase; margin-bottom: 6px; font-weight: 600;
      }}
      .ct-tile-value {{ color: {T.INK}; font-size: 1.85rem; font-weight: 650; line-height: 1.15; }}
      .ct-tile-sub {{ color: {T.INK_MUTED}; font-size: 0.82rem; margin-top: 4px; }}

      .ct-note {{
          background: {T.ACCENT_TINT}; border-left: 3px solid {T.ACCENT};
          padding: 10px 14px; border-radius: 8px; color: {T.INK}; font-size: 0.85rem;
      }}
      .ct-hint {{
          color: {T.INK_MUTED}; font-size: 0.8rem; margin: -6px 0 10px 0;
      }}
      .ct-chip {{
          display:inline-block; padding: 2px 9px; border-radius: 999px;
          font-size: 0.74rem; font-weight: 600; color: #fff;
      }}

      h1, h2, h3 {{ color: {T.INK}; }}
      [data-testid="stSidebar"] {{ background: {T.PLANE_ALT}; }}
      [data-testid="stMetricValue"] {{ color: {T.INK}; }}

      /* Keep the Plotly toolbar visible instead of fading it in on hover,
         so a chart reads as interactive before you touch it. */
      .js-plotly-plot .modebar {{ opacity: 0.55 !important; }}
      .js-plotly-plot .modebar:hover {{ opacity: 1 !important; }}
      .js-plotly-plot .modebar-btn path {{ fill: {T.INK_MUTED} !important; }}

      .stDataFrame {{ border-radius: 10px; }}
      div[data-baseweb="tag"] {{ background-color: {T.ACCENT} !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading ChurnTrack artefacts…")
def load_all():
    cfg = get_config()
    scored = add_value_at_risk(load_table(cfg.data_processed / "scored_customers.parquet"), cfg)
    drivers = load_table(cfg.data_processed / "customer_drivers.parquet")
    try:
        recs = load_table(cfg.data_processed / "retention_recommendations.parquet")
    except FileNotFoundError:
        recs = None
    try:
        families = load_table(cfg.reports_dir / "shap_driver_families.parquet")
        gimp = load_table(cfg.reports_dir / "shap_global_importance.parquet")
    except FileNotFoundError:
        families, gimp = None, None
    try:
        comparison = load_table(cfg.reports_dir / "model_comparison.parquet")
    except FileNotFoundError:
        comparison = None
    try:
        test_preds = load_table(cfg.data_processed / "test_predictions.parquet")
    except FileNotFoundError:
        test_preds = None
    return cfg, scored, drivers, recs, families, gimp, comparison, test_preds


def tile(label: str, value: str, sub: str = "", accent: str | None = None) -> str:
    bar = (
        f"<div style='height:3px;background:{accent};border-radius:2px;margin:-16px -18px 12px -18px;"
        f"border-top-left-radius:10px;border-top-right-radius:10px;'></div>"
        if accent else ""
    )
    return (
        f"<div class='ct-tile'>{bar}<div class='ct-tile-label'>{label}</div>"
        f"<div class='ct-tile-value'>{value}</div>"
        f"<div class='ct-tile-sub'>{sub}</div></div>"
    )


def risk_chip(band: str) -> str:
    return f"<span class='ct-chip' style='background:{T.RISK_RAMP.get(band, T.INK_MUTED)}'>{band}</span>"


def accounts_heading(bands: list[str]) -> str:
    """Name the Accounts page after whatever the band filter is showing."""
    picked = [b for b in T.RISK_ORDER if b in bands]
    if not picked or len(picked) == len(T.RISK_ORDER):
        return "All accounts"
    if len(picked) == 1:
        return f"{picked[0]} risk accounts"
    return f"{', '.join(picked[:-1])} and {picked[-1]} risk accounts"


try:
    cfg, scored, drivers, recs, families, gimp, comparison, test_preds = load_all()
except FileNotFoundError as exc:
    st.error(
        f"**Artefacts missing.** {exc}\n\nRun the pipeline first:\n\n```bash\npython scripts/run_pipeline.py\n```"
    )
    st.stop()

HORIZON = int(cfg.simulation["prediction_horizon_months"])

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ◆ ChurnTrack")
    st.caption("Churn prediction → explanation → retention action")
    page = st.radio(
        "View",
        ["Overview", "Accounts", "Drivers", "Retention planner", "Model"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(
        f"**Book:** {len(scored):,} live accounts  \n"
        f"**Horizon:** next {HORIZON} months  \n"
        f"**Model:** {scored['model'].iloc[0]}  \n"
        f"**Scored:** {pd.to_datetime(scored['scored_at'].iloc[0]).date()}"
    )
    st.divider()
    st.markdown(
        "<div class='ct-note'><b>Simulated data.</b> Impact figures are modelling "
        "assumptions, not measured savings.</div>",
        unsafe_allow_html=True,
    )

summary = portfolio_summary(scored, cfg)

# ==========================================================================
# 1. OVERVIEW
# ==========================================================================
if page == "Overview":
    st.title("Revenue at risk")
    st.caption(
        f"Expected churn over the next {HORIZON} months across "
        f"{summary['customers']:,} active accounts."
    )

    c1, c2, c3, c4 = st.columns(4)
    crit = scored[scored.risk_band == "Critical"]
    with c1:
        st.markdown(
            tile("Annual recurring revenue", T.money(summary["total_arr"]),
                 f"{summary['customers']:,} accounts"), unsafe_allow_html=True)
    with c2:
        st.markdown(
            tile("ARR at risk", T.money(summary["arr_at_risk"]),
                 f"{summary['pct_arr_at_risk']:.1%} of book",
                 accent=T.RISK_RAMP["High"]), unsafe_allow_html=True)
    with c3:
        st.markdown(
            tile("Expected churned accounts", f"{summary['expected_churned_customers']:,.0f}",
                 f"sum of P(churn) over {HORIZON} months"), unsafe_allow_html=True)
    with c4:
        st.markdown(
            tile("⚠ Critical accounts", f"{len(crit):,}",
                 f"{T.money(crit['clv_at_risk'].sum())} lifetime value at risk",
                 accent=T.STATUS["critical"]), unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.15, 1])

    with left:
        st.subheader("Where the risk sits")
        band = pd.DataFrame(summary["by_band"])
        band["risk_band"] = pd.Categorical(band["risk_band"], T.RISK_ORDER, ordered=True)
        band = band.sort_values("risk_band")
        fig = go.Figure(
            go.Bar(
                x=band["arr_at_risk"], y=band["risk_band"].astype(str), orientation="h",
                marker=dict(color=[T.RISK_RAMP[b] for b in band["risk_band"].astype(str)],
                            line=dict(color=T.SURFACE, width=2)),
                text=[T.money(v) for v in band["arr_at_risk"]],
                textposition="outside", textfont=dict(color=T.INK, size=12),
                hovertemplate=("<b>%{y}</b><br>ARR at risk %{text}"
                               "<br>%{customdata[0]:,} accounts"
                               "<br>mean P(churn) %{customdata[1]:.1%}<extra></extra>"),
                customdata=band[["customers", "avg_probability"]].to_numpy(),
            )
        )
        fig.update_layout(**T.plotly_layout(
            height=320, showlegend=False,
            xaxis=dict(title="ARR at risk", gridcolor=T.GRID, linecolor=T.AXIS,
                       tickfont=dict(color=T.INK_MUTED, size=12),
                       title_font=dict(color=T.INK_MUTED, size=12)),
            yaxis=dict(title="", linecolor=T.AXIS, tickfont=dict(color=T.INK, size=12)),
        ))
        fig.update_xaxes(range=[0, band["arr_at_risk"].max() * 1.22])
        st.markdown(
            "<div class='ct-hint'>Hover any bar for detail · use the toolbar (top-right) "
            "to zoom, reset or download the chart as PNG</div>",
            unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True, config=T.PLOTLY_CONFIG)
        st.caption(
            "Bands are percentiles of the ranked book (top 2% Critical, top 10% High, "
            "top 25% Medium) — not absolute probability cutoffs, which collapse at a "
            f"{scored['churned'].mean():.1%} base rate."
        )

        # Drill-down driven by a real control rather than a chart click: Streamlit's
        # Plotly selection events do not fire on bar traces (verified — clicks and
        # box-select both return an empty point list), and a control is keyboard
        # accessible besides.
        sel = st.segmented_control(
            "Drill into a band", T.RISK_ORDER, default=None, key="band_drill",
            help="Pick a band to list its highest-value accounts")
        if sel:
            sub = scored[scored.risk_band == sel]
            st.markdown(
                f"**{sel}** — {len(sub):,} accounts · {T.money(sub.clv_at_risk.sum())} "
                f"lifetime value at risk · mean P(churn) {sub.churn_probability.mean():.1%}")
            st.dataframe(
                sub.nlargest(10, "clv_at_risk")[
                    ["customer_id", "churn_probability", "mrr", "clv_at_risk", "rfm_segment"]]
                .rename(columns={"customer_id": "Account", "churn_probability": "P(churn)",
                                 "mrr": "MRR", "clv_at_risk": "CLV at risk",
                                 "rfm_segment": "Segment"})
                .style.format({"P(churn)": "{:.1%}", "MRR": "${:,.0f}",
                               "CLV at risk": "${:,.0f}"}),
                use_container_width=True, hide_index=True, height=250)

    with right:
        st.subheader("Risk concentration")
        dec = (scored.groupby("risk_decile")
               .agg(accounts=("customer_id", "size"),
                    arr_at_risk=("arr_at_risk", "sum"),
                    p=("churn_probability", "mean"))
               .reset_index().sort_values("risk_decile"))
        dec["cum_share"] = dec["arr_at_risk"].cumsum() / dec["arr_at_risk"].sum()
        fig2 = go.Figure(
            go.Bar(x=dec["risk_decile"].astype(str), y=dec["arr_at_risk"],
                   marker=dict(color=T.SEQUENTIAL, line=dict(color=T.SURFACE, width=2)),
                   hovertemplate=("Decile %{x}<br>ARR at risk %{y:$,.0f}"
                                  "<br>mean P(churn) %{customdata:.1%}<extra></extra>"),
                   customdata=dec["p"]))
        fig2.update_layout(**T.plotly_layout(
            height=320, showlegend=False,
            xaxis=dict(title="Risk decile (1 = highest risk)", gridcolor=T.GRID,
                       linecolor=T.AXIS, tickfont=dict(color=T.INK_MUTED, size=12),
                       title_font=dict(color=T.INK_MUTED, size=12)),
            yaxis=dict(title="ARR at risk", gridcolor=T.GRID, linecolor=T.AXIS,
                       tickfont=dict(color=T.INK_MUTED, size=12),
                       title_font=dict(color=T.INK_MUTED, size=12)),
        ))
        st.plotly_chart(fig2, use_container_width=True, config=T.PLOTLY_CONFIG)
        top3 = dec.head(3)["arr_at_risk"].sum() / dec["arr_at_risk"].sum()
        st.caption(f"The top 3 deciles hold **{top3:.0%}** of all ARR at risk — "
                   "that concentration is what makes targeted retention worth funding.")

    st.divider()
    st.subheader("Segments ranked by value at risk")
    seg = (scored.groupby("rfm_segment")
           .agg(accounts=("customer_id", "size"),
                churn_p=("churn_probability", "mean"),
                mrr=("mrr", "sum"),
                clv_at_risk=("clv_at_risk", "sum"))
           .reset_index().sort_values("clv_at_risk", ascending=False))
    figs = go.Figure(go.Bar(
        x=seg["clv_at_risk"], y=seg["rfm_segment"], orientation="h",
        marker=dict(color=T.SEQUENTIAL, line=dict(color=T.SURFACE, width=2)),
        text=[T.money(v) for v in seg["clv_at_risk"]], textposition="outside",
        textfont=dict(color=T.INK, size=12),
        hovertemplate=("<b>%{y}</b><br>CLV at risk %{x:$,.0f}"
                       "<br>%{customdata[0]:,} accounts<br>mean P(churn) %{customdata[1]:.1%}"
                       "<extra></extra>"),
        customdata=seg[["accounts", "churn_p"]].to_numpy()))
    figs.update_layout(**T.plotly_layout(
        height=360, showlegend=False,
        xaxis=dict(title="Lifetime value at risk", gridcolor=T.GRID, linecolor=T.AXIS,
                   tickfont=dict(color=T.INK_MUTED, size=12),
                   title_font=dict(color=T.INK_MUTED, size=12)),
        yaxis=dict(title="", autorange="reversed", linecolor=T.AXIS,
                   tickfont=dict(color=T.INK, size=12))))
    figs.update_xaxes(range=[0, seg["clv_at_risk"].max() * 1.2])
    st.plotly_chart(figs, use_container_width=True, config=T.PLOTLY_CONFIG)

    with st.expander("Show as table"):
        st.dataframe(
            seg.rename(columns={
                "rfm_segment": "Segment", "accounts": "Accounts",
                "churn_p": "Mean P(churn)", "mrr": "MRR", "clv_at_risk": "CLV at risk"})
            .style.format({"Mean P(churn)": "{:.1%}", "MRR": "${:,.0f}",
                           "CLV at risk": "${:,.0f}"}),
            use_container_width=True, hide_index=True)

# ==========================================================================
# 2. ACCOUNTS
# ==========================================================================
elif page == "Accounts":
    # The heading has to follow the band filter — otherwise selecting "Low"
    # would leave the page announcing "High-risk accounts" above 8,358 safe
    # ones. Streamlit renders top to bottom, so reserve the slot and fill it
    # once the filter has been read.
    title_slot = st.empty()
    # NOTE: st.caption renders markdown, and markdown here treats $...$ as LaTeX.
    # Unescaped, "$29 account above a $600 one" renders as italic math garbage.
    st.caption("Ranked by lifetime value at risk — probability alone would put "
               r"a \$29 account above a \$600 one.")

    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.4])
    # Opens on the whole book: an empty box means "no band filter", matching
    # the Segment control beside it. Narrowing to Critical/High is one click.
    bands = f1.multiselect("Risk band", T.RISK_ORDER,
                           placeholder="All risk bands")
    title_slot.title(accounts_heading(bands))
    segs = f2.multiselect("Segment", sorted(scored.rfm_segment.unique()))
    min_mrr = f3.number_input("Min MRR ($)", 0, 5000, 0, step=25)
    search = f4.text_input("Find account ID", placeholder="CUST-000123")

    d = scored.copy()
    if bands:
        d = d[d.risk_band.isin(bands)]
    if segs:
        d = d[d.rfm_segment.isin(segs)]
    d = d[d.mrr >= min_mrr]
    if search:
        d = d[d.customer_id.str.contains(search.strip(), case=False, na=False)]

    st.markdown(f"**{len(d):,}** accounts · **{T.money(d['clv_at_risk'].sum())}** lifetime value at risk")

    table = (d.nlargest(300, "clv_at_risk")[
        ["customer_id", "risk_band", "churn_probability", "plan", "contract_type",
         "tenure_months", "mrr", "clv", "clv_at_risk", "rfm_segment"]]
        .rename(columns={
            "customer_id": "Account", "risk_band": "Band", "churn_probability": "P(churn)",
            "plan": "Plan", "contract_type": "Contract", "tenure_months": "Tenure (m)",
            "mrr": "MRR", "clv": "CLV", "clv_at_risk": "CLV at risk",
            "rfm_segment": "Segment"}))
    st.dataframe(
        table.style.format({"P(churn)": "{:.1%}", "Tenure (m)": "{:,.0f}",
                            "MRR": "${:,.0f}", "CLV": "${:,.0f}",
                            "CLV at risk": "${:,.0f}"})
        .background_gradient(subset=["P(churn)"], cmap=T.TABLE_CMAP),
        use_container_width=True, hide_index=True, height=420)

    st.divider()
    st.subheader("Account detail")
    options = d.nlargest(300, "clv_at_risk")["customer_id"].tolist()
    if not options:
        st.info("No accounts match the current filters.")
    else:
        cid = st.selectbox("Account", options)
        row = scored[scored.customer_id == cid].iloc[0]

        a, b, c, e = st.columns(4)
        a.markdown(tile("Churn probability", f"{row['churn_probability']:.1%}",
                        f"band: {row['risk_band']}",
                        accent=T.RISK_RAMP[row["risk_band"]]), unsafe_allow_html=True)
        b.markdown(tile("Monthly revenue", T.money(row["mrr"]),
                        f"{row['plan']} · {row['contract_type']}"), unsafe_allow_html=True)
        c.markdown(tile("Lifetime value", T.money(row["clv"]),
                        f"{int(row['tenure_months'])} months tenure"), unsafe_allow_html=True)
        e.markdown(tile("Value at risk", T.money(row["clv_at_risk"]),
                        "P(churn) × CLV"), unsafe_allow_html=True)

        st.write("")
        dl, dr = st.columns([1.1, 1])
        with dl:
            st.markdown("##### Why this account is at risk")
            dd = drivers[drivers.customer_id == cid].sort_values("rank")
            if dd.empty:
                st.info("No SHAP attributions stored for this account.")
            else:
                figd = go.Figure(go.Bar(
                    x=dd["shap_contribution"], y=dd["driver_label"], orientation="h",
                    marker=dict(color=T.SEQUENTIAL, line=dict(color=T.SURFACE, width=2)),
                    hovertemplate="<b>%{y}</b><br>SHAP +%{x:.4f}<extra></extra>"))
                figd.update_layout(**T.plotly_layout(
                    height=260, showlegend=False,
                    xaxis=dict(title="Contribution to churn risk (SHAP)", gridcolor=T.GRID,
                               linecolor=T.AXIS, tickfont=dict(color=T.INK_MUTED, size=12),
                               title_font=dict(color=T.INK_MUTED, size=12)),
                    yaxis=dict(title="", autorange="reversed", linecolor=T.AXIS,
                               tickfont=dict(color=T.INK, size=12))))
                st.plotly_chart(figd, use_container_width=True, config=T.PLOTLY_CONFIG)
        with dr:
            st.markdown("##### Recommended action")
            if recs is None:
                st.info("Run `python scripts/run_pipeline.py --only recommend` to generate retention plays.")
            else:
                r = recs[recs.customer_id == cid]
                if r.empty:
                    st.info("No play matched this account's drivers.")
                else:
                    r = r.iloc[0]
                    st.markdown(f"### {r['play_label']}")
                    st.markdown(f"Addresses: *{r['matched_drivers']}*")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Cost", T.money(r["cost"]))
                    m2.metric("Expected value saved", T.money(r["expected_value_saved"]))
                    m3.metric("Expected ROI", f"{r['expected_roi']:.1f}×")
                    st.caption(
                        f"Assumes a **{r['assumed_relative_uplift']:.0%}** relative reduction "
                        f"in churn probability. Funded in current budget: "
                        f"**{'yes' if r['funded'] else 'no'}**."
                    )

# ==========================================================================
# 3. DRIVERS
# ==========================================================================
elif page == "Drivers":
    st.title("Why accounts churn")
    st.caption("Mean |SHAP| attribution across the book, grouped into driver "
               "families the retention playbook can act on.")

    if families is None:
        st.warning("SHAP artefacts missing. Run `python scripts/run_pipeline.py --only explain`.")
        st.stop()

    fam = families.sort_values("mean_abs_shap", ascending=False)
    figf = go.Figure(go.Bar(
        x=fam["share"], y=fam["label"], orientation="h",
        marker=dict(color=T.SEQUENTIAL, line=dict(color=T.SURFACE, width=2)),
        text=[f"{v:.1%}" for v in fam["share"]], textposition="outside",
        textfont=dict(color=T.INK, size=12),
        hovertemplate="<b>%{y}</b><br>share of total attribution %{x:.1%}<extra></extra>"))
    figf.update_layout(**T.plotly_layout(
        height=430, showlegend=False,
        xaxis=dict(title="Share of total SHAP attribution", tickformat=".0%",
                   gridcolor=T.GRID, linecolor=T.AXIS,
                   tickfont=dict(color=T.INK_MUTED, size=12),
                   title_font=dict(color=T.INK_MUTED, size=12)),
        yaxis=dict(title="", autorange="reversed", linecolor=T.AXIS,
                   tickfont=dict(color=T.INK, size=12))))
    figf.update_xaxes(range=[0, fam["share"].max() * 1.18])
    st.markdown(
        "<div class='ct-hint'>Hover for exact attribution share · toolbar to zoom or "
        "download · pick a driver below to see the accounts it leads on</div>",
        unsafe_allow_html=True)
    st.plotly_chart(figf, use_container_width=True, config=T.PLOTLY_CONFIG)

    fam_choice = st.selectbox(
        "Inspect a driver", ["—"] + fam["label"].tolist(), key="fam_drill",
        help="Lists the highest-value accounts where this is the #1 churn driver")
    if fam_choice and fam_choice != "—":
        led = drivers[(drivers.driver_label == fam_choice) & (drivers["rank"] == 1)]
        joined = (scored.merge(led[["customer_id", "shap_contribution"]],
                               on="customer_id", how="inner")
                  .nlargest(12, "clv_at_risk"))
        st.markdown(
            f"**{fam_choice}** leads for **{len(led):,}** accounts · "
            f"{T.money(joined.clv_at_risk.sum())} value at risk in the top 12 shown")
        if recs is not None and not led.empty:
            plays = (recs[recs.customer_id.isin(led.customer_id)]["play_label"]
                     .value_counts().head(3))
            if not plays.empty:
                st.caption("Plays most often matched here: "
                           + " · ".join(f"{k} ({v:,})" for k, v in plays.items()))
        if joined.empty:
            st.info("No accounts have this as their leading driver.")
        else:
            st.dataframe(
                joined[["customer_id", "risk_band", "churn_probability", "mrr",
                        "clv_at_risk", "shap_contribution"]]
                .rename(columns={"customer_id": "Account", "risk_band": "Band",
                                 "churn_probability": "P(churn)", "mrr": "MRR",
                                 "clv_at_risk": "CLV at risk",
                                 "shap_contribution": "Driver SHAP"})
                .style.format({"P(churn)": "{:.1%}", "MRR": "${:,.0f}",
                               "CLV at risk": "${:,.0f}", "Driver SHAP": "{:.4f}"}),
                use_container_width=True, hide_index=True, height=300)

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top individual features")
        top_n = st.slider("How many features", 5, 30, 15, key="feat_n")
        g = gimp.head(top_n).sort_values("mean_abs_shap")
        figg = go.Figure(go.Bar(
            x=g["mean_abs_shap"], y=g["feature"], orientation="h",
            marker=dict(color=T.SEQUENTIAL, line=dict(color=T.SURFACE, width=2)),
            hovertemplate="<b>%{y}</b><br>mean |SHAP| %{x:.4f}<extra></extra>"))
        figg.update_layout(**T.plotly_layout(
            height=max(300, 22 * top_n + 110), showlegend=False,
            xaxis=dict(title="mean |SHAP|", gridcolor=T.GRID, linecolor=T.AXIS,
                       tickfont=dict(color=T.INK_MUTED, size=11),
                       title_font=dict(color=T.INK_MUTED, size=12)),
            yaxis=dict(title="", linecolor=T.AXIS, tickfont=dict(color=T.INK, size=11))))
        st.plotly_chart(figg, use_container_width=True, config=T.PLOTLY_CONFIG)
    with c2:
        st.subheader("How often each driver leads")
        lead = (drivers[drivers["rank"] == 1]["driver_label"]
                .value_counts(normalize=True).reset_index())
        lead.columns = ["driver", "share"]
        figl = go.Figure(go.Bar(
            x=lead["share"], y=lead["driver"], orientation="h",
            marker=dict(color=T.SEQUENTIAL, line=dict(color=T.SURFACE, width=2)),
            text=[f"{v:.0%}" for v in lead["share"]], textposition="outside",
            textfont=dict(color=T.INK, size=12),
            hovertemplate="<b>%{y}</b><br>top driver for %{x:.1%} of accounts<extra></extra>"))
        figl.update_layout(**T.plotly_layout(
            height=460, showlegend=False,
            xaxis=dict(title="Share of accounts where this is the #1 driver",
                       tickformat=".0%", gridcolor=T.GRID, linecolor=T.AXIS,
                       tickfont=dict(color=T.INK_MUTED, size=11),
                       title_font=dict(color=T.INK_MUTED, size=12)),
            yaxis=dict(title="", autorange="reversed", linecolor=T.AXIS,
                       tickfont=dict(color=T.INK, size=11))))
        figl.update_xaxes(range=[0, lead["share"].max() * 1.2])
        st.plotly_chart(figl, use_container_width=True, config=T.PLOTLY_CONFIG)

    with st.expander("Show driver families as a table"):
        st.dataframe(
            fam[["label", "mean_abs_shap", "share"]]
            .rename(columns={"label": "Driver family", "mean_abs_shap": "Mean |SHAP|",
                             "share": "Share"})
            .style.format({"Mean |SHAP|": "{:.4f}", "Share": "{:.1%}"}),
            use_container_width=True, hide_index=True)

# ==========================================================================
# 4. RETENTION PLANNER
# ==========================================================================
elif page == "Retention planner":
    st.title("Retention planner")
    st.markdown(
        f"<div class='ct-note'><b>{DISCLAIMER}</b></div>", unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns([2, 1])
    budget = c1.slider("Campaign budget ($)", 10_000, 500_000,
                       int(cfg.retention["campaign"]["default_budget"]), step=10_000)
    min_roi = c2.number_input("Minimum expected ROI", 0.0, 10.0, 1.0, step=0.5)

    @st.cache_data(show_spinner="Optimising allocation…")
    def optimise(budget: float, min_roi: float):
        rec = RetentionRecommender(cfg)
        cand = rec.candidate_table(scored, drivers)
        best = rec.best_play_per_customer(cand)
        alloc = rec.allocate_budget(best, budget=budget, min_roi=min_roi)
        return alloc, rec.campaign_summary(alloc, budget=budget)

    alloc, camp = optimise(float(budget), float(min_roi))

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(tile("Accounts funded", f"{camp['targeted_customers']:,}",
                     f"of {camp['total_customers_considered']:,} with a matched play"),
                unsafe_allow_html=True)
    k2.markdown(tile("Spend", T.money(camp["spend"]),
                     f"{camp['budget_utilisation']:.0%} of budget"), unsafe_allow_html=True)
    k3.markdown(tile("Expected value saved", T.money(camp["expected_value_saved"]),
                     "simulated, margin-adjusted", accent=T.RISK_RAMP["Medium"]),
                unsafe_allow_html=True)
    k4.markdown(tile("Expected ROI", f"{camp['expected_roi']:.2f}×",
                     f"≈{camp['expected_customers_saved']:.0f} accounts retained"),
                unsafe_allow_html=True)

    st.write("")
    bp = pd.DataFrame(camp["by_play"])
    if bp.empty:
        st.warning("No plays clear the ROI floor at this budget.")
    else:
        left, right = st.columns([1.25, 1])
        with left:
            st.subheader("Where the budget goes")
            bp = bp.sort_values("expected_value_saved", ascending=True)
            figb = go.Figure()
            figb.add_trace(go.Bar(
                x=bp["spend"], y=bp["play_label"], orientation="h", name="Spend",
                marker=dict(color=T.SERIES_2[1], line=dict(color=T.SURFACE, width=2)),
                hovertemplate="<b>%{y}</b><br>Spend %{x:$,.0f}<extra></extra>"))
            figb.add_trace(go.Bar(
                x=bp["expected_value_saved"], y=bp["play_label"], orientation="h",
                name="Expected value saved",
                marker=dict(color=T.SERIES_2[0], line=dict(color=T.SURFACE, width=2)),
                hovertemplate="<b>%{y}</b><br>Saved %{x:$,.0f}<extra></extra>"))
            figb.update_layout(**T.plotly_layout(
                height=400, barmode="group", bargap=0.28, bargroupgap=0.08,
                xaxis=dict(title="Dollars (simulated)", gridcolor=T.GRID, linecolor=T.AXIS,
                           tickfont=dict(color=T.INK_MUTED, size=12),
                           title_font=dict(color=T.INK_MUTED, size=12)),
                yaxis=dict(title="", linecolor=T.AXIS,
                           tickfont=dict(color=T.INK, size=12))))
            st.plotly_chart(figb, use_container_width=True, config=T.PLOTLY_CONFIG)
        with right:
            st.subheader("Efficiency by play")
            bp2 = bp.sort_values("avg_roi", ascending=True)
            figr = go.Figure(go.Bar(
                x=bp2["avg_roi"], y=bp2["play_label"], orientation="h",
                marker=dict(color=T.SEQUENTIAL, line=dict(color=T.SURFACE, width=2)),
                text=[f"{v:.1f}×" for v in bp2["avg_roi"]], textposition="outside",
                textfont=dict(color=T.INK, size=12),
                hovertemplate="<b>%{y}</b><br>mean ROI %{x:.2f}×<extra></extra>"))
            figr.update_layout(**T.plotly_layout(
                height=400, showlegend=False,
                xaxis=dict(title="Mean expected ROI (×)", gridcolor=T.GRID, linecolor=T.AXIS,
                           tickfont=dict(color=T.INK_MUTED, size=12),
                           title_font=dict(color=T.INK_MUTED, size=12)),
                yaxis=dict(title="", linecolor=T.AXIS, tickfont=dict(color=T.INK, size=12))))
            figr.update_xaxes(range=[0, bp2["avg_roi"].max() * 1.25])
            st.plotly_chart(figr, use_container_width=True, config=T.PLOTLY_CONFIG)

        st.dataframe(
            bp.sort_values("expected_value_saved", ascending=False)[
                ["play_label", "customers", "spend", "expected_value_saved",
                 "expected_customers_saved", "avg_roi"]]
            .rename(columns={"play_label": "Play", "customers": "Accounts", "spend": "Spend",
                             "expected_value_saved": "Expected value saved",
                             "expected_customers_saved": "Accounts retained (exp.)",
                             "avg_roi": "Mean ROI"})
            .style.format({"Spend": "${:,.0f}", "Expected value saved": "${:,.0f}",
                           "Accounts retained (exp.)": "{:.1f}", "Mean ROI": "{:.2f}×"}),
            use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Turning assumptions into evidence")
    mde = st.slider("Minimum detectable relative reduction in churn", 0.05, 0.50, 0.20, 0.05)
    ed = experiment_design(scored, cfg, mde=mde)
    e1, e2, e3 = st.columns(3)
    e1.metric("Required per arm", f"{ed['required_customers_per_arm']:,}")
    e2.metric("Available high-risk accounts", f"{ed['available_high_risk_customers']:,}")
    e3.metric("Feasible now?", "Yes" if ed["feasible"] else "No")
    st.caption(ed["note"])
    if not ed["feasible"]:
        st.markdown(
            f"<div class='ct-note'>At a {mde:.0%} MDE this test needs "
            f"<b>{ed['required_total']:,}</b> accounts but only "
            f"<b>{ed['available_high_risk_customers']:,}</b> are available. Either accept a "
            f"larger minimum detectable effect, widen the eligible population, or run the "
            f"test across two churn horizons.</div>", unsafe_allow_html=True)

    st.divider()
    st.subheader("Funded target list")
    funded = alloc[alloc.funded].nlargest(200, "expected_value_saved")[
        ["customer_id", "risk_band", "churn_probability", "mrr", "play_label",
         "matched_drivers", "cost", "expected_value_saved", "expected_roi"]]
    st.dataframe(
        funded.rename(columns={
            "customer_id": "Account", "risk_band": "Band", "churn_probability": "P(churn)",
            "mrr": "MRR", "play_label": "Play", "matched_drivers": "Addresses",
            "cost": "Cost", "expected_value_saved": "Expected saved",
            "expected_roi": "ROI"})
        .style.format({"P(churn)": "{:.1%}", "MRR": "${:,.0f}", "Cost": "${:,.0f}",
                       "Expected saved": "${:,.0f}", "ROI": "{:.1f}×"}),
        use_container_width=True, hide_index=True, height=380)
    st.download_button(
        "Download funded target list (CSV)",
        alloc[alloc.funded].to_csv(index=False).encode(),
        file_name=f"churntrack_targets_{budget}.csv", mime="text/csv")

# ==========================================================================
# 5. MODEL
# ==========================================================================
else:
    st.title("Model performance")
    st.caption("Held-out test split. At an imbalanced base rate, PR-AUC and "
               "lift are the honest metrics — ROC-AUC flatters everything.")

    if comparison is None:
        st.warning("Model comparison missing. Run `python scripts/run_pipeline.py --only train`.")
        st.stop()

    comp = comparison.copy()
    best = comp.loc[comp["pr_auc"].idxmax(), "model"]
    base_rate = float(scored["churned"].mean())

    c1, c2, c3, c4 = st.columns(4)
    br = comp[comp.model == best].iloc[0]
    c1.markdown(tile("Best model", best.replace("_", " ").title(),
                     "selected by PR-AUC", accent=T.ACCENT), unsafe_allow_html=True)
    c2.markdown(tile("ROC-AUC", f"{br['roc_auc']:.3f}", "ranking quality"), unsafe_allow_html=True)
    c3.markdown(tile("PR-AUC", f"{br['pr_auc']:.3f}",
                     f"{br['pr_auc'] / base_rate:.1f}× the {base_rate:.1%} base rate"),
                unsafe_allow_html=True)
    c4.markdown(tile("Lift @ top 10%", f"{br['lift@10%']:.1f}×",
                     f"captures {br['recall@10%']:.0%} of churners"), unsafe_allow_html=True)

    st.write("")
    # Small multiples, one panel per metric. Four grouped series would need four
    # distinguishable hues; this palette is a single hue family and measurably
    # supports only two (3 same-hue steps fail the normal-vision floor at
    # ΔE 13.6 < 15). Faceting is the correct answer when the palette runs out.
    metrics = ["roc_auc", "pr_auc", "f1", "recall@10%"]
    labels = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1", "recall@10%": "Recall @10%"}
    model_names = comp["model"].str.replace("_", " ").str.title().tolist()

    figm = make_subplots(
        rows=1, cols=4, subplot_titles=[labels[m] for m in metrics],
        horizontal_spacing=0.055, shared_yaxes=True)
    for i, m in enumerate(metrics, start=1):
        figm.add_trace(
            go.Bar(x=model_names, y=comp[m], showlegend=False,
                   marker=dict(color=T.ACCENT, line=dict(color=T.SURFACE, width=2)),
                   text=[f"{v:.3f}" for v in comp[m]], textposition="outside",
                   textfont=dict(color=T.INK, size=11),
                   hovertemplate=f"<b>%{{x}}</b><br>{labels[m]} %{{y:.4f}}<extra></extra>"),
            row=1, col=i)
    figm.update_layout(**T.plotly_layout(height=380, bargap=0.35, showlegend=False))
    figm.update_yaxes(range=[0, 1.0], gridcolor=T.GRID, linecolor=T.AXIS,
                      tickfont=dict(color=T.INK_MUTED, size=11))
    figm.update_xaxes(linecolor=T.AXIS, tickfont=dict(color=T.INK, size=11), tickangle=-18)
    for ann in figm.layout.annotations:
        ann.font = dict(size=12, color=T.INK_MUTED, family=T.FONT)
    st.plotly_chart(figm, use_container_width=True, config=T.PLOTLY_CONFIG)
    st.markdown(
        "<div class='ct-hint'>Four panels rather than four coloured series — this palette "
        "is one hue family and supports two distinguishable series, not four.</div>",
        unsafe_allow_html=True)

    st.dataframe(
        comp.rename(columns={"model": "Model"}).style.format(
            {c: "{:.4f}" for c in comp.columns if c != "model"}),
        use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Gain curve — how much of the churn you catch by contacting the top N%")
    if test_preds is None:
        st.warning("Held-out predictions missing. Re-run `python scripts/run_pipeline.py --only train`.")
        st.stop()
    # Drawn from the HELD-OUT test split only. Using the full scored book would
    # include training rows, which a Random Forest ranks almost perfectly — the
    # curve would shoot to 100% and mean nothing.
    prob_col = f"prob_{best}"
    d = (test_preds.sort_values(prob_col, ascending=False).reset_index(drop=True))
    d["cum_churn"] = d["churned"].cumsum() / max(d["churned"].sum(), 1)
    d["pct_contacted"] = (d.index + 1) / len(d)
    step = max(1, len(d) // 300)
    dd = d.iloc[::step]
    figg = go.Figure()
    figg.add_trace(go.Scatter(
        x=dd["pct_contacted"], y=dd["cum_churn"], mode="lines", name="ChurnTrack model",
        line=dict(color=T.ACCENT, width=2),
        hovertemplate="Contact top %{x:.0%}<br>catch %{y:.0%} of churners<extra></extra>"))
    figg.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random targeting",
        line=dict(color=T.AXIS, width=2, dash="dash"),
        hovertemplate="Random: %{y:.0%}<extra></extra>"))
    figg.update_layout(**T.plotly_layout(
        height=420, hovermode="x unified",
        xaxis=dict(title="Share of book contacted", tickformat=".0%", gridcolor=T.GRID,
                   showspikes=True, spikemode="across", spikethickness=1,
                   spikedash="dot", spikecolor=T.AXIS,
                   linecolor=T.AXIS, tickfont=dict(color=T.INK_MUTED, size=12),
                   title_font=dict(color=T.INK_MUTED, size=12)),
        yaxis=dict(title="Share of churners captured", tickformat=".0%", gridcolor=T.GRID,
                   linecolor=T.AXIS, tickfont=dict(color=T.INK_MUTED, size=12),
                   title_font=dict(color=T.INK_MUTED, size=12))))
    st.plotly_chart(figg, use_container_width=True, config=T.PLOTLY_CONFIG)
    st.caption(
        f"Held-out test split ({len(d):,} accounts the model never saw in training). "
        f"Contacting the riskiest 10% reaches **{br['recall@10%']:.0%}** of the accounts that "
        f"actually churn — {br['lift@10%']:.1f}× better than contacting 10% at random."
    )
