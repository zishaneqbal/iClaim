"""Management dashboard: KPIs, modern interactive charts and the claims table."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / "app"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import importlib
import pandas as pd
import streamlit as st

from components import charts, ui
from components.ui import CFG, metric_row, page_setup, section_header, svg_icon, synthetic_notice
from src import analytics

try:
    importlib.reload(analytics)
    importlib.reload(charts)
    importlib.reload(ui)
except Exception:
    pass
from src.utils import format_inr

page_setup("Operations Dashboard", ":material/dashboard:", current_page="Dashboard")

section_header("Management Dashboard", "Portfolio severity, claims mix, and cost analytics", icon="dashboard", first=True)

claims = analytics.load_claims(CFG)
if claims.empty:
    st.info("No claims yet. Generate sample data with: python -m src.analytics --generate")
    st.stop()

if (claims["data_source"] == "synthetic").any():
    synthetic_notice()

filter_svg = svg_icon("filter", size=18, color="var(--accent-cyan)")
with st.container(border=True):
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.75rem;">
          <div style="display:flex; align-items:center; gap:0.5rem;">
            <span style="color:var(--accent-cyan); display:inline-grid; place-items:center;">{filter_svg}</span>
            <h3 style="margin:0; font-size:1.05rem; font-weight:700;">Claim Filters</h3>
          </div>
          <span style="font-size:0.8rem; color:var(--muted);">Date, vehicle, or damage profile</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    f1, f2, f3, f4, f5 = st.columns(5, gap="small")
    dmin, dmax = claims["claim_date"].min().date(), claims["claim_date"].max().date()
    date_range = f1.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    vehicles = f2.multiselect("Vehicle type", sorted(claims["vehicle_type"].dropna().unique()))
    classes = f3.multiselect("Damage type", sorted(claims["damage_class"].dropna().unique()))
    severities = f4.multiselect("Severity", analytics.SEVERITY_ORDER)
    sources = f5.multiselect("Data source", sorted(claims["data_source"].dropna().unique()))

df = claims.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df = df[(df["claim_date"] >= start) & (df["claim_date"] <= end)]
if vehicles:
    df = df[df["vehicle_type"].isin(vehicles)]
if classes:
    df = df[df["damage_class"].isin(classes)]
if severities:
    df = df[df["severity"].isin(severities)]
if sources:
    df = df[df["data_source"].isin(sources)]

if df.empty:
    st.warning("No claims match the selected filters.")
    st.stop()

activity_svg = svg_icon("activity", size=14, color="var(--accent-cyan)")
st.markdown(
    f"""
    <div style="background:var(--glass-card); border:1px solid var(--glass-border); border-top-color:var(--glass-border-top); border-radius:14px; padding:0.65rem 1.1rem; margin:1rem 0; display:flex; align-items:center; justify-content:space-between; box-shadow:var(--glass-shadow);">
      <span style="font-size:0.85rem; color:var(--muted); display:inline-flex; align-items:center; gap:0.5rem;">
        <span style="color:var(--accent-cyan); display:inline-grid; place-items:center;">{activity_svg}</span>
        Showing <strong>{len(df):,}</strong> of <strong>{len(claims):,}</strong> claims
      </span>
      <span class="badge card-pill" style="background:var(--glass-nested-bg); color:var(--accent-cyan); border:1px solid var(--glass-border); border-top-color:var(--glass-border-top); font-size:0.72rem;">
        Filtered
      </span>
    </div>
    """,
    unsafe_allow_html=True,
)

section_header("Key performance indicators", "Portfolio metrics for selected cohort", icon="activity")
k = analytics.compute_kpis(df)
metric_row(
    [
        {"label": "Total claims", "value": f"{k['total_claims']:,}", "sub": "Filtered claims", "color": "#D4943A", "icon": "clipboard"},
        {"label": "Severe claims", "value": f"{k['pct_severe']}%", "sub": "Cohort share", "color": "#f43f5e", "icon": "alert"},
        {"label": "Avg. confidence", "value": f"{k['avg_confidence']:.0%}", "sub": "Mean confidence", "color": "#10b981", "icon": "target"},
        {"label": "Manual review", "value": f"{k['manual_review']:,}", "sub": "Low-confidence", "color": "#f59e0b", "icon": "search"},
        {"label": "Est. exposure", "value": format_inr(k["est_exposure_mid"]), "sub": "Midpoint INR", "color": "#14B8A6", "icon": "currency"},
    ]
)

if k["above_range"]:
    st.warning(f"Audit Flag: {k['above_range']} claim(s) exceed the indicative repair range.")

section_header("Analytics charts", "Interactive distributions and trends", icon="chart")

tab_overview, tab_costs, tab_timeline, tab_hierarchy = st.tabs([
    "Overview & Vehicle Mix",
    "Cost & Exposure Ranges",
    "Intake Velocity & Timeline",
    "Portfolio Hierarchy (Sunburst)",
])

with tab_overview:
    r1a, r1b = st.columns(2, gap="medium")
    with r1a:
        with st.container(border=True, height="stretch"):
            st.plotly_chart(
                charts.damage_frequency_chart(analytics.damage_frequency(df)),
                width="stretch",
            )
    with r1b:
        with st.container(border=True, height="stretch"):
            st.plotly_chart(
                charts.severity_chart(analytics.severity_distribution(df)),
                width="stretch",
            )

    r2a, r2b = st.columns(2, gap="medium")
    with r2a:
        with st.container(border=True, height="stretch"):
            st.plotly_chart(
                charts.vehicle_mix_chart(analytics.vehicle_distribution(df)),
                width="stretch",
            )
    with r2b:
        with st.container(border=True, height="stretch"):
            st.plotly_chart(
                charts.priority_chart(analytics.priority_breakdown(df)),
                width="stretch",
            )

with tab_costs:
    with st.container(border=True):
        st.plotly_chart(
            charts.cost_range_chart(analytics.cost_summary(df)),
            width="stretch",
        )
    st.caption("Floating bars depict the indicative repair-cost span from average low to high estimate across damage classes and severity levels.")

with tab_timeline:
    with st.container(border=True):
        st.plotly_chart(
            charts.timeline_trend_chart(analytics.timeline_trends(df)),
            width="stretch",
        )
    st.caption("Blue filled curve indicates weekly claim intake volume (left axis); amber dotted line traces total weekly indicative financial exposure in INR (right axis).")

with tab_hierarchy:
    with st.container(border=True):
        st.plotly_chart(
            charts.damage_sunburst_chart(df),
            width="stretch",
        )
    st.caption("Click any segment (Vehicle Type -> Damage Class -> Severity) to drill down interactively. Click the center circle to zoom back out.")

section_header("Claims register", "Filtered claim-level tabular records", icon="clipboard")
table = df.sort_values("claim_date", ascending=False).copy()
table["claim_date"] = table["claim_date"].dt.date
st.dataframe(table, width="stretch", hide_index=True)

st.download_button(
    "Download Filtered Claims Register (CSV)",
    icon=":material/download:",
    data=table.to_csv(index=False).encode("utf-8"),
    file_name="claims_filtered.csv",
    mime="text/csv",
    use_container_width=False,
)

with st.expander("View Raw Numerical Data for Charts", expanded=False):
    t_c1, t_c2, t_c3 = st.columns(3)
    with t_c1:
        st.write("**Damage Frequency Distribution**")
        st.dataframe(analytics.damage_frequency(df), hide_index=True, width="stretch")
    with t_c2:
        st.write("**Severity Level Breakdown**")
        st.dataframe(analytics.severity_distribution(df), hide_index=True, width="stretch")
    with t_c3:
        st.write("**Vehicle Segment Breakdown**")
        st.dataframe(analytics.vehicle_distribution(df), hide_index=True, width="stretch")
    st.write("**Indicative Cost Summary (INR)**")
    st.dataframe(analytics.cost_summary(df), hide_index=True, width="stretch")
