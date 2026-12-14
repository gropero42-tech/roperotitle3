"""
Flood Risk and Outage Dashboard - Bunawan, Agusan del Sur
Run:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

st.set_page_config(
    page_title="Flood Risk and Outage Dashboard - Bunawan",
    page_icon="🌧️",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "bunawan_sample_data.csv"
RISK_ORDER = ["Low", "Moderate", "High"]
RISK_COLORS = {"Low": "#2e9e5b", "Moderate": "#f0a202", "High": "#d62828"}
FEATURES = [
    "rain_mm",
    "rain_3d_mm",
    "rain_7d_mm",
    "month",
    "flood_susceptibility",
    "elevation_m",
    "dist_river_km",
]
MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
SEASON_BY_MONTH = {
    11: "Amihan (Nov-Mar)", 12: "Amihan (Nov-Mar)", 1: "Amihan (Nov-Mar)",
    2: "Amihan (Nov-Mar)", 3: "Amihan (Nov-Mar)",
    4: "Dry/hot (Apr-May)", 5: "Dry/hot (Apr-May)",
    6: "Habagat/rainy (Jun-Oct)", 7: "Habagat/rainy (Jun-Oct)",
    8: "Habagat/rainy (Jun-Oct)", 9: "Habagat/rainy (Jun-Oct)",
    10: "Habagat/rainy (Jun-Oct)",
}
READINESS = {
    "Low": (
        "Level 1 - Normal monitoring",
        "Routine monitoring of rainfall advisories. No special crew deployment needed.",
        "success",
    ),
    "Moderate": (
        "Level 2 - Alert",
        "Inspect flood-prone feeders, check materials and vehicles, and keep crews on call.",
        "warning",
    ),
    "High": (
        "Level 3 - Pre-emptive crew standby",
        "Place line crews on standby, pre-position materials, prepare scheduled "
        "de-energization of flooded areas, and send advisories to members.",
        "error",
    ),
}


# --------------------------------------------------------------------------
# Data and models
# --------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["season"] = df["month"].map(SEASON_BY_MONTH)
    df["risk_class"] = pd.Categorical(df["risk_class"], RISK_ORDER, ordered=True)
    df["outage_cause"] = df["outage_cause"].fillna("No outage")
    return df


@st.cache_resource
def train_models(_df: pd.DataFrame):
    """Time-based split: train on earlier years, test on the last two years."""
    last_year = int(_df["year"].max())
    train = _df[_df["year"] <= last_year - 2]
    test = _df[_df["year"] > last_year - 2]
    X_tr, y_tr = train[FEATURES], train["risk_class"].astype(str)
    X_te, y_te = test[FEATURES], test["risk_class"].astype(str)

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }
    rows, cms = [], {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        p, r, f1, _ = precision_recall_fscore_support(
            y_te, pred, labels=RISK_ORDER, average="macro", zero_division=0
        )
        _, rec_cls, _, _ = precision_recall_fscore_support(
            y_te, pred, labels=RISK_ORDER, zero_division=0
        )
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_te, pred),
                "Macro precision": p,
                "Macro recall": r,
                "Macro F1": f1,
                "High-risk recall": rec_cls[RISK_ORDER.index("High")],
            }
        )
        cms[name] = confusion_matrix(y_te, pred, labels=RISK_ORDER)

    metrics = pd.DataFrame(rows).round(3)
    importance = (
        pd.Series(models["Random Forest"].feature_importances_, index=FEATURES)
        .sort_values()
        .rename("importance")
    )
    tree_rules = export_text(models["Decision Tree"], feature_names=FEATURES)
    split_info = {
        "train_years": f"{int(train['year'].min())}-{int(train['year'].max())}",
        "test_years": f"{int(test['year'].min())}-{int(test['year'].max())}",
        "n_train": len(train),
        "n_test": len(test),
    }
    return models, metrics, cms, importance, tree_rules, split_info


df = load_data()
models, metrics, cms, importance, tree_rules, split_info = train_models(df)

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("Flood Risk and Outage Dashboard, Bunawan, Agusan del Sur")
st.info(
    "**Demo data.** The bundled CSV (`data/bunawan_sample_data.csv`) is a synthetic "
    "sample generated for this prototype. It is not real PAGASA, MDRRMO, or ASELCO "
    "data, so the charts and model scores are not actual findings. Replace the CSV "
    "with real, permitted data that uses the same columns."
)

# --------------------------------------------------------------------------
# Left panel: filters
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    min_d, max_d = df["date"].min().date(), df["date"].max().date()
    date_range = st.date_input(
        "Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d
    )
    barangays = st.multiselect(
        "Barangay", sorted(df["barangay"].unique()), default=[]
    )
    feeders = st.multiselect("Feeder", sorted(df["feeder"].unique()), default=[])
    risk_sel = st.multiselect("Risk class", RISK_ORDER, default=RISK_ORDER)
    seasons = st.multiselect("Season", sorted(df["season"].unique()), default=[])
    months = st.multiselect("Month", MONTH_NAMES, default=[])
    causes = st.multiselect(
        "Outage cause", sorted(df["outage_cause"].unique()), default=[]
    )
    st.caption("Leave a filter empty to include everything.")

    # ----------------------------------------------------------------------
    # Left panel: risk lookup
    # ----------------------------------------------------------------------
    st.divider()
    st.header("Risk lookup")
    rain_today = st.number_input("Today's rainfall (mm)", 0.0, 500.0, 40.0, 1.0)
    rain_3d_in = st.number_input("3-day total rainfall (mm)", 0.0, 800.0, 90.0, 1.0)
    with st.expander("More inputs"):
        rain_7d_in = st.number_input("7-day total rainfall (mm)", 0.0, 1200.0, 140.0, 1.0)
        lk_barangay = st.selectbox("Barangay", sorted(df["barangay"].unique()))
        lk_month = st.selectbox(
            "Month", MONTH_NAMES, index=pd.Timestamp.today().month - 1
        )
    lk_model_name = st.selectbox(
        "Model", list(models.keys()), index=list(models.keys()).index("Random Forest")
    )
    if st.button("Predict", type="primary"):
        r3 = max(rain_3d_in, rain_today)
        r7 = max(rain_7d_in, r3)
        info = df[df["barangay"] == lk_barangay].iloc[0]
        row = pd.DataFrame(
            [
                {
                    "rain_mm": rain_today,
                    "rain_3d_mm": r3,
                    "rain_7d_mm": r7,
                    "month": MONTH_NAMES.index(lk_month) + 1,
                    "flood_susceptibility": info["flood_susceptibility"],
                    "elevation_m": info["elevation_m"],
                    "dist_river_km": info["dist_river_km"],
                }
            ]
        )[FEATURES]
        model = models[lk_model_name]
        pred = model.predict(row)[0]
        proba = dict(zip(model.classes_, model.predict_proba(row)[0]))
        st.session_state["lookup"] = {
            "risk": pred,
            "proba": proba,
            "barangay": lk_barangay,
            "model": lk_model_name,
        }

    if "lookup" in st.session_state:
        res = st.session_state["lookup"]
        level = {"Low": st.success, "Moderate": st.warning, "High": st.error}[res["risk"]]
        level(f"Predicted flood risk: **{res['risk']}**")
        st.caption(
            f"{res['barangay']}, {res['model']}. Probabilities: "
            + ", ".join(f"{k} {res['proba'].get(k, 0):.0%}" for k in RISK_ORDER)
        )

# --------------------------------------------------------------------------
# Apply filters
# --------------------------------------------------------------------------
f = df.copy()
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    f = f[
        (f["date"] >= pd.Timestamp(date_range[0]))
        & (f["date"] <= pd.Timestamp(date_range[1]))
    ]
if barangays:
    f = f[f["barangay"].isin(barangays)]
if feeders:
    f = f[f["feeder"].isin(feeders)]
if risk_sel:
    f = f[f["risk_class"].isin(risk_sel)]
if seasons:
    f = f[f["season"].isin(seasons)]
if months:
    f = f[f["month"].isin([MONTH_NAMES.index(m) + 1 for m in months])]
if causes:
    f = f[f["outage_cause"].isin(causes)]

if f.empty:
    st.warning("No records match the current filters. Please widen your selection.")
    st.stop()

# --------------------------------------------------------------------------
# Top row: KPI cards
# --------------------------------------------------------------------------
total_days = f["date"].nunique()
high_day_flag = f.assign(h=(f["risk_class"] == "High")).groupby("date")["h"].max()
risk_days = f[f["risk_class"].isin(["Moderate", "High"])]["date"].nunique()
outage_events = int(f["outage_count"].sum())
avg_restore_hr = f["outage_minutes"].sum() / max(outage_events, 1) / 60
customers = int(f["customers_affected"].sum())
high_share = high_day_flag.mean() * 100

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Flood-risk days (Moderate + High)", f"{risk_days:,}")
k2.metric("Outage events", f"{outage_events:,}")
k3.metric("Avg restoration (hours)", f"{avg_restore_hr:.1f}")
k4.metric("Customers affected", f"{customers:,}")
k5.metric("Share of High-risk days", f"{high_share:.1f}%")

# --------------------------------------------------------------------------
# Middle row: map (left) and monthly rainfall vs outages (right)
# --------------------------------------------------------------------------
mid_l, mid_r = st.columns(2)

with mid_l:
    st.subheader("Flood risk by barangay")
    g = (
        f.groupby(["barangay", "feeder", "lat", "lon"], observed=True)
        .agg(
            days=("date", "size"),
            high_days=("risk_class", lambda s: int((s == "High").sum())),
            outages=("outage_count", "sum"),
        )
        .reset_index()
    )
    g["High-risk day share (%)"] = (g["high_days"] / g["days"] * 100).round(2)
    g["marker_size"] = g["outages"].clip(lower=1)
    map_kwargs = dict(
        lat="lat",
        lon="lon",
        color="High-risk day share (%)",
        size="marker_size",
        size_max=35,
        hover_name="barangay",
        hover_data={
            "feeder": True,
            "outages": True,
            "High-risk day share (%)": True,
            "lat": False,
            "lon": False,
            "marker_size": False,
        },
        color_continuous_scale="YlOrRd",
        zoom=10.3,
        center={"lat": float(g["lat"].mean()), "lon": float(g["lon"].mean())},
        height=400,
    )
    if hasattr(px, "scatter_map"):
        fig_map = px.scatter_map(g, map_style="carto-positron", **map_kwargs)
    else:
        fig_map = px.scatter_mapbox(g, mapbox_style="carto-positron", **map_kwargs)
    fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig_map)
    st.caption("Color = share of High-risk days. Marker size = number of outage events.")

with mid_r:
    st.subheader("Monthly rainfall vs outage count")
    daily = f.groupby("date").agg(
        rain=("rain_mm", "mean"), outages=("outage_count", "sum")
    )
    monthly = daily.resample("MS").agg({"rain": "sum", "outages": "sum"})
    fig_line = make_subplots(specs=[[{"secondary_y": True}]])
    fig_line.add_trace(
        go.Scatter(
            x=monthly.index, y=monthly["rain"], name="Rainfall (mm)",
            line=dict(color="#1f77b4"),
        ),
        secondary_y=False,
    )
    fig_line.add_trace(
        go.Scatter(
            x=monthly.index, y=monthly["outages"], name="Outage events",
            line=dict(color="#d62828"),
        ),
        secondary_y=True,
    )
    fig_line.update_yaxes(title_text="Rainfall (mm)", secondary_y=False)
    fig_line.update_yaxes(title_text="Outage events", secondary_y=True)
    fig_line.update_layout(
        height=400, margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_line)

# --------------------------------------------------------------------------
# Lower row: outages by risk class (left) and High-risk heatmap (right)
# --------------------------------------------------------------------------
low_l, low_r = st.columns(2)

with low_l:
    st.subheader("Outages by risk class")
    by_risk = (
        f.groupby("risk_class", observed=True)
        .agg(outages=("outage_count", "sum"), minutes=("outage_minutes", "sum"))
        .reindex(RISK_ORDER)
        .fillna(0)
    )
    by_risk["mean_hours"] = by_risk["minutes"] / by_risk["outages"].replace(0, np.nan) / 60
    fig_bar = make_subplots(specs=[[{"secondary_y": True}]])
    fig_bar.add_trace(
        go.Bar(
            x=by_risk.index.astype(str), y=by_risk["outages"], name="Outage events",
            marker_color=[RISK_COLORS[r] for r in by_risk.index],
        ),
        secondary_y=False,
    )
    fig_bar.add_trace(
        go.Scatter(
            x=by_risk.index.astype(str), y=by_risk["mean_hours"],
            name="Mean restoration (hours)", mode="lines+markers",
            line=dict(color="#222"),
        ),
        secondary_y=True,
    )
    fig_bar.update_yaxes(title_text="Outage events", secondary_y=False)
    fig_bar.update_yaxes(title_text="Mean restoration (hours)", secondary_y=True)
    fig_bar.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_bar)

with low_r:
    st.subheader("High-risk days by month and year")
    hd = high_day_flag[high_day_flag].index.to_frame(index=False)
    hd["month"] = hd["date"].dt.month
    hd["year"] = hd["date"].dt.year
    years = sorted(f["year"].unique())
    pivot = (
        hd.groupby(["month", "year"]).size().unstack(fill_value=0)
        .reindex(index=range(1, 13), columns=years, fill_value=0)
    )
    pivot.index = MONTH_NAMES
    fig_heat = px.imshow(
        pivot, text_auto=True, color_continuous_scale="OrRd", aspect="auto",
        labels=dict(x="Year", y="Month", color="High-risk days"),
    )
    fig_heat.update_xaxes(type="category")
    fig_heat.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_heat)

# --------------------------------------------------------------------------
# Model panel
# --------------------------------------------------------------------------
st.divider()
st.header("Model panel")
st.caption(
    f"Time-based split: trained on {split_info['train_years']} "
    f"({split_info['n_train']:,} records), tested on {split_info['test_years']} "
    f"({split_info['n_test']:,} records). Metrics come from the demo data."
)
m1, m2 = st.columns(2)
with m1:
    st.subheader("Metrics table")
    st.dataframe(metrics.set_index("Model"))
    cm_model = st.selectbox("Confusion matrix for", list(cms.keys()), index=2)
    cm = cms[cm_model]
    fig_cm = px.imshow(
        cm, x=RISK_ORDER, y=RISK_ORDER, text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    fig_cm.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_cm)
with m2:
    st.subheader("Feature importance (Random Forest)")
    fig_imp = px.bar(importance, x="importance", y=importance.index, orientation="h")
    fig_imp.update_layout(
        height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="", showlegend=False
    )
    st.plotly_chart(fig_imp)
    st.subheader("Decision tree rules")
    st.code(tree_rules, language="text")

# --------------------------------------------------------------------------
# Recommended actions panel
# --------------------------------------------------------------------------
st.divider()
st.header("Recommended actions")
a1, a2 = st.columns([1, 2])
with a1:
    st.subheader("Crew readiness level")
    if "lookup" in st.session_state:
        risk = st.session_state["lookup"]["risk"]
        title, advice, kind = READINESS[risk]
        getattr(st, kind)(f"**{title}**")
        st.write(advice)
        st.caption(
            f"Based on the last prediction ({st.session_state['lookup']['barangay']}, "
            f"{risk} risk). Rule-based suggestion only. Follow official PAGASA and "
            "NDRRMC advisories."
        )
    else:
        st.write("Use **Risk lookup** in the left panel and press **Predict** to see the readiness level.")

with a2:
    st.subheader("Priority barangays and feeders")
    pr = (
        f.groupby(["barangay", "feeder"], observed=True)
        .agg(
            high_days=("risk_class", lambda s: int((s == "High").sum())),
            outage_events=("outage_count", "sum"),
            minutes=("outage_minutes", "sum"),
            customers=("customers_affected", "sum"),
        )
        .reset_index()
    )
    pr["avg_restoration_hr"] = (pr["minutes"] / pr["outage_events"].replace(0, np.nan) / 60).round(1)
    pr = pr.sort_values(["high_days", "outage_events"], ascending=False).reset_index(drop=True)
    pr.insert(0, "priority", range(1, len(pr) + 1))
    pr = pr.drop(columns="minutes").rename(
        columns={
            "barangay": "Barangay",
            "feeder": "Feeder",
            "high_days": "High-risk days",
            "outage_events": "Outage events",
            "customers": "Customers affected",
            "avg_restoration_hr": "Avg restoration (hr)",
            "priority": "Priority",
        }
    )
    st.dataframe(pr.head(10).set_index("Priority"))
    st.caption("Ranked by High-risk days, then outage events (within the current filters).")

# --------------------------------------------------------------------------
# Footer: report download
# --------------------------------------------------------------------------
st.divider()


def build_pdf() -> bytes | None:
    try:
        from fpdf import FPDF
    except ImportError:
        return None

    def clean(text: str) -> str:
        return str(text).encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, clean("Flood Risk and Outage Report - Bunawan, Agusan del Sur"),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, clean("DEMO DATA: generated from the bundled synthetic sample, not actual findings."),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    period = f"{f['date'].min().date()} to {f['date'].max().date()}"
    lines = [
        f"Period: {period}",
        f"Flood-risk days (Moderate + High): {risk_days:,}",
        f"Outage events: {outage_events:,}",
        f"Average restoration: {avg_restore_hr:.1f} hours",
        f"Customers affected: {customers:,}",
        f"Share of High-risk days: {high_share:.1f}%",
    ]
    for line in lines:
        pdf.multi_cell(0, 6, clean(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.multi_cell(0, 7, "Priority barangays and feeders", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for _, r in pr.head(10).iterrows():
        pdf.multi_cell(
            0, 5,
            clean(
                f"{r['Priority']}. {r['Barangay']} ({r['Feeder']}): "
                f"{r['High-risk days']} High-risk days, {r['Outage events']} outage events, "
                f"{r['Customers affected']} customers affected"
            ),
            new_x="LMARGIN", new_y="NEXT",
        )
    if "lookup" in st.session_state:
        res = st.session_state["lookup"]
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 7, "Latest risk lookup", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(
            0, 6,
            clean(f"{res['barangay']}: predicted {res['risk']} risk ({res['model']}). "
                  f"{READINESS[res['risk']][0]}."),
            new_x="LMARGIN", new_y="NEXT",
        )
    return bytes(pdf.output())


st.subheader("Download report")
d1, d2, _ = st.columns([1, 1, 3])
with d1:
    st.download_button(
        "Download CSV",
        data=pr.to_csv(index=False).encode("utf-8"),
        file_name="flood_outage_priority_report.csv",
        mime="text/csv",
    )
with d2:
    pdf_bytes = build_pdf()
    if pdf_bytes:
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name="flood_outage_report.pdf",
            mime="application/pdf",
        )
    else:
        st.caption("Install `fpdf2` to enable PDF export.")
