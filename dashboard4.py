import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from io import BytesIO

st.set_page_config(page_title="DCA Dashboard", layout="wide")
st.title("📊 Decline Curve Analysis (DCA) Dashboard")

# ─────────────────────────────────────────
# Session state
# ─────────────────────────────────────────
for k, v in {
    "combined_df":      pd.DataFrame(),   # accumulates ALL downloaded results
    "downloaded_wells": [],               # tracks which wells are already in combined
    "dl_count":         0,                # file-name counter
    "start_slider":     0,                # slider sync
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────
@st.cache_data
def load_file(file):
    return pd.read_csv(file) if file.name.endswith(".csv") else pd.read_excel(file)

@st.cache_data
def clean_data(df, date_col, rate_col):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[rate_col] = pd.to_numeric(df[rate_col], errors="coerce")
    return df.dropna(subset=[date_col, rate_col])

def rmse(a, b):
    return np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))

def exponential(qi, Di, t):   return qi * np.exp(-Di * t)
def hyperbolic(qi, Di, b, t): return qi / ((1 + b * Di * t) ** (1 / b))
def harmonic(qi, Di, t):      return qi / (1 + Di * t)

def make_dl_name(count):
    if count == 0:   return "DCA.xlsx"
    if count == 1:   return "DCA_updated.xlsx"
    return f"DCA_updated_{count}.xlsx"

def to_excel_bytes(df):
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        df.to_excel(w, index=False)
    return out.getvalue()

# ─────────────────────────────────────────
# File upload
# ─────────────────────────────────────────
file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
if file is None:
    st.stop()

df = load_file(file)
st.subheader("🔍 Data Preview")
st.dataframe(df.head())

# ─────────────────────────────────────────
# Sidebar — columns & well
# ─────────────────────────────────────────
sb = st.sidebar
sb.header("⚙️ Column Selection")
well_col = sb.selectbox("Well ID Column", df.columns)
date_col = sb.selectbox("Date Column",    df.columns)
rate_col = sb.selectbox("Rate Column",    df.columns)

df = clean_data(df, date_col, rate_col)

sb.header("🛢️ Well Selection")
selected_well = sb.selectbox("Select Well", df[well_col].dropna().unique())

filtered = df[df[well_col] == selected_well].sort_values(date_col).reset_index(drop=True)
n      = len(filtered)
actual = filtered[rate_col].values
dates  = filtered[date_col]

# Reset slider when well changes
if "last_well" not in st.session_state or st.session_state.last_well != selected_well:
    st.session_state.start_slider  = 0
    st.session_state.last_well     = selected_well

# ─────────────────────────────────────────
# Sidebar — DCA Start Point (3 modes)
# ─────────────────────────────────────────
sb.header("📍 DCA Start Point")
start_mode = sb.radio("Mode:", ["Slider + Peak Finder", "Exact Date Picker", "Manual Input"],
                      horizontal=False)

peak_idx = int(np.argmax(actual))

if start_mode == "Slider + Peak Finder":

    # Jump-to-peak button (must set session state BEFORE slider renders)
    if sb.button("📈 Jump to Peak Rate"):
        st.session_state.start_slider = peak_idx

    start_idx = sb.slider(
        "Drag to select start index",
        min_value=0, max_value=n - 2,
        key="start_slider",
    )

    # Nearby-points mini table so user can see exactly where they are
    lo = max(0, start_idx - 2)
    hi = min(n, start_idx + 3)
    nearby = filtered[[date_col, rate_col]].iloc[lo:hi].copy()
    nearby[date_col] = nearby[date_col].dt.strftime("%Y-%m-%d")
    nearby.index = range(lo, hi)
    nearby.index.name = "idx"
    sb.caption("📋 Points around current selection:")
    sb.dataframe(nearby, use_container_width=True)

elif start_mode == "Exact Date Picker":
    # Show every actual date as a selectable option → 100% precise
    date_labels  = dates.dt.strftime("%Y-%m-%d").tolist()
    picked_label = sb.selectbox("Pick exact date", date_labels,
                                index=st.session_state.start_slider)
    start_idx = date_labels.index(picked_label)
    st.session_state.start_slider = start_idx

else:  # Manual Input
    manual_date_str = sb.text_input("Date (YYYY-MM-DD)", value=str(dates.iloc[0].date()))
    try:
        manual_ts = pd.Timestamp(manual_date_str)
        start_idx = int((dates - manual_ts).abs().argmin())
        st.session_state.start_slider = start_idx
    except Exception:
        sb.error("Invalid date — use YYYY-MM-DD")
        start_idx = 0

sb.info(f"**Date:** {dates.iloc[start_idx].date()}  \n"
        f"**Actual rate:** {actual[start_idx]:.1f}  \n"
        f"**Peak is at:** {dates.iloc[peak_idx].date()} ({actual[peak_idx]:.1f})")

# ─────────────────────────────────────────
# Sidebar — DCA parameters
# ─────────────────────────────────────────
sb.header("📉 DCA Parameters")
qi = sb.number_input("Initial Rate (qi)", value=round(float(actual[start_idx]), 2))
Di = sb.slider("Decline Rate (Di)",    0.001, 0.2, 0.02)
b  = sb.slider("Decline Exponent (b)", 0.01,  1.0, 0.5)

sb.header("📌 Show Models")
show_exp = sb.checkbox("Exponential", True)
show_hyp = sb.checkbox("Hyperbolic",  True)
show_har = sb.checkbox("Harmonic",    True)

# ─────────────────────────────────────────
# Compute curves
# ─────────────────────────────────────────
t_rel = np.arange(n) - start_idx
mask  = t_rel >= 0
t_pos = np.where(mask, t_rel, 0)

exp_c = exponential(qi, Di, t_pos)
hyp_c = hyperbolic(qi, Di, b, t_pos)
har_c = harmonic(qi, Di, t_pos)

# ─────────────────────────────────────────
# Plot
# ─────────────────────────────────────────
st.subheader(f"📈 Well: {selected_well}")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=dates, y=actual, mode="lines+markers", name="Actual",
    line=dict(color="#1f77b4", width=3), marker=dict(size=5, opacity=0.6),
    hovertemplate="<b>Actual</b> %{x|%Y-%m-%d}: %{y:.1f}<extra></extra>",
))

d2 = dates[mask]
if show_exp: fig.add_trace(go.Scatter(x=d2, y=exp_c[mask], mode="lines", name="Exponential", line=dict(color="orange",    width=2, dash="dash")))
if show_hyp: fig.add_trace(go.Scatter(x=d2, y=hyp_c[mask], mode="lines", name="Hyperbolic",  line=dict(color="limegreen", width=2, dash="dash")))
if show_har: fig.add_trace(go.Scatter(x=d2, y=har_c[mask], mode="lines", name="Harmonic",    line=dict(color="red",       width=2, dash="dash")))

# Peak marker
fig.add_trace(go.Scatter(
    x=[dates.iloc[peak_idx]], y=[actual[peak_idx]],
    mode="markers+text", name="Peak",
    marker=dict(size=13, color="white", symbol="triangle-up",
                line=dict(color="gray", width=1)),
    text=[f"  Peak {actual[peak_idx]:.0f}"],
    textposition="top right", textfont=dict(color="white", size=11),
    showlegend=True,
))

# DCA start line
y_min, y_max = float(np.nanmin(actual)), float(np.nanmax(actual))
fig.add_trace(go.Scatter(
    x=[dates.iloc[start_idx], dates.iloc[start_idx]], y=[y_min, y_max],
    mode="lines+text", name="DCA Start",
    line=dict(color="yellow", width=2, dash="dot"),
    text=["", f" qi={qi:.0f}"],
    textposition="top right", textfont=dict(color="yellow", size=12),
))
fig.add_trace(go.Scatter(
    x=[dates.iloc[start_idx]], y=[qi],
    mode="markers+text", name="Start ★",
    marker=dict(size=14, color="yellow", symbol="star"),
    text=[f"  {dates.iloc[start_idx].strftime('%b %Y')} | {qi:.0f}"],
    textposition="middle right", textfont=dict(color="yellow", size=11),
))

fig.update_layout(
    xaxis_title="Date", yaxis_title="Production Rate",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=530, template="plotly_dark", hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# RMSE
# ─────────────────────────────────────────
st.subheader("📊 Model Performance (RMSE)")
results = []
seg = actual[mask]
if show_exp: results.append(("Exponential", rmse(seg, exp_c[mask])))
if show_hyp: results.append(("Hyperbolic",  rmse(seg, hyp_c[mask])))
if show_har: results.append(("Harmonic",    rmse(seg, har_c[mask])))

best_model = None
if results:
    mdf = pd.DataFrame(results, columns=["Model", "RMSE"])
    st.dataframe(mdf)
    best_model = mdf.loc[mdf.RMSE.idxmin(), "Model"]
    st.success(f"🏆 Best Fit: {best_model}")

# ─────────────────────────────────────────
# Build stacked output — Type only filled where DCA is not NaN
# ─────────────────────────────────────────
base_cols = filtered[[well_col, date_col, rate_col]].copy()

def build_stacked(name, curve):
    row = base_cols.copy()
    row["DCA"]  = np.where(mask, np.round(curve, 4), np.nan)
    row["Type"] = np.where(mask, name, "")        # ← blank where DCA is blank
    return row

curves_map = {}
if show_exp: curves_map["Exponential"] = exp_c
if show_hyp: curves_map["Hyperbolic"]  = hyp_c
if show_har: curves_map["Harmonic"]    = har_c

# ─────────────────────────────────────────
# Download section
# ─────────────────────────────────────────
st.subheader("⬇️ Download DCA Data")

if not curves_map:
    st.warning("Select at least one model above.")
    st.stop()

# Step 1: Choose which curve to download
curve_options = list(curves_map.keys())
chosen_curve  = st.radio("**Step 1 — Select curve to download:**",
                          curve_options, horizontal=True)

chosen_df = build_stacked(chosen_curve, curves_map[chosen_curve])

# Step 2: Individual or Combined
st.markdown("**Step 2 — Download mode:**")

already_in_combined = selected_well in st.session_state.downloaded_wells

if already_in_combined:
    st.warning(
        f"⚠️ **{selected_well}** is already in your combined file. "
        f"You can only download it individually this time."
    )
    dl_mode = "Individual"
elif st.session_state.combined_df.empty:
    dl_mode = "Individual"   # nothing combined yet, only individual makes sense
    st.info("💡 This will be your first download. Future wells can be combined with it.")
else:
    already_list = ", ".join(st.session_state.downloaded_wells)
    dl_mode = st.radio(
        f"Combined includes: **{already_list}**",
        ["Individual", "Add to combined file"],
        horizontal=True,
    )

# Step 3: Preview & download button
with st.expander("Preview data to be downloaded"):
    st.dataframe(chosen_df.head(20))

fname = make_dl_name(st.session_state.dl_count)

if dl_mode == "Individual":
    dl_data  = chosen_df
    btn_text = f"⬇️ Download {selected_well} — {chosen_curve}  ({fname})"
else:
    dl_data  = pd.concat([st.session_state.combined_df, chosen_df], ignore_index=True)
    btn_text = (f"⬇️ Download Combined "
                f"({', '.join(st.session_state.downloaded_wells + [selected_well])})  ({fname})")

if st.download_button(btn_text, data=to_excel_bytes(dl_data), file_name=fname):
    # Update combined store and counter
    if dl_mode != "Individual":
        st.session_state.combined_df = dl_data.copy()

    # Track this well in combined list (regardless of mode, so future knows)
    if selected_well not in st.session_state.downloaded_wells:
        st.session_state.combined_df = pd.concat(
            [st.session_state.combined_df, chosen_df], ignore_index=True
        ) if not st.session_state.combined_df.empty else chosen_df.copy()
        st.session_state.downloaded_wells.append(selected_well)

    st.session_state.dl_count += 1

# Status bar
if st.session_state.downloaded_wells:
    st.caption(
        f"📁 Combined history: **{', '.join(st.session_state.downloaded_wells)}**  |  "
        f"Next filename: **{make_dl_name(st.session_state.dl_count)}**"
    )

if st.button("🗑️ Reset all download history"):
    st.session_state.combined_df      = pd.DataFrame()
    st.session_state.downloaded_wells = []
    st.session_state.dl_count         = 0
    st.rerun()