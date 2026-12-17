from pathlib import Path
import html
from streamlit.components.v1 import html as component_html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

st.set_page_config(page_title="DistillSense", page_icon="🧪", layout="wide", initial_sidebar_state="collapsed")
DATA_DIR = Path(__file__).parent / "batch_distillation_dataset"
OPS = ["OP10", "OP17", "OP18", "OP22", "OP29", "OP31"]
SENSORS = "FT703 FT704 FYI702 PDI701 PDI702 PY23 T703 T705 T709 T711 T712".split()
SENSOR_NAMES = dict(zip(SENSORS, [
    "Flow in top product stream", "Flow in reflux stream", "Cooling-water flow signal",
    "Pressure difference along column", "Pressure difference associated with V002",
    "Pressure in top vessel G001", "Liquid temperature in reboiler V001",
    "Temperature at top of C003", "Temperature below C001",
    "Temperature between C001 and C002", "Temperature between C002 and C003",
]))
def sensor_label(sensor):
    return f"{sensor} — {SENSOR_NAMES.get(sensor, sensor)}"

BLUE, RED, INK, MUTED = "#299bd6", "#f43f65", "#171c45", "#64748b"
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html,body,[class*=css],.stApp {font-family:'Inter',sans-serif}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none!important}
.stApp {background:#f7f8fe;color:#171c45}
.block-container {max-width:1570px;padding-top:1.25rem;padding-bottom:2rem}
[data-testid="stSidebar"] {background:linear-gradient(160deg,#151a43 0%,#22205b 65%,#43209b 100%);border:0}
[data-testid="stSidebar"] * {color:#f5f4ff!important}
[data-testid="stSidebar"] .block-container {padding-top:2rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label {font-size:1rem}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 8px;border-radius:9px}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:rgba(148,111,255,.35)}
/* Keep dark sidebar labels, but make the select input readable. */
[data-testid="stSidebar"] [data-baseweb="select"] {background:#fff!important;border-radius:9px!important}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#172554!important;-webkit-text-fill-color:#172554!important}
[data-testid="stSidebar"] [data-baseweb="select"] svg {fill:#172554!important;color:#172554!important}
[role="listbox"] {background:#fff!important}
[role="option"], [role="option"] * {color:#172554!important;-webkit-text-fill-color:#172554!important}
/* Streamlit versions with baseweb combobox input */
[data-testid="stSidebar"] [role="combobox"],
[data-testid="stSidebar"] [role="combobox"] * {color:#172554!important;-webkit-text-fill-color:#172554!important}
[data-testid="stSidebar"] hr {border-color:rgba(255,255,255,.16)}
h1,h2,h3 {color:#171c45!important;letter-spacing:-.035em}
.hero {padding:21px 27px;border-radius:18px;background:linear-gradient(110deg,#171c4a,#5030c0);color:white;margin:0 0 17px;box-shadow:0 10px 25px rgba(34,25,103,.13)}
.hero h1 {color:white!important;font-size:2rem;margin:3px 0 6px}
.hero p {color:#e4e4ff;margin:0;font-size:.93rem}
.kicker {color:#9ee8ff;font-weight:800;font-size:.68rem;letter-spacing:.15em}
.note {color:#64748b;font-size:.9rem;margin-bottom:14px}
[data-testid="stMetric"] {background:white;border:1px solid #e4e5f2;border-radius:15px;padding:12px 16px;box-shadow:0 5px 18px rgba(31,29,88,.055);min-height:110px}
[data-testid="stMetricLabel"] {color:#65718e}
[data-testid="stMetricValue"] {color:#161d48;font-weight:800}
div.stButton>button {border-radius:10px;min-height:40px;font-weight:650;border:1px solid #d9dcf1}
div.stButton>button[kind="primary"] {background:#6b34d6;border-color:#6b34d6}
[data-testid="stPlotlyChart"] {background:white;border:1px solid #e3e4f3;border-radius:16px;overflow:hidden;box-shadow:0 5px 18px rgba(31,29,88,.045)}
.callout {padding:13px 17px;border:1px solid #e0dcff;border-left:4px solid #7b43e8;background:#f2efff;border-radius:12px;margin:8px 0 14px}
.step {background:white;border:1px solid #e3e4f3;padding:16px 18px;border-radius:14px;margin-bottom:12px}
.smallcap {color:#6557a5;font-size:.82rem;letter-spacing:.04em;text-transform:uppercase;font-weight:800}
.panel-title {font-weight:800;font-size:1.13rem;color:#171c45;margin:2px 0 3px}
.panel-caption {font-size:.84rem;color:#65718e;margin-bottom:10px}
</style>""",unsafe_allow_html=True)
@st.cache_data(show_spinner=False)
def measurements(op, kind):
    folder = DATA_DIR / op / "measurements"
    pattern = "train_normal*.csv" if kind == "Normal" else "test_anormal*.csv"
    frames = []
    for file in sorted(folder.glob(pattern)):
        frame = pd.read_csv(file)
        if "Time" not in frame.columns:
            continue
        frame["Time"] = pd.to_datetime(frame["Time"], errors="coerce")
        frame = frame.dropna(subset=["Time"]).copy()
        if frame.empty:
            continue
        frame["Experiment"] = file.name
        # Elapsed time based on recording order, including midnight rollovers.
        clock = frame["Time"].dt.hour * 3600 + frame["Time"].dt.minute * 60 + frame["Time"].dt.second
        rollovers = (clock.diff().fillna(0) < -43200).cumsum()
        frame["Elapsed Minutes"] = (clock + 86400 * rollovers - clock.iloc[0]) / 60
        frame = frame[[c for c in ["Time", "Experiment", "Elapsed Minutes"] + SENSORS if c in frame]].copy()
        for col in frame.columns.difference(["Time", "Experiment", "Elapsed Minutes"]):
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

@st.cache_data(show_spinner=False)
def annotations_for(op):
    rows = []
    for file in sorted((DATA_DIR / op / "annotations").glob("*.yaml")):
        with file.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        for item in data.get("anomalies", []):
            mode = item.get("PerturbationMode") or {}
            effect = ((mode.get("hasLocalEffect") or {}).get("LocalEffect") or {})
            sensor = ((effect.get("madeBySensor") or {}).get("Sensor") or {}).get("id")
            rows.append({"ID": item.get("id"), "Start": item.get("hasBeginning"),
                         "End": item.get("hasEnd"), "Category": item.get("hasCategory", ""),
                         "Perturbation": item.get("Perturbation", ""), "Affected Sensor": sensor,
                         "Local Effect": effect.get("label", ""),
                         "Recovery Action": item.get("hasRecoveryAction", ""), "Source File": file.name})
    return pd.DataFrame(rows, columns=["ID", "Start", "End", "Category", "Perturbation", "Affected Sensor", "Local Effect", "Recovery Action", "Source File"])

def sensors_of(frame):
    return [c for c in SENSORS if c in frame and pd.api.types.is_numeric_dtype(frame[c])]

def clock_seconds(value):
    try:
        stamp = pd.to_datetime(str(value))
        if pd.isna(stamp):
            return None
        return stamp.hour * 3600 + stamp.minute * 60 + stamp.second
    except (TypeError, ValueError):
        return None

def event_windows(events, frame):
    windows = set()
    for _, row in events.iterrows():
        source = str(row["Source File"]).replace(".yaml", ".csv")
        match = frame[frame["Experiment"] == source] if not frame.empty else frame
        if match.empty:
            continue
        origin = clock_seconds(match["Time"].iloc[0])
        starts = row["Start"] if isinstance(row["Start"], list) else [row["Start"]]
        ends = row["End"] if isinstance(row["End"], list) else [row["End"]]
        for s, e in zip(starts, ends):
            x, y = clock_seconds(s), clock_seconds(e)
            if x is None or y is None:
                continue
            x, y = (x-origin)/60, (y-origin)/60
            if x < -720: x += 1440
            if y < -720: y += 1440
            # Reject reversed or out-of-recording annotations rather than invent times.
            if y < x or y < 0 or x > match["Elapsed Minutes"].max():
                continue
            windows.add((max(0,x), min(y,match["Elapsed Minutes"].max()),source))
    return sorted(windows)

def robust_scale(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return 1.0
    q1, q3 = s.quantile([.25, .75])
    return max(float((q3 - q1) / 1.349), float(s.std()) * .15, 1e-5)

def response_profile(normal, anomalous, sensors, windows):
    def score(frame, sensor, start, end):
        if frame.empty or sensor not in frame:
            return np.nan
        t = frame["Elapsed Minutes"]
        if t.min() > start or t.max() < end:
            return np.nan
        pre = frame.loc[(t >= max(0, start-10)) & (t < start), sensor].dropna()
        during = frame.loc[(t >= start) & (t <= end), sensor].dropna()
        if len(pre) < 5 or len(during) < 5:
            return np.nan
        baseline = float(pre.median())
        scale = max(robust_scale(pre), abs(baseline)*.001, .001)
        return min(abs(float(during.median())-baseline)/scale, 25.0)

    rows = []
    for sensor in sensors:
        paired = []
        event_scores = []
        for start, end, source in windows:
            frame = anomalous[anomalous["Experiment"] == source]
            a = score(frame, sensor, start, end)
            n = score(normal, sensor, start, end)
            if np.isfinite(a):
                event_scores.append(a)
            if np.isfinite(a) and np.isfinite(n):
                paired.append((n, a))
        rows.append({"Sensor": sensor,
                     "Normal": np.median([p[0] for p in paired]) if paired else np.nan,
                     "Anomalous": np.median([p[1] for p in paired]) if paired else np.nan,
                     "Event Response": np.median(event_scores) if event_scores else np.nan,
                     "Paired intervals": len(paired)})
    return pd.DataFrame(rows)

def impact_ranking(profile, annotated_sensor=None):
    """Readable ranked lollipop chart; values are observed, not simulated."""
    # Use one scoring method for the entire chart; never mix the two scales.
    comparable = profile.dropna(subset=["Event Response"])
    if comparable.empty:
        return None, comparable
    if (comparable["Paired intervals"] == profile.attrs.get("interval_count", 1)).all():
        d = comparable.copy()
        d["Impact"] = (d["Anomalous"] - d["Normal"]).clip(lower=0)
        method = "Normal comparison"
        axis_title = "Excess anomalous response (scaled units)"
    else:
        d = comparable.copy()
        d["Impact"] = d["Event Response"]
        method = "Event-based response"
        axis_title = "Change from pre-event baseline (scaled units)"
    d["Method"] = method
    d = d.sort_values("Impact", ascending=False)
    # Show every sensor, with a fixed dedicated row per sensor.
    fig=go.Figure()
    labels=d["Sensor"].astype(str).tolist()
    n=len(labels)
    maxval=max(1.0,float(d["Impact"].max())*1.15)
    for idx,(_,r) in enumerate(d.iterrows()):
        value=float(r["Impact"])
        col="#f43f65" if idx<3 and value>0 else ("#9252ed" if value>0 else "#b7b6e7")
        fig.add_trace(go.Scatter(x=[0,value],y=[idx,idx],mode="lines",line=dict(color=col,width=4),opacity=.55,showlegend=False,hoverinfo="skip", customdata=[[r["Sensor"]],[r["Sensor"]]]))
        fig.add_trace(go.Scatter(x=[value],y=[idx],mode="markers+text",marker=dict(color=col,size=12 if idx<3 else 9,line=dict(color="white",width=1)),text=[f" {value:.2f}"],textposition="middle right",textfont=dict(size=14,color="#171c45"),showlegend=False,
            customdata=[[r["Sensor"]]],hovertemplate="<b>%{customdata[0]}</b><br>Response score: %{x:.2f}<extra></extra>"))
    fig.update_layout(height=450,margin=dict(l=66,r=54,t=20,b=50),paper_bgcolor="white",plot_bgcolor="white",font=dict(family="Inter",color="#171c45",size=14),
        xaxis=dict(title=axis_title,range=[0,maxval],showgrid=True,gridcolor="#edf0fa",zeroline=False),
        yaxis=dict(tickmode="array",tickvals=list(range(n)),ticktext=labels,range=[n-.5,-.5],showgrid=False,zeroline=False),hovermode="closest",clickmode="event+select")
    return fig,d

def detail_figure(normal, anomalous, sensor, events, kind):
    fig = go.Figure()
    series = [("Normal", normal, BLUE), ("Anomalous", anomalous, RED)]
    if kind != "Both":
        series = [s for s in series if s[0] == kind]
    for label, frame, color in series:
        if frame.empty or sensor not in frame:
            continue
        for idx, (_, group) in enumerate(frame.groupby("Experiment", sort=False)):
            fig.add_trace(go.Scatter(x=group["Elapsed Minutes"], y=group[sensor], mode="lines",
                name=label, legendgroup=label, showlegend=idx == 0,
                line=dict(color=color, width=2.2), opacity=.92))
    if kind in ("Anomalous", "Both") and events:
        for a, b, _ in events:
                fig.add_vrect(x0=a,x1=b,fillcolor="rgba(228,75,89,.13)",line_width=0)
    fig.update_layout(height=450, margin=dict(l=75,r=18,t=45,b=55), hovermode="x unified",
        xaxis_title="Minutes since recording start", yaxis_title=f"{sensor} · {SENSOR_NAMES.get(sensor, sensor)} (recorded units)",
        paper_bgcolor="white",plot_bgcolor="white", font=dict(color=INK,size=14),
        legend=dict(orientation="h",y=1.12,x=0), xaxis=dict(showgrid=True,gridcolor="#eef2f7"),
        yaxis=dict(showgrid=True,gridcolor="#eef2f7"),
        xaxis_range=[0,max(1,max((float(f["Elapsed Minutes"].max()) for _,f,_ in series if not f.empty),default=1))])
    return fig


PROCESS_SVG = r"""
<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,Arial,sans-serif;color:#172554;background:transparent}
.shell{width:100%;max-width:1150px;margin:0 auto;border:1px solid #dfe5ff;border-radius:22px;background:radial-gradient(ellipse at 70% 10%,#edf0ff,#fff 60%);padding:14px 20px 12px;overflow:hidden}
svg{width:100%;height:auto;display:block}.pipe{fill:none;stroke-width:12;stroke-linecap:round;stroke-linejoin:round}.flow{fill:none;stroke-width:4;stroke-linecap:round;stroke-dasharray:5 19;animation:move 1.25s linear infinite}.reverse{animation-direction:reverse}
@keyframes move{to{stroke-dashoffset:-48}}@keyframes bubble{0%{transform:translateY(0);opacity:.1}30%{opacity:.9}100%{transform:translateY(-95px);opacity:0}}@keyframes glow{50%{opacity:.45}}.bubble{animation:bubble 3s ease-in infinite;transform-box:fill-box}.bubble:nth-child(even){animation-delay:1.4s}.heat{animation:glow 1.8s ease-in-out infinite}.tag{font-weight:800;font-size:19px}.small{font-size:15px}.call{fill:#fff;stroke:#dbe5ff;stroke-width:2}.foot{display:flex;align-items:center;justify-content:center;gap:6px;flex-wrap:wrap;background:#f7f6ff;border:1px solid #e1ddff;border-radius:16px;padding:12px;margin:0 7px 3px;font-size:15px;font-weight:700}.pill{border-radius:30px;padding:5px 8px;background:white;border:1px solid #e0ddfa}.arrow{color:#6541d7;font-size:22px}.hint{text-align:right;color:#71809b;font-size:14px;padding:7px 8px 0}@media(prefers-reduced-motion:reduce){*{animation:none!important}}
</style></head><body><div class="shell">
<svg viewBox="0 0 1200 590" role="img" aria-label="Animated conceptual batch distillation: heat in V001, separate in C001 to C003, condense in HE001 and HE002, collect in V002, and return reflux to column">
<defs>
<linearGradient id="glass" x2="1" y2="1"><stop stop-color="#f1fbff"/><stop offset=".52" stop-color="#b9e9ff"/><stop offset="1" stop-color="#e5f6ff"/></linearGradient>
<linearGradient id="boil" x2="0" y2="1"><stop stop-color="#ffd18b"/><stop offset="1" stop-color="#ff7a22"/></linearGradient>
<linearGradient id="cool" x2="0" y2="1"><stop stop-color="#d8f9ff"/><stop offset="1" stop-color="#54caff"/></linearGradient>
<filter id="shadow" x="-30%" y="-30%" width="160%" height="160%"><feDropShadow dx="0" dy="5" stdDeviation="6" flood-color="#6275a5" flood-opacity=".18"/></filter>
</defs>
<!-- pipes behind vessels -->
<path class="pipe" stroke="#ff9b38" d="M337 158 V125 H535 Q552 125 552 145 V165 H607"/>
<path class="flow" stroke="#fff3a5" d="M337 158 V125 H535 Q552 125 552 145 V165 H607"/>
<path class="pipe" stroke="#21a9f4" d="M837 165 H944 Q961 165 961 182 V277"/>
<path class="flow" stroke="#d5f7ff" d="M837 165 H944 Q961 165 961 182 V277"/>
<path class="pipe" stroke="#23b878" d="M959 392 V415 H470 V370 H405"/>
<path class="flow" stroke="#d8ffdb" d="M959 392 V415 H470 V370 H405"/>
<path class="pipe" stroke="#8e45df" d="M1020 392 V484 H1110"/>
<path class="flow" stroke="#e7c9ff" d="M1020 392 V484 H1110"/>
<!-- reboiler -->
<rect x="238" y="423" width="211" height="113" rx="35" fill="url(#boil)" stroke="#36557c" stroke-width="3" filter="url(#shadow)"/>
<rect class="heat" x="251" y="457" width="185" height="65" rx="25" fill="#ff6b13" opacity=".55"/>
<path d="M279 536 V548 M407 536 V548" stroke="#36557c" stroke-width="8" stroke-linecap="round"/>
<text x="343" y="472" text-anchor="middle" font-size="29">🔥</text>
<text x="343" y="501" text-anchor="middle" class="tag">V001</text><text x="343" y="522" text-anchor="middle" class="small">Reboiler</text>
<!-- column -->
<rect x="286" y="157" width="119" height="256" rx="28" fill="url(#glass)" stroke="#36557c" stroke-width="3" filter="url(#shadow)"/>
<rect x="294" y="290" width="103" height="114" rx="16" fill="#3ab7e8" opacity=".22"/>
<g stroke="#80bcd9" stroke-width="4"><path d="M299 212 H391 M299 260 H391 M299 310 H391 M299 359 H391"/></g>
<g fill="#fff" stroke="#68d8f7"><circle class="bubble" cx="318" cy="367" r="6"/><circle class="bubble" cx="355" cy="355" r="5"/><circle class="bubble" cx="379" cy="379" r="4"/><circle class="bubble" cx="334" cy="392" r="4"/></g>
<text x="346" y="274" text-anchor="middle" class="tag">C001–C003</text><text x="346" y="294" text-anchor="middle" class="small">Column</text>
<path class="pipe" stroke="#ff9b38" d="M343 423 V410"/><path class="flow" stroke="#fff2a6" d="M343 423 V410"/>
<!-- condenser -->
<rect x="607" y="111" width="230" height="107" rx="28" fill="url(#cool)" stroke="#36557c" stroke-width="3" filter="url(#shadow)"/>
<g stroke="#06b5ef" stroke-width="10" stroke-linecap="round"><path d="M632 137 H812 M632 156 H812 M632 175 H812"/></g>
<text x="723" y="197" text-anchor="middle" class="tag">HE001 / HE002</text><text x="723" y="214" text-anchor="middle" font-size="13">Condensers</text>
<circle cx="824" cy="113" r="27" fill="#1686e7"/><text x="824" y="123" text-anchor="middle" fill="white" font-size="31">❄</text>
<!-- receiver -->
<rect x="902" y="277" width="150" height="116" rx="28" fill="url(#glass)" stroke="#36557c" stroke-width="3" filter="url(#shadow)"/>
<path d="M912 345 Q976 327 1042 345 V371 Q1042 383 1028 383 H927 Q912 383 912 369Z" fill="#20b9ee" opacity=".5"/>
<text x="977" y="326" text-anchor="middle" class="tag">V002</text><text x="977" y="349" text-anchor="middle" class="small">Receiver</text>
<!-- flow labels -->
<g font-size="17" font-weight="800"><text x="433" y="104" fill="#dc711c">Vapour →</text><text x="867" y="144" fill="#0989c8">Condensed liquid →</text><text x="645" y="397" fill="#12895b">← Reflux to column</text><text x="1080" y="464" fill="#7634b7">Product →</text></g>
<!-- four concise callouts -->
<g><rect class="call" x="20" y="160" width="229" height="110" rx="17" filter="url(#shadow)"/><text x="38" y="193" fill="#1762ba" class="tag">② Separate</text><text x="38" y="219" fill="#273b64" class="small">Vapour rises while liquid</text><text x="38" y="241" fill="#273b64" class="small">flows down the column.</text><path d="M249 217 H285" stroke="#6c54d5" stroke-width="2"/></g>
<g><rect class="call" x="20" y="435" width="195" height="100" rx="17" filter="url(#shadow)"/><text x="38" y="468" fill="#d65d18" class="tag">① Heat</text><text x="38" y="493" fill="#273b64" class="small">Reboiler heats mixture</text><text x="38" y="514" fill="#273b64" class="small">to produce vapour.</text><path d="M215 481 H237" stroke="#ef8a39" stroke-width="2"/></g>
<g><rect class="call" x="898" y="18" width="277" height="99" rx="17" filter="url(#shadow)"/><text x="917" y="51" fill="#1762ba" class="tag">③ Condense</text><text x="917" y="75" fill="#273b64" class="small">Cool vapour back into liquid</text><text x="917" y="96" fill="#273b64" class="small">inside the condensers.</text><path d="M898 83 L847 114" stroke="#6c54d5" stroke-width="2"/></g>
<g><rect class="call" x="1055" y="291" width="127" height="103" rx="17" filter="url(#shadow)"/><text x="1068" y="323" fill="#1762ba" font-size="17" font-weight="800">④ Collect</text><text x="1068" y="348" fill="#273b64" font-size="13">Liquid is</text><text x="1068" y="366" fill="#273b64" font-size="13">collected here.</text></g>
<text x="16" y="576" font-size="15" fill="#52617b">Conceptual animated schematic · not an engineering P&amp;ID · motion illustrates direction, not measured flow speed</text>
</svg>
<div class="foot"><span class="pill">🔥 Heating · V001</span><span class="arrow">→</span><span class="pill">🧪 Separation · C001–C003</span><span class="arrow">→</span><span class="pill">❄️ Condensation · HE001/HE002</span><span class="arrow">→</span><span class="pill">💧 Collection · V002</span></div>
<div class="hint">Illustrative process only; actual sensor behaviour comes from the dataset.</div>
</div></body></html>
"""


# ---------- Single-page dashboard ----------
if not DATA_DIR.is_dir():
    st.error("Put batch_distillation_dataset beside this script.")
    st.stop()

counts = {op: annotations_for(op)["ID"].nunique() for op in OPS}
if "main_op" not in st.session_state:
    st.session_state.main_op = "OP29"

def select_op_from_chart():
    points = st.session_state.coverage.selection.points
    if points:
        op = points[0].get("x")
        if op in OPS:
            st.session_state.main_op = op

st.title("DistillSense")
st.subheader("Choose an operating point")
def choose_op(op):
    st.session_state.main_op = op

for start in range(0, len(OPS), 3):
    for col, op in zip(st.columns(3), OPS[start:start+3]):
        with col:
            st.markdown(f"**{op}** · {counts[op]} documented anomalies")
            st.button(
                f"{'✓ Selected' if st.session_state.main_op == op else 'Explore'} {op}",
                key=f"choose_{op}",
                type="primary" if st.session_state.main_op == op else "secondary",
                on_click=choose_op, args=(op,), width="stretch",
            )
selected_op = st.session_state.main_op
normal = measurements(selected_op, "Normal")
anomalous = measurements(selected_op, "Anomalous")
ann = annotations_for(selected_op)
all_sensors = [s for s in SENSORS if s in sensors_of(normal) or s in sensors_of(anomalous)]
shared = [s for s in all_sensors if s in sensors_of(normal) and s in sensors_of(anomalous)]
m = st.columns(5)
m[0].metric("Operating points", len(OPS))
m[1].metric(f"{selected_op} measurements", f"{len(anomalous):,}")
m[2].metric("Measured sensors", len(all_sensors))
m[3].metric("Documented anomalies", counts[selected_op])
most = max(counts, key=counts.get)
m[4].metric("Most anomaly events", f"{most} ({counts[most]})")
st.subheader("Anomalies by Operating Point", help="Unique YAML anomaly IDs. Select a bar to explore that operating point.")
coverage = go.Figure(go.Bar(x=OPS,y=[counts[o] for o in OPS],text=[counts[o] for o in OPS],textposition="outside",marker_color=["#7540df" if o==selected_op else "#bcb0ee" for o in OPS],hovertemplate="%{x}: %{y} unique anomalies<extra></extra>"))
coverage.update_layout(height=240,margin=dict(l=20,r=20,t=20,b=30),paper_bgcolor="white",plot_bgcolor="white",font=dict(color=INK),yaxis=dict(title="Anomalies",dtick=1,gridcolor="#edf0fa",range=[0,max(counts.values())+1.5]),clickmode="event+select")
st.plotly_chart(coverage,key="coverage",on_select=select_op_from_chart,selection_mode="points",width="stretch",config={"displaylogo":False})

st.subheader("Explore an Anomaly")
ids = sorted(ann["ID"].dropna().unique())
if ids and all_sensors and not anomalous.empty:
    def event_label(eid):
        row = ann[ann["ID"]==eid].iloc[0]
        for field in ("Perturbation", "Category"):
            value = row.get(field)
            if pd.notna(value) and str(value).strip().lower() not in ("", "nan", "none", "null", "<na>"):
                return f"{eid} · {str(value).strip()}"
        return f"{eid} · Description unavailable"
    c1,c2 = st.columns([2,1])
    with c1:
        eid = st.selectbox("Documented disturbance",ids,format_func=event_label,key=f"event_{selected_op}")
    with c2:
        mode = st.segmented_control("View",["Sensor Impact","Response Timeline"],default="Sensor Impact",key="analysis_mode") or "Sensor Impact"
    events = ann[ann["ID"]==eid]
    windows = event_windows(events,anomalous)
    normal = normal[normal["Experiment"] == normal["Experiment"].iloc[0]] if not normal.empty else normal
    sources = events["Source File"].str.replace(".yaml", ".csv", regex=False)
    anomalous = anomalous[anomalous["Experiment"].isin(sources)]
    def duration(frame):
        return f"{frame['Elapsed Minutes'].max():.1f} min" if not frame.empty else "Unavailable"
    st.caption(f"Normal: {duration(normal)} | Anomalous: {duration(anomalous)} | Shading: selected event")
    profile = response_profile(normal,anomalous,all_sensors,windows)
    profile.attrs["interval_count"] = len(windows)
    ranking, ranked = impact_ranking(profile) if not profile.empty else (None,pd.DataFrame())
    affected = [s for s in events["Affected Sensor"].dropna() if s in all_sensors]
    default = ranked.iloc[0]["Sensor"] if not ranked.empty else (affected[0] if affected else all_sensors[0])
    sensor_key = f"sensor_{selected_op}_{eid}"
    if sensor_key not in st.session_state: st.session_state[sensor_key] = default
    widget_key = sensor_key + "_widget"
    st.session_state[widget_key] = st.session_state[sensor_key]
    def save_sensor():
        st.session_state[sensor_key] = st.session_state[widget_key]
    def select_sensor():
        points = st.session_state[f"rank_{selected_op}_{eid}"].selection.points
        if points:
            data = points[0].get("customdata")
            if data and data[0] in all_sensors: st.session_state[sensor_key] = data[0]
    if mode == "Sensor Impact":
        left,right = st.columns([1,1])
        with left:
            st.markdown("**Sensor Impact Ranking**",help="Absolute difference between event median and preceding up-to-10-minute median, divided by a robust baseline scale (maximum of IQR/1.349, 0.15 × standard deviation, 0.001 × absolute baseline median, and 0.001). Each interval score is capped at 25; multiple intervals use the median. When all scored sensors have paired intervals at equal elapsed time, subtract normal score and clip at zero. Equal elapsed time may not mean equal process stage. Scores are dimensionless, not physical units or proof of causation.")
            if ranking is not None:
                st.caption("Event-based response" if ranked.iloc[0]["Method"] == "Event-based response" else "Normal vs anomalous")
                missing = len(all_sensors) - len(ranked)
                if missing:
                    st.caption(f"{missing} sensor(s) omitted: insufficient readings.")
                st.plotly_chart(ranking,key=f"rank_{selected_op}_{eid}",on_select=select_sensor,selection_mode="points",width="stretch",config={"displaylogo":False})
            else: st.info("Insufficient pre-event or event measurements. Inspect the response timeline.")
        with right:
            sensor = st.selectbox("Sensor detail",all_sensors,format_func=sensor_label,key=widget_key,on_change=save_sensor, help="Separate runs; equal elapsed time may not mean equal process stage. Physical units are not specified in the supplied dataset README.")
            st.plotly_chart(detail_figure(normal,anomalous,sensor,windows,"Both"),width="stretch",config={"displaylogo":False,"scrollZoom":True})
    else:
        c1,c2,c3 = st.columns(3)
        with c1: sensor = st.selectbox("Sensor",all_sensors,format_func=sensor_label,key=widget_key,on_change=save_sensor)
        with c2: zoom = st.selectbox("Time range",["Full run","Event ±5 min","Event ±10 min"])
        with c3:
            interval = st.selectbox("Event interval",list(range(len(windows))),format_func=lambda i:f"{windows[i][0]:.1f}–{windows[i][1]:.1f} min") if windows else None
        fig = detail_figure(normal,anomalous,sensor,windows,"Anomalous")
        if zoom != "Full run" and interval is not None:
            x,y,_ = windows[interval]; pad = 5 if zoom == "Event ±5 min" else 10
            fig.update_xaxes(range=[max(0,x-pad),min(float(anomalous["Elapsed Minutes"].max()),y+pad)])
            fig.update_yaxes(autorange=True)
        st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"scrollZoom":True})
    if not windows: st.caption("No valid annotation interval matched this recording.")
else:
    st.info("No documented events or sensor measurements available.")

# ---------- Task 2: OP29 progress milestone ----------
def show_model_detection():
    st.subheader("Model Detection · OP29")
    st.caption("Task 2 · 10 December progress milestone · 180 s history / 30 s forecast / 99.9% sensor thresholds")
    result_dir = Path(__file__).parent / "results" / "OP29"
    models = [("ridge", "Ridge Regression", "#7540df"), ("lstm", "LSTM", BLUE)]
    try:
        evaluations = {name: pd.read_csv(result_dir / f"{prefix}_sensor_evaluation.csv") for prefix, name, _ in models}
        detections = {name: pd.read_csv(result_dir / f"{prefix}_anomalous_detections.csv") for prefix, name, _ in models}
    except (OSError, ValueError) as exc:
        st.warning(f"Cannot load OP29 results: {exc}")
        return
    report = pd.DataFrame({"Sensor": SENSORS})
    for _, name, _ in models:
        e = evaluations[name].set_index("Sensor").reindex(SENSORS)
        report[f"{name} MAE"] = e["Normal_MAE"].to_numpy()
        report[f"{name} threshold"] = e["Threshold"].to_numpy()
    st.markdown("**Per-sensor forecast MAE and detection thresholds**")
    st.caption("Normal test windows; original sensor units. Compare models within each sensor.")
    st.dataframe(report, hide_index=True, width="stretch")
    raw = measurements("OP29", "Anomalous")
    if raw.empty:
        st.warning("No OP29 anomalous measurements found.")
        return
    c1, c2 = st.columns(2)
    with c1:
        sensor = st.selectbox("Sensor timeline", SENSORS, format_func=sensor_label, key="task2_sensor")
    with c2:
        source = st.selectbox("Anomalous recording", raw["Experiment"].unique(), key="task2_run")
    run = raw[raw["Experiment"] == source]
    run_id = Path(source).stem
    events = annotations_for("OP29")
    events = events[events["Source File"] == run_id + ".yaml"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.65,.35], vertical_spacing=.09)
    fig.add_trace(go.Scatter(x=run["Elapsed Minutes"], y=run[sensor], mode="lines", name=sensor, line=dict(color=BLUE,width=2)), row=1,col=1)
    end = float(run["Elapsed Minutes"].max())
    for y in [0,1,2]:
        fig.add_trace(go.Scatter(x=[0,end],y=[y,y],mode="lines",line=dict(color="#dce1f0",width=1),showlegend=False,hoverinfo="skip"),row=2,col=1)
    for eid, group in events.groupby("ID"):
        for a,b,_ in event_windows(group,run):
            fig.add_vrect(x0=a,x1=b,fillcolor="rgba(244,63,101,.12)",line_width=0,row=1,col=1)
            fig.add_trace(go.Scatter(x=[a,b],y=[2,2],mode="lines",line=dict(color=RED,width=9),name=str(eid),showlegend=False,hovertemplate=str(eid)+"<br>%{x:.2f} min<extra></extra>"),row=2,col=1)
    for y, (_, name, color) in zip([1,0],models):
        d = detections[name]
        d = d[d["run_id"] == run_id].copy()
        flagged = d[d["detected"].astype(str).str.lower().isin(["true","1"])]
        # Starter metadata stores the final target row, at one sample per second.
        fig.add_trace(go.Scatter(x=flagged["target_end_s"]/60,y=[y]*len(flagged),mode="markers",marker=dict(color=color,size=6),name=name,customdata=flagged["detection_time"],hovertemplate=name+"<br>%{customdata}<extra></extra>"),row=2,col=1)
    fig.update_yaxes(title_text=f"{sensor} (recorded units)",row=1,col=1,gridcolor="#eef2f7")
    fig.update_yaxes(tickmode="array",tickvals=[0,1,2],ticktext=["LSTM","Ridge Regression","Expert annotation"],range=[-.5,2.5],row=2,col=1,showgrid=False)
    fig.update_xaxes(title_text="Minutes since recording start",row=2,col=1,range=[0,end],gridcolor="#eef2f7")
    fig.update_layout(height=570,paper_bgcolor="white",plot_bgcolor="white",font=dict(color=INK,family="Inter"),margin=dict(l=145,r=25,t=30,b=55),showlegend=False)
    st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"scrollZoom":True})
    st.caption("Pink = documented YAML intervals (all annotation classes). Each model dot marks a flagged segment at its final observation, based on any of the 11 sensors, not just the displayed sensor. Detections outside annotations are not automatically verified false positives.")

if selected_op == "OP29":
    show_model_detection()
else:
    st.caption("Task 2 model detection is available for OP29 only in this milestone.")

with st.expander("Chemical Process Overview", expanded=False):
    st.markdown("**Batch Distillation Process**", help="Conceptual equipment layout; no event location is inferred. Animation shows direction, not measured flow speed. Not an engineering P&ID.")
    component_html(PROCESS_SVG, height=760, scrolling=True)
