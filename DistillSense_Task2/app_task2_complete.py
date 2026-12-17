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
        frame["Time"] = pd.to_datetime(
            frame["Time"], format="%H:%M:%S", errors="coerce"
        )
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
m[2].metric("Modelled sensors", len(all_sensors))
m[3].metric("Documented anomalies", counts[selected_op])
most = max(counts, key=counts.get)
m[4].metric("Most documented IDs", f"{most} ({counts[most]})")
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

# ---------- Task 2: sensor-specific model detection ----------
@st.cache_data(show_spinner=False)
def prepared(op):
    from task2_starter import prepare_operating_point
    return prepare_operating_point(DATA_DIR / op)


def show_model_detection(op):
    st.subheader(f"Model Detection · {op}")
    st.caption("180 s history · 30 s forecast · 99.9th percentile sensor thresholds")
    root = Path(__file__).parent / "results"
    folder = root / op
    models = [("ridge", "Ridge Regression", "#7540df"), ("lstm", "LSTM", "#299bd6")]
    try:
        metrics = pd.read_csv(root / "sensor_metrics_summary.csv")
        truth = pd.read_csv(root / "sensor_ground_truth_summary.csv")
        data = prepared(op)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"Cannot load Task 2 results: {exc}")
        return
    c1,c2,c3 = st.columns(3)
    sensor_key = "task2_sensor"
    if sensor_key not in st.session_state:
        st.session_state[sensor_key] = SENSORS[0]
    def choose_sensor(value):
        if value in SENSORS:
            st.session_state[sensor_key] = value
    def select_from_plot(key):
        points = st.session_state[key].selection.points
        if points:
            choose_sensor(points[-1].get("y"))
    c1.caption("Click a sensor below to open its detection plot.")
    kind = c2.selectbox("Evaluation recording type", ["Anomalous", "Normal calibration"])
    chosen = c3.multiselect("Models", [m[1] for m in models], default=[m[1] for m in models])
    if not chosen:
        st.info("Select at least one model.")
        return
    split = "anomalous" if kind == "Anomalous" else "normal"
    windows = data.anomalous_test if split == "anomalous" else data.normal_test
    run_id = st.selectbox("Recording", windows.segments["run_id"].unique(), key=f"task2_run_{op}_{split}")
    st.info("All 11 sensors are evaluated independently. The selector controls the detailed forecast below, not which sensors are detected.")
    overview = []
    for prefix, name, color in models:
        if name not in chosen:
            continue
        try:
            frame = pd.read_csv(folder / f"{prefix}_{split}_detections.csv")
            frame = frame.loc[frame.run_id.eq(run_id)]
            if frame.empty:
                continue
            flags_all = frame[[f"{v}_flag" for v in SENSORS]].apply(lambda col: col.astype(str).str.strip().str.lower().map({"true":1,"false":0,"1":1,"0":0}))
            if flags_all.isna().any().any():
                raise ValueError("Invalid sensor flags")
            overview.append((name, color, frame, flags_all))
        except (OSError, KeyError, ValueError) as exc:
            st.warning(f"{name}: {exc}")
    st.markdown("### All-sensor detection overview")
    cards = st.columns(max(1, len(overview)))
    for card, (name, color, frame, flags_all) in zip(cards, overview):
        count = int(flags_all.any(axis=1).sum())
        card.metric(f"{name} · any-sensor alarms", f"{count}/{len(frame)}", f"{100*count/len(frame):.1f}% of windows", delta_color="off")
    st.caption("A window is flagged if at least one of the 11 sensor errors exceeds its own threshold. This is an alarm rate, not accuracy.")
    if overview:
        view = st.radio("Detection overview", ["Sensor alarm timeline", "Number of sensors flagged"], horizontal=True, key="all_sensor_view")
        allfig = make_subplots(rows=len(overview), cols=1, shared_xaxes=True, subplot_titles=[v[0] for v in overview], vertical_spacing=.12)
        for row, (name, color, frame, flags_all) in enumerate(overview, 1):
            times = frame.target_end_s.to_numpy()/60
            if view == "Sensor alarm timeline":
                allfig.add_trace(go.Scatter(x=np.tile(times,len(SENSORS)),y=np.repeat(SENSORS,len(times)),mode="markers",marker=dict(symbol="square",size=7,color=flags_all.to_numpy().T.ravel(),cmin=0,cmax=1,colorscale=[[0,"#e9edf5"],[1,"#e84b69"]],showscale=False),customdata=flags_all.to_numpy().T.ravel(),hovertemplate="%{y}<br>Minute %{x:.2f}<br>Alarm: %{customdata}<extra>"+name+"</extra>"),row=row,col=1)
                allfig.update_yaxes(autorange="reversed",row=row,col=1)
            else:
                allfig.add_trace(go.Bar(x=times,y=flags_all.sum(axis=1),marker_color=color,name=name,hovertemplate="Minute %{x:.2f}<br>%{y} sensors flagged<extra></extra>"),row=row,col=1)
                allfig.update_yaxes(range=[0,11],row=row,col=1)
        allfig.update_xaxes(title_text="Minutes since recording start",row=len(overview),col=1)
        allfig.update_layout(height=(280 if view == "Sensor alarm timeline" else 190)*len(overview)+70,paper_bgcolor="white",plot_bgcolor="white",showlegend=False,margin=dict(t=45,b=50,l=75,r=20))
        alarm_key = f"all_alarms_{op}_{split}_{run_id}_{view}"
        selection = dict(on_select=lambda: select_from_plot(alarm_key), selection_mode="points") if view == "Sensor alarm timeline" else {}
        st.plotly_chart(allfig,key=alarm_key,width="stretch",config={"displaylogo":False,"scrollZoom":True}, **selection)
        st.caption("Red = threshold exceeded; pale gray = not exceeded. Blank gaps indicate no evaluated window." if view == "Sensor alarm timeline" else "Number of sensors exceeding their individual thresholds at each forecast end.")
    st.markdown("### Explore individual sensor detection")
    st.caption("Click any sensor button or a point in the alarm timeline to update the forecast, error, alarms and metrics below.")
    for group in (SENSORS[:6], SENSORS[6:]):
        for col, value in zip(st.columns(len(group)), group):
            col.button(value, key=f"detect_sensor_{value}", type="primary" if st.session_state[sensor_key] == value else "secondary", on_click=choose_sensor, args=(value,), use_container_width=True)
    sensor = st.session_state[sensor_key]
    st.markdown(f"### Detailed detection · {sensor_label(sensor)}")
    idx = SENSORS.index(sensor)
    mask = windows.segments["run_id"].eq(run_id).to_numpy()
    starts = windows.segments.loc[mask,"target_start_s"].to_numpy(dtype=int)
    x = (starts[:,None] + np.arange(windows.y.shape[1])).ravel()/60
    observed = data.scaler.inverse_transform(windows.y[mask])[:,:,idx].ravel()
    fig = make_subplots(rows=3,cols=1,shared_xaxes=True,row_heights=[.48,.34,.18],vertical_spacing=.08)
    def separated(x,y):
        # Break lines between non-contiguous target windows.
        xx,yy=[],[]
        for a,b in zip(x.reshape(-1,30),y.reshape(-1,30)):
            if xx and a[0]-xx[-1]>1.5/60:
                xx.append(None); yy.append(None)
            xx.extend(a); yy.extend(b)
        return xx,yy
    xx,yy=separated(x,observed)
    fig.add_trace(go.Scatter(x=xx,y=yy,name="Observed target",line=dict(color=INK,width=2)),row=1,col=1)
    for lane,(prefix,name,color) in enumerate(models):
        if name not in chosen: continue
        try:
            pred=np.load(folder/f"{prefix}_{split}_predictions.npy")
            d=pd.read_csv(folder/f"{prefix}_{split}_detections.csv")
            if pred.shape != windows.y.shape or len(d)!=len(windows.segments):
                raise ValueError("Prediction or detection shape mismatch")
            for col in ["run_id","target_start_s","target_end_s"]:
                if not np.array_equal(d[col].to_numpy(),windows.segments[col].to_numpy()):
                    raise ValueError(f"Window alignment mismatch: {col}")
            d=d.loc[mask].copy()
            flags=d[f"{sensor}_flag"].astype(str).str.strip().str.lower().map({"true":True,"false":False,"1":True,"0":False})
            if flags.isna().any(): raise ValueError("Invalid sensor flags")
            y=data.scaler.inverse_transform(pred[mask])[:,:,idx].ravel()
        except (OSError,ValueError,KeyError) as exc:
            st.warning(f"{name}: {exc}"); continue
        xx,yy=separated(x,y)
        fig.add_trace(go.Scatter(x=xx,y=yy,name=f"{name} forecast",line=dict(color=color,width=1.6)),row=1,col=1)
        t=d["target_end_s"]/60
        fig.add_trace(go.Scatter(x=t,y=d[f"{sensor}_score"],name=f"{name} MAE",mode="lines+markers",line=dict(color=color)),row=2,col=1)
        fig.add_trace(go.Scatter(x=t,y=d[f"{sensor}_threshold"],name=f"{name} threshold",line=dict(color=color,dash="dash")),row=2,col=1)
        fig.add_trace(go.Scatter(x=t[flags],y=[lane]*int(flags.sum()),mode="markers",name=f"{name} alarms",marker=dict(color=color,size=7)),row=3,col=1)
        st.caption(f"{name}: {int(flags.sum())}/{len(d)} selected-sensor windows flagged in this recording.")
    # Merge adjacent reference windows and assign shapes in one operation.
    if split == "anomalous":
        try:
            labels = pd.read_csv(folder / "ridge_sensor_ground_truth.csv")
            labels = labels[(labels.Sensor == sensor) & (labels.run_id == run_id)]
            shapes = []
            for label, color in [
                ("Confirmed sensor anomaly", "rgba(244,63,101,.15)"),
                ("Other documented anomaly", "rgba(245,158,11,.10)"),
            ]:
                intervals = labels.loc[labels.Reference_Label == label,
                    ["target_start_s", "target_end_s"]].sort_values("target_start_s")
                merged = []
                for start, end in intervals.itertuples(index=False, name=None):
                    start, end = float(start), float(end) + 1
                    if merged and start <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], end)
                    else:
                        merged.append([start, end])
                for start, end in merged:
                    shapes.append(dict(type="rect", xref="x3", yref="paper",
                        x0=start/60, x1=end/60, y0=0, y1=1,
                        fillcolor=color, line=dict(width=0), layer="below"))
            fig.update_layout(shapes=shapes)
        except (OSError, KeyError, ValueError) as exc:
            st.warning(f"Expert reference unavailable: {exc}")
    fig.update_yaxes(title_text=f"{sensor} (recorded units)",row=1,col=1)
    fig.update_yaxes(title_text="Window MAE",row=2,col=1)
    fig.update_yaxes(tickvals=[0,1],ticktext=["Ridge","LSTM"],range=[-.5,1.5],row=3,col=1)
    fig.update_xaxes(title_text="Minutes since recording start",row=3,col=1)
    fig.update_layout(height=760,paper_bgcolor="white",plot_bgcolor="white",font=dict(color=INK),legend=dict(orientation="h",y=1.12),margin=dict(t=95,l=90,r=25,b=55))
    st.plotly_chart(fig,key=f"model_detection_{op}_{sensor}_{split}_{run_id}",width="stretch",config={"displaylogo":False,"scrollZoom":True})
    st.caption("Pink: confirmed sensor-reference windows; amber: other documented anomaly windows. Dots mark alarms at the end of the forecast window. Shading is window-level, not exact event boundaries. Normal calibration windows are not an independent test.")
    st.markdown("**Selected sensor · model comparison**")
    m=metrics[(metrics.Operating_Point==op)&(metrics.Sensor==sensor)&metrics.Model.isin(chosen)]
    g=truth[(truth.Operating_Point==op)&(truth.Sensor==sensor)&truth.Model.isin(chosen)]
    def styled_table(frame, columns, formats, good=(), bad=(), neutral=()):
        sty = frame[columns].copy().style.format(formats, na_rep="N/A")
        for col in good:
            sty = sty.map(lambda v: "background-color:#d1fae5;color:#065f46" if pd.notna(v) else "background-color:#e5e7eb;color:#475569", subset=[col])
        for col in bad:
            sty = sty.map(lambda v: "background-color:#ffe4e6;color:#9f1239" if pd.notna(v) else "background-color:#e5e7eb;color:#475569", subset=[col])
        for col in neutral:
            sty = sty.map(lambda v: "background-color:#ede9fe;color:#5b21b6" if pd.notna(v) else "background-color:#e5e7eb;color:#475569", subset=[col])
        return sty
    cols = ["Model","Normal_MAE","Anomalous_MAE","Threshold","Normal_Flag_Rate_Percent","Anomalous_Run_Flag_Rate_Percent"]
    st.dataframe(styled_table(m,cols,{c:"{:.4g}" for c in cols[1:4]} | {c:"{:.2f}%" for c in cols[4:]},neutral=cols[1:]),hide_index=True,width="stretch")
    cols = ["Model","Confirmed_Anomaly_Windows","TP","FN","Potential_False_Alarms","Recall","Annotation_Precision_Proxy","Annotation_F1_Proxy"]
    st.dataframe(styled_table(g,cols,{c:"{:.1%}" for c in cols[5:]},good=["TP",*cols[5:]],bad=["FN","Potential_False_Alarms"],neutral=["Confirmed_Anomaly_Windows"]),hide_index=True,width="stretch")
    st.caption("Green: detection successes and reference-based performance metrics. Pink: missed detections and potential false alarms. Purple: descriptive measures, not quality ratings.")
    st.caption("Missing metrics mean unavailable or undefined, not zero. Outside-annotation alarms are potential false alarms; precision and F1 are annotation-based proxies.")
    st.markdown("**All sensors · model comparison**")
    field=st.selectbox("Comparison metric",["Anomalous_Run_Flag_Rate_Percent","Normal_Flag_Rate_Percent","Recall","Annotation_F1_Proxy","Annotation_Precision_Proxy"])
    source=metrics if field in metrics.columns else truth
    table=source[source.Operating_Point==op].pivot(index="Sensor",columns="Model",values=field).reindex(SENSORS).reindex(columns=chosen)
    heat=go.Figure(go.Heatmap(z=table.to_numpy(dtype=float),x=table.columns,y=table.index,colorscale="Purples",zmin=0,zmax=100 if field.endswith("Percent") else 1,text=table.round(3).fillna("N/A").astype(str).to_numpy(),texttemplate="%{text}",hoverongaps=False))
    heat.update_layout(height=420,paper_bgcolor="white",font=dict(color=INK),yaxis=dict(autorange="reversed"),margin=dict(t=20,b=40,l=75,r=20))
    st.plotly_chart(heat,width="stretch")
    st.download_button("Download sensor evaluation CSV",truth[truth.Operating_Point==op].to_csv(index=False),file_name=f"{op}_sensor_ground_truth.csv",mime="text/csv")
    with st.expander("Annotation quality and evaluation limitations"):
        st.write("Expert labels are incomplete; unannotated sensors cannot be assumed normal. Thresholds were calibrated on normal test windows. Compare MAE only within the same sensor.")
        try: st.dataframe(pd.read_csv(root/"annotation_quality_report.csv"),hide_index=True,width="stretch")
        except (OSError,ValueError): st.info("Annotation quality report unavailable.")

show_model_detection(selected_op)


def show_segment_event_evaluation(op):
    root = Path(__file__).parent / 'results'
    st.header('Model Evaluation · Segments and Events')
    st.caption('Reference-based evaluation on anomalous recordings. Separate from sensor-level proxy metrics above.')
    try:
        segments = pd.read_csv(root / 'segment_metrics_summary.csv')
        events = pd.read_csv(root / 'event_detection_summary.csv')
        details = pd.read_csv(root / 'all_event_detection_results.csv')
    except (OSError, ValueError) as exc:
        st.warning(f'Evaluation files unavailable: {exc}')
        return
    colors = {'Ridge Regression':'#7540df', 'LSTM':'#299bd6'}
    scope = st.radio('Evaluation scope', ['Selected operating point', 'All operating points'], horizontal=True, key='evaluation_scope')
    ops = [op] if scope == 'Selected operating point' else OPS
    s = segments[segments.Operating_Point.isin(ops)].copy()
    e = events[events.Operating_Point.isin(ops)].copy()
    d = details[details.Operating_Point.isin(ops)].copy()
    def chart(fig, height=350):
        fig.update_layout(height=height, paper_bgcolor='white', plot_bgcolor='white', font=dict(color=INK), margin=dict(l=55,r=25,t=35,b=55), legend=dict(orientation='h', y=1.13))
        st.plotly_chart(fig, width='stretch', config={'displaylogo':False})
    def grouped(frame, field, ylabel, percent=False):
        fig = go.Figure()
        for model, color in colors.items():
            v = frame[frame.Model.eq(model)].set_index('Operating_Point').reindex(ops)
            fig.add_bar(x=ops,y=v[field],name=model,marker_color=color, text=v[field].map(lambda x: f'{x:.1f}%' if percent else f'{x:.2f}'),textposition='auto')
        fig.update_layout(barmode='group',yaxis_title=ylabel)
        if percent: fig.update_yaxes(range=[0,110])
        chart(fig)
    st.subheader('Segment-level detection')
    st.caption('Precision, recall, F1 and accuracy use the exported segment labels. Outside-annotation segments are treated as negatives by this evaluation; incomplete expert labels limit their interpretation.')
    fields = ['Precision','Recall','F1_Score','Accuracy','Specificity','False_Positive_Rate']
    cols = ['Operating_Point','Model','TP','TN','FP','FN'] + fields
    sty = s[cols].style.format({c:'{:.1%}' for c in fields},na_rep='N/A').background_gradient(cmap='Greens',subset=['Precision','Recall','F1_Score','Accuracy','Specificity'],vmin=0,vmax=1).background_gradient(cmap='Reds',subset=['False_Positive_Rate'],vmin=0,vmax=1)
    st.dataframe(sty,hide_index=True,width='stretch')
    metric = st.selectbox('Segment comparison metric',fields,key='segment_comparison')
    grouped(s.assign(**{metric:s[metric]*100}),metric,metric.replace('_',' ')+' (%)',True)
    heat = s.set_index(['Operating_Point','Model'])[fields]
    fig = go.Figure(go.Heatmap(z=heat.to_numpy(dtype=float),x=fields,y=[f'{a} · {b}' for a,b in heat.index],zmin=0,zmax=1,colorscale='Purples',text=heat.map(lambda v:f'{v:.1%}' if pd.notna(v) else 'N/A').to_numpy(),texttemplate='%{text}',hoverongaps=False))
    fig.update_yaxes(autorange='reversed')
    chart(fig,max(260,42*len(heat)+100))
    st.caption('Heatmap intensity indicates metric magnitude, not universally better performance: a higher false-positive rate is worse.')
    cmop = st.selectbox('Confusion matrix operating point',ops,key='cm_op')
    for col,(model,color) in zip(st.columns(2),colors.items()):
        v=s[(s.Operating_Point==cmop)&(s.Model==model)]
        if v.empty: continue
        r=v.iloc[0]; z=[[r.TN,r.FP],[r.FN,r.TP]]
        f=go.Figure(go.Heatmap(z=z,x=['No alarm','Alarm'],y=['Outside annotation','Annotated anomaly'],text=[['TN','FP'],['FN','TP']],texttemplate='%{text}: %{z}',colorscale='Purples',showscale=False))
        f.update_layout(title=model,height=300,margin=dict(l=120,r=15,t=45,b=40)); f.update_yaxes(autorange='reversed')
        col.plotly_chart(f,width='stretch')
    st.download_button('Download segment evaluation CSV',s.to_csv(index=False),file_name='segment_metrics_selection.csv',mime='text/csv')
    st.subheader('Event-level detection')
    for col,(model,color) in zip(st.columns(2),colors.items()):
        v=e[e.Model.eq(model)]; n=v.Evaluable_Events.sum(); hit=v.Detected_Events.sum()
        with col:
            st.markdown(f'**{model}**')
            a,b,c=st.columns(3)
            a.metric('Detected',f'{hit}/{n}',f'{100*hit/n:.1f}%' if n else 'N/A',delta_color='off')
            b.metric('Missed',int(v.Missed_Events.sum()))
            c.metric('Not evaluable',int(v.Not_Evaluable_Events.sum()))
    grouped(e,'Event_Detection_Rate_Percent','Evaluable intervals detected (%)',True)
    fig=go.Figure()
    for field,color in [('Detected_Events','#22a884'),('Missed_Events','#f43f65'),('Not_Evaluable_Events','#a0aec0')]:
        fig.add_bar(x=[e.Operating_Point.tolist(),e.Model.tolist()],y=e[field],name=field.replace('_',' '),marker_color=color)
    fig.update_layout(barmode='stack',yaxis_title='Annotation intervals')
    chart(fig,390)
    st.dataframe(e.style.format({'Event_Detection_Rate_Percent':'{:.1f}%',**{c:'{:.2f}' for c in e.columns if 'Delay_Seconds' in c}},na_rep='N/A'),hide_index=True,width='stretch')
    st.subheader('Detection delay')
    fig=go.Figure()
    for model,color in colors.items():
        v=d[(d.Model==model)&(d.Detection_Status=='Detected')].dropna(subset=['Detection_Delay_Seconds'])
        fig.add_box(x=v.Operating_Point,y=v.Detection_Delay_Seconds,name=model,marker_color=color,boxpoints='all',jitter=.25)
    fig.update_layout(boxmode='group',yaxis_title='Seconds from annotated start')
    chart(fig)
    st.caption('Delay is measured only for detected intervals, from annotation start to first qualifying alarm. An alarm may already have been active before the event. Missed intervals have no delay.')
    st.subheader('Interactive event timeline')
    timeline_op=st.selectbox('Timeline operating point',ops,key='timeline_op')
    v=d[d.Operating_Point.eq(timeline_op)]
    run=st.selectbox('Timeline recording',v.run_id.unique(),key=f'event_run_{timeline_op}')
    v=v[v.run_id.eq(run)].copy()
    ids=v.Event_Interval_ID.unique().tolist()
    selected=st.multiselect('Event intervals',ids,default=ids[:min(12,len(ids))],key=f'event_ids_{timeline_op}_{run}')
    v=v[v.Event_Interval_ID.isin(selected)]
    fig=go.Figure()
    status_colors={'Detected':'#22a884','Missed':'#f43f65','Not evaluable':'#a0aec0'}
    for r in v.itertuples():
        lane=f'{r.Event_Interval_ID} · {r.Model}'
        start=pd.to_timedelta(str(r.Event_Start),errors='coerce'); end=pd.to_timedelta(str(r.Event_End),errors='coerce')
        if pd.isna(start) or pd.isna(end): continue
        a=start.total_seconds()/60; b=end.total_seconds()/60
        if b<a: b+=1440
        fig.add_trace(go.Scatter(x=[a,b],y=[lane,lane],mode='lines+markers',line=dict(color=status_colors.get(r.Detection_Status,'#a0aec0'),width=8),marker=dict(size=5),showlegend=False,hovertemplate=f'{r.Detection_Status}<br>{r.Event_Start}–{r.Event_End}<extra></extra>'))
        if r.Detection_Status=='Detected' and pd.notna(r.Detection_Delay_Seconds):
            fig.add_trace(go.Scatter(x=[a+r.Detection_Delay_Seconds/60],y=[lane],mode='markers',marker=dict(symbol='diamond',size=11,color=INK),showlegend=False,hovertemplate=f'First alarm: {r.First_Detection_Time}<br>Delay: {r.Detection_Delay_Seconds:.1f} s<extra></extra>'))
    fig.update_xaxes(title='Recording clock time (minutes since midnight)',tickformat='.0f'); fig.update_yaxes(autorange='reversed')
    chart(fig,max(280,27*len(v)+100))
    st.caption('Green = detected; pink = missed; gray = not evaluable; dark diamond = first qualifying alarm. Timeline uses clock minutes, unlike the elapsed-time sensor plots.')
    st.dataframe(v,hide_index=True,width='stretch')
    st.download_button('Download event summary CSV',e.to_csv(index=False),file_name='event_summary_selection.csv',mime='text/csv')
    st.download_button('Download event details CSV',d.to_csv(index=False),file_name='event_details_selection.csv',mime='text/csv')
    with st.expander('Methodology and data quality · segment and event evaluation'):
        st.write('Event detection rate = detected intervals / evaluable intervals. Recurrent intervals and distinct IDs can overlap; these are not necessarily independent events. Segment precision and F1 are conditional on the annotation reference, not verified physical ground truth. OP22 has no negative segments, so specificity and false-positive rate are undefined. Three invalid annotation records were reported skipped by the evaluation scripts. Normal calibration windows are not an independent test.')

show_segment_event_evaluation(selected_op)

with st.expander("Chemical Process Overview", expanded=False):
    st.markdown("**Batch Distillation Process**", help="Conceptual equipment layout; no event location is inferred. Animation shows direction, not measured flow speed. Not an engineering P&ID.")
    component_html(PROCESS_SVG, height=760, scrolling=True)
