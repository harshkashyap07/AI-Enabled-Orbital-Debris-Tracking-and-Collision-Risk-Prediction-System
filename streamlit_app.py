import os
import io
import math
import requests
import numpy as np
import pandas as pd
import streamlit as st
from astropy import units as u
from astropy.time import TimeDelta
from poliastro.bodies import Earth
from poliastro.twobody import Orbit
import plotly.graph_objects as go
import joblib
from datetime import datetime, timedelta, timezone
from sgp4.api import Satrec, jday



def load_or_create_model(model_path: str) -> str:
	if os.path.exists(model_path):
		return model_path
	
	from sklearn.ensemble import RandomForestClassifier
	from sklearn.model_selection import train_test_split
	np.random.seed(42)
	num_samples = 2000
	data = {
		'min_distance_km': np.random.uniform(0.1, 500, num_samples),  
		'relative_velocity_mps': np.random.uniform(100, 15000, num_samples),
		'debris_mass_kg': np.random.uniform(1, 1000, num_samples),
		'solar_flux': np.random.uniform(70, 250, num_samples),
	}
	df = pd.DataFrame(data)
	
	conditions = [
		(df['min_distance_km'] < 1),  
		(df['min_distance_km'] < 5) & (df['relative_velocity_mps'] > 5000),  
		(df['min_distance_km'] < 10) & (df['debris_mass_kg'] > 100) & (df['relative_velocity_mps'] > 3000), 
		(df['min_distance_km'] < 20) & (df['debris_mass_kg'] > 500),  
	]
	df['risk_level'] = np.select(conditions, [1, 1, 1, 1], default=0)
	X = df[['min_distance_km', 'relative_velocity_mps', 'debris_mass_kg', 'solar_flux']]
	y = df['risk_level']
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
	model = RandomForestClassifier(n_estimators=100, random_state=42)
	model.fit(X_train, y_train)
	joblib.dump(model, model_path)
	return model_path


@st.cache_resource(show_spinner=False)
def get_risk_model(model_path: str):
	model_path = load_or_create_model(model_path)
	return joblib.load(model_path)

CELESTRAK_GROUPS = {
	"active": "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle",
	"stations": "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=tle",
	"starlink": "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle",
	"iridium-33-debris": "https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-33-debris&FORMAT=tle",
	"cosmos-2251-debris": "https://celestrak.org/NORAD/elements/gp.php?GROUP=cosmos-2251-debris&FORMAT=tle",
}


def parse_tle_text(tle_text: str):
	lines = [ln.strip() for ln in tle_text.splitlines() if ln.strip()]
	triplets = []
	i = 0
	while i + 2 < len(lines):
		name = lines[i]
		l1 = lines[i + 1]
		l2 = lines[i + 2]
		if l1.startswith("1 ") and l2.startswith("2 "):
			triplets.append({"name": name, "l1": l1, "l2": l2})
			i += 3
		else:

			i += 1
	return triplets


@st.cache_data(show_spinner=False)
def fetch_celestrak_group(group_key):
    cache_file = f"{group_key}.tle"

    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            st.success(f"Loaded local file: {cache_file}")
            return parse_tle_text(f.read())

    url = CELESTRAK_GROUPS[group_key]

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    try:
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()

        with open(cache_file, "w", encoding="utf-8") as f:
            f.write(resp.text)

        st.success("Downloaded latest TLE data.")
        return parse_tle_text(resp.text)

    except Exception as e:
        st.error(f"Unable to download TLE data: {e}")
        return []


@st.cache_data(show_spinner=False)
def fetch_space_track_latest(limit: int = 200):
	"""Fetch latest TLEs from Space-Track if credentials are present.

	Env vars:
	- SPACETRACK_USER
	- SPACETRACK_PASS
	"""
	user = os.getenv("SPACETRACK_USER")
	password = os.getenv("SPACETRACK_PASS")
	if not user or not password:
		return []
	
	s = requests.Session()
	login_url = "https://www.space-track.org/ajaxauth/login"
	query_url = (
		"https://www.space-track.org/basicspacedata/query/class/tle_latest/"
		"ORDINAL/1/NORAD_CAT_ID/%3E0/FORMAT/tle/ORDERBY/NORAD_CAT_ID%20asc"
	)
	try:
		resp = s.post(login_url, data={"identity": user, "password": password}, timeout=20)
		resp.raise_for_status()
		resp2 = s.get(query_url, timeout=30)
		resp2.raise_for_status()
		
		triplets = parse_tle_text(resp2.text)
		return triplets[:limit]
	except Exception:
		return []

def satrec_from_tle(l1: str, l2: str) -> Satrec:
	return Satrec.twoline2rv(l1, l2)


def propagate_positions_sgp4(sat: Satrec, epochs_s: np.ndarray, start_dt: datetime):

	r_list = []
	v_list = []
	for t in epochs_s:
		dt = start_dt + timedelta(seconds=float(t))
		jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6)
		e, r, v = sat.sgp4(jd, fr)
		if e != 0:
			
			r_list.append([np.nan, np.nan, np.nan])
			v_list.append([np.nan, np.nan, np.nan])
		else:
			r_list.append(r)  
			v_list.append(v)  
	return np.asarray(r_list, dtype=float), np.asarray(v_list, dtype=float)


def compute_conjunction_metrics(r_sat: np.ndarray, r_deb: np.ndarray, v_sat: np.ndarray, v_deb: np.ndarray):
	distances = np.linalg.norm(r_sat - r_deb, axis=1)
	idx_min = int(np.nanargmin(distances))
	min_distance_km = float(distances[idx_min])
	relative_velocity_kmps = float(np.linalg.norm(v_sat[idx_min] - v_deb[idx_min]))
	return idx_min, min_distance_km, relative_velocity_kmps


def make_3d_orbit_figure(r_sat: np.ndarray, r_deb: np.ndarray, idx_min: int):
	fig = go.Figure()
	fig.add_trace(
		go.Scatter3d(
			x=r_sat[:, 0], y=r_sat[:, 1], z=r_sat[:, 2],
			mode='lines', name='Satellite Orbit', line=dict(color='green', width=4, dash='dash')
		)
	)
	fig.add_trace(
		go.Scatter3d(
			x=r_deb[:, 0], y=r_deb[:, 1], z=r_deb[:, 2],
			mode='lines', name='Debris Orbit', line=dict(color='red', width=4)
		)
	)
	fig.add_trace(
		go.Scatter3d(
			x=[r_sat[idx_min, 0]], y=[r_sat[idx_min, 1]], z=[r_sat[idx_min, 2]],
			mode='markers', name='Closest Approach', marker=dict(size=6, color='orange')
		)
	)
	fig.update_layout(
		scene=dict(
			xaxis_title='x (km)', yaxis_title='y (km)', zaxis_title='z (km)',
			aspectmode='data',
		),
		margin=dict(l=0, r=0, t=30, b=0),
	)
	return fig

st.set_page_config(page_title="Orbital Debris Risk Dashboard", layout="wide")
st.title("Orbital Debris Risk Dashboard")

with st.sidebar:
	st.header("Data Source")
	source = st.radio("TLE Source", ["Celestrak", "Space-Track"], index=0)
	group = None
	if source == "Celestrak":
		group = st.selectbox("Celestrak Group", list(CELESTRAK_GROUPS.keys()), index=0)
	else:
		st.caption("Uses SPACETRACK_USER/SPACETRACK_PASS if available")

	st.header("Propagation Settings")
	duration_minutes = st.slider("Propagation duration (minutes)", 10, 240, 60, step=10)
	step_seconds = st.slider("Step size (seconds)", 10, 300, 60, step=10)

	st.header("Environment & Debris")
	debris_mass_kg = st.number_input("Debris mass (kg)", min_value=0.0, value=850.0, step=10.0)
	solar_flux = st.number_input("Solar flux (F10.7)", min_value=50.0, value=190.0, step=5.0)
	
	st.header("Model Settings")
	if st.button("Retrain Risk Model"):
		if os.path.exists("risk_model.joblib"):
			os.remove("risk_model.joblib")
		st.cache_resource.clear()
		st.success("Model retrained! Refresh the page to use the new model.")


if source == "Celestrak":
	with st.spinner("Fetching TLEs from Celestrak..."):
		catalog = fetch_celestrak_group(group)
else:
	with st.spinner("Fetching TLEs from Space-Track..."):
		catalog = fetch_space_track_latest(limit=500)

if not catalog:
	st.warning("No TLEs available from the selected source. For Space-Track, ensure credentials are set.")
	st.stop()

names = [item['name'] for item in catalog]
col1, col2 = st.columns(2)
with col1:
	sel_sat_name = st.selectbox("Select primary satellite", names, index=0)
with col2:
	sel_deb_name = st.selectbox("Select second object (debris/other)", names, index=min(1, len(names) - 1))

sat_item = next(x for x in catalog if x['name'] == sel_sat_name)
deb_item = next(x for x in catalog if x['name'] == sel_deb_name)

try:
	satrec_sat = satrec_from_tle(sat_item['l1'], sat_item['l2'])
	satrec_deb = satrec_from_tle(deb_item['l1'], deb_item['l2'])
except Exception as e:
	st.error(f"Failed to parse TLEs: {e}")
	st.stop()

start_dt = datetime.now(timezone.utc)

total_seconds = duration_minutes * 60
epochs = np.arange(0, total_seconds + 1, step_seconds, dtype=float)

with st.spinner("Propagating orbits..."):
	sat_r, sat_v = propagate_positions_sgp4(satrec_sat, epochs, start_dt)
	deb_r, deb_v = propagate_positions_sgp4(satrec_deb, epochs, start_dt)

idx_min, min_distance_km, relative_velocity_kmps = compute_conjunction_metrics(sat_r, deb_r, sat_v, deb_v)

model = get_risk_model("risk_model.joblib")
features = pd.DataFrame([[
	min_distance_km,
	relative_velocity_kmps * 1000.0,
	debris_mass_kg,
	solar_flux,
]], columns=['min_distance_km', 'relative_velocity_mps', 'debris_mass_kg', 'solar_flux'])

st.subheader("Risk Assessment Inputs")
debug_col1, debug_col2 = st.columns(2)
with debug_col1:
	st.metric("Distance (km)", f"{min_distance_km:.2f}")
	st.metric("Rel. Velocity (m/s)", f"{relative_velocity_kmps * 1000.0:.0f}")
with debug_col2:
	st.metric("Debris Mass (kg)", f"{debris_mass_kg:.0f}")
	st.metric("Solar Flux", f"{solar_flux:.0f}")

risk_pred = model.predict(features)[0]
risk_prob = float(model.predict_proba(features)[0][1])

top_left, top_right = st.columns([1, 1])
with top_left:
	st.metric("Prediction Probability", f"{risk_prob:.1%}")

with top_right:
	st.subheader("Risk Level")
	level = "HIGH" if risk_pred == 1 else "LOW"
	color = "#ff4b4b" if risk_pred == 1 else "#2ecc71"
	st.markdown(f"<div style='padding:16px;border-radius:8px;background:{color};color:white;font-size:24px;text-align:center;'>Risk: {level}</div>", unsafe_allow_html=True)

fig = make_3d_orbit_figure(sat_r, deb_r, idx_min)
st.plotly_chart(fig, use_container_width=True)

distances = np.linalg.norm(sat_r - deb_r, axis=1)
time_minutes = epochs / 60.0
ts_fig = go.Figure()
ts_fig.add_trace(go.Scatter(x=time_minutes, y=distances, mode='lines', name='Separation (km)'))
ts_fig.add_trace(go.Scatter(x=[time_minutes[idx_min]], y=[distances[idx_min]], mode='markers', name='Closest', marker=dict(color='orange', size=8)))
ts_fig.update_layout(xaxis_title='Time (min)', yaxis_title='Separation (km)', margin=dict(l=0, r=0, t=30, b=0))
st.plotly_chart(ts_fig, use_container_width=True)

with st.expander("Selected TLEs"):
	st.code(f"""{sat_item['name']}
{sat_item['l1']}
{sat_item['l2']}

{deb_item['name']}
{deb_item['l1']}
{deb_item['l2']}""", language="text")

st.caption("Powered by Celestrak/Space-Track data, SGP4 propagation, and a RandomForest risk model.")
