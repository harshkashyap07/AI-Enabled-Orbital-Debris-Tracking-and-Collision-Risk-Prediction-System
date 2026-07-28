import numpy as np
import pandas as pd
from poliastro.bodies import Earth
from poliastro.twobody import Orbit
from astropy import units as u
from astropy.time import TimeDelta
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

def create_and_train_model():
    print("--- AI Model Training Initiated ---")
    np.random.seed(42)
    num_samples = 2000
    data = {
        'min_distance_km': np.random.uniform(1, 100, num_samples),
        'relative_velocity_mps': np.random.uniform(100, 15000, num_samples),
        'debris_mass_kg': np.random.uniform(1, 1000, num_samples),
        'solar_flux': np.random.uniform(70, 250, num_samples)
    }
    df = pd.DataFrame(data)

    
    conditions = [
        (df['min_distance_km'] < 5),
        (df['min_distance_km'] < 20) & (df['relative_velocity_mps'] > 10000),
        (df['min_distance_km'] < 50) & (df['debris_mass_kg'] > 500) & (df['solar_flux'] > 180)
    ]
    df['risk_level'] = np.select(conditions, [1, 1, 1], default=0)

    
    X = df[['min_distance_km', 'relative_velocity_mps', 'debris_mass_kg', 'solar_flux']]
    y = df['risk_level']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    print(f"Model trained with accuracy: {model.score(X_test, y_test):.2%}")

    
    model_filename = 'risk_model.joblib'
    joblib.dump(model, model_filename)
    print(f"Model saved as '{model_filename}'")
    print("--- AI Model Training Complete ---\n")
    return model_filename



def run_simulation(model_path):
    print("--- Orbital Simulation Initiated ---")

    
    try:
        risk_model = joblib.load(model_path)
        print("AI risk assessment model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found. Please train the model first.")
        return

    
    r_sat = [-7000, 0, 0] * u.km
    v_sat = [0, 7.5, 0] * u.km / u.s
    sat_orbit = Orbit.from_vectors(Earth, r_sat, v_sat)

    
    r_deb = [-7025, 100, 0] * u.km
    v_deb = [0.5, 7.4, 0] * u.km / u.s
    debris_orbit = Orbit.from_vectors(Earth, r_deb, v_deb)

    debris_properties = {
        'debris_mass_kg': 850,
        'solar_flux': 190
    }

    
    epochs = np.linspace(0, 3600, 500) * u.s  # 1 hour, 500 steps
    sat_positions = [sat_orbit.propagate(TimeDelta(t)) for t in epochs]
    deb_positions = [debris_orbit.propagate(TimeDelta(t)) for t in epochs]

    sat_r = np.array([p.r.to(u.km).value for p in sat_positions])
    deb_r = np.array([p.r.to(u.km).value for p in deb_positions])

    
    distances = np.linalg.norm(sat_r - deb_r, axis=1)
    min_dist_idx = np.argmin(distances)
    min_distance = distances[min_dist_idx]

    
    sat_v = np.array([p.v.to(u.km/u.s).value for p in sat_positions])
    deb_v = np.array([p.v.to(u.km/u.s).value for p in deb_positions])
    relative_velocity = np.linalg.norm(sat_v[min_dist_idx] - deb_v[min_dist_idx]) * u.km/u.s

    print(f"Closest approach at t = {epochs[min_dist_idx]}")
    print(f"Minimum distance: {min_distance:.2f} km")
    print(f"Relative velocity: {relative_velocity.to(u.m/u.s):.2f}")

    
    conjunction_features = pd.DataFrame([[
        min_distance,
        relative_velocity.to(u.m/u.s).value,
        debris_properties['debris_mass_kg'],
        debris_properties['solar_flux']
    ]], columns=['min_distance_km', 'relative_velocity_mps', 'debris_mass_kg', 'solar_flux'])

    risk_prediction = risk_model.predict(conjunction_features)
    risk_probability = risk_model.predict_proba(conjunction_features)[0][1]

    print(f"\nAI Assessment: Risk Probability = {risk_probability:.2%}")

    
    corrected_sat_orbit = sat_orbit
    if risk_prediction[0] == 1:
        print("ALERT: HIGH RISK! Planning avoidance maneuver.")
        dv_maneuver = [0, 0.01, 0] * u.km / u.s
        new_v_sat = sat_orbit.v + dv_maneuver
        corrected_sat_orbit = Orbit.from_vectors(Earth, sat_orbit.r, new_v_sat)

        corrected_positions = [corrected_sat_orbit.propagate(TimeDelta(t)) for t in epochs]
        corrected_r = np.array([p.r.to(u.km).value for p in corrected_positions])
        new_min_distance = np.min(np.linalg.norm(corrected_r - deb_r, axis=1))
        print(f"Maneuver executed. New minimum distance: {new_min_distance:.2f} km")
    else:
        print("OK: LOW RISK. No maneuver necessary.")

    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot([0], [0], [0], marker='o', markersize=15, color='deepskyblue', label='Earth')
    ax.plot(sat_r[:,0], sat_r[:,1], sat_r[:,2], color='green', linestyle='--', label='Satellite Orbit')
    ax.plot(deb_r[:,0], deb_r[:,1], deb_r[:,2], color='red', label='Debris Orbit')

    if risk_prediction[0] == 1:
        ax.plot(corrected_r[:,0], corrected_r[:,1], corrected_r[:,2], color='cyan', linestyle='-', label='Corrected Sat Orbit')

    ax.scatter(sat_r[min_dist_idx,0], sat_r[min_dist_idx,1], sat_r[min_dist_idx,2],
               color='orange', s=150, label='Closest Approach')

    ax.set_title('AI-Powered Orbital Debris Avoidance')
    ax.legend()
    plt.show()


if __name__ == '__main__':
    model_file = 'risk_model.joblib'
    if not os.path.exists(model_file):
        model_file = create_and_train_model()
    run_simulation(model_file)
