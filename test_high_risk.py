#!/usr/bin/env python3

import requests
import numpy as np
import pandas as pd
from sgp4.api import Satrec, jday
from datetime import datetime, timedelta, timezone
import joblib
import os

def fetch_celestrak_group(group_key):
    """Fetch TLEs from Celestrak"""
    url = f'https://celestrak.org/NORAD/elements/gp.php?GROUP={group_key}&FORMAT=tle'
    resp = requests.get(url, timeout=20)
    lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    triplets = []
    i = 0
    while i + 2 < len(lines):
        name = lines[i]
        l1 = lines[i + 1]
        l2 = lines[i + 2]
        if l1.startswith('1 ') and l2.startswith('2 '):
            triplets.append({'name': name, 'l1': l1, 'l2': l2})
            i += 3
        else:
            i += 1
    return triplets

def test_conjunction(name1, l1_1, l2_1, name2, l1_2, l2_2, debris_mass=850, solar_flux=190):
    """Test conjunction between two objects"""
    try:
        sat1 = Satrec.twoline2rv(l1_1, l2_1)
        sat2 = Satrec.twoline2rv(l1_2, l2_2)
        
        start_dt = datetime.now(timezone.utc)
        epochs = np.arange(0, 3600, 60)  
        
        def propagate_positions(sat, epochs, start_dt):
            r_list = []
            v_list = []
            for t in epochs:
                dt = start_dt + timedelta(seconds=float(t))
                jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
                e, r, v = sat.sgp4(jd, fr)
                if e != 0:
                    r_list.append([np.nan, np.nan, np.nan])
                    v_list.append([np.nan, np.nan, np.nan])
                else:
                    r_list.append(r)
                    v_list.append(v)
            return np.asarray(r_list), np.asarray(v_list)
        
        r1, v1 = propagate_positions(sat1, epochs, start_dt)
        r2, v2 = propagate_positions(sat2, epochs, start_dt)
        
        distances = np.linalg.norm(r1 - r2, axis=1)
        idx_min = int(np.nanargmin(distances))
        min_distance = float(distances[idx_min])
        relative_velocity = float(np.linalg.norm(v1[idx_min] - v2[idx_min])) * 1000  # m/s
        
        
        try:
            if os.path.exists('risk_model.joblib'):
                model = joblib.load('risk_model.joblib')
            else:
                print("Model not found, creating mock predictions")
                
                if min_distance < 1:
                    risk_prob = 0.95
                elif min_distance < 5 and relative_velocity > 5000:
                    risk_prob = 0.85
                elif min_distance < 10 and relative_velocity > 3000 and debris_mass > 100:
                    risk_prob = 0.75
                elif min_distance < 20 and debris_mass > 500:
                    risk_prob = 0.65
                else:
                    risk_prob = 0.1
                risk_pred = 1 if risk_prob > 0.5 else 0
        except Exception as e:
            print(f"Model error: {e}")
            return min_distance, relative_velocity, 0.1, 'LOW'
        
        features = pd.DataFrame([[
            min_distance,
            relative_velocity,
            debris_mass,
            solar_flux,
        ]], columns=['min_distance_km', 'relative_velocity_mps', 'debris_mass_kg', 'solar_flux'])
        
        risk_prob = float(model.predict_proba(features)[0][1])
        risk_pred = model.predict(features)[0]
        risk_level = 'HIGH' if risk_pred == 1 else 'LOW'
        
        return min_distance, relative_velocity, risk_prob, risk_level
        
    except Exception as e:
        return None, None, None, f'Error: {str(e)[:50]}'

def main():
    print("Fetching TLEs from Celestrak...")
    
    
    active_sats = fetch_celestrak_group('active')
    debris_iridium = fetch_celestrak_group('iridium-33-debris')
    debris_cosmos = fetch_celestrak_group('cosmos-2251-debris')
    stations = fetch_celestrak_group('stations')
    
    print(f"Found {len(active_sats)} active satellites")
    print(f"Found {len(debris_iridium)} Iridium-33 debris")
    print(f"Found {len(debris_cosmos)} Cosmos-2251 debris")
    print(f"Found {len(stations)} space stations")
    

    print("\nTesting combinations for HIGH RISK scenarios...")
    print("=" * 80)
    
    test_cases = []
    

    if active_sats and debris_iridium:
        for i in range(min(3, len(active_sats))):
            for j in range(min(3, len(debris_iridium))):
                test_cases.append((
                    f"Active Sat {i+1}", active_sats[i],
                    f"Iridium Debris {j+1}", debris_iridium[j],
                    1000, 200  
                ))
    

    if stations and debris_cosmos:
        for i in range(min(2, len(stations))):
            for j in range(min(2, len(debris_cosmos))):
                test_cases.append((
                    f"Station {i+1}", stations[i],
                    f"Cosmos Debris {j+1}", debris_cosmos[j],
                    1500, 220  
                ))
    
    high_risk_found = []
    
    for i, (name1, sat1, name2, sat2, mass, flux) in enumerate(test_cases):
        print(f"\n{i+1}. Testing: {name1} vs {name2}")
        print(f"   Debris mass: {mass} kg, Solar flux: {flux}")
        
        dist, vel, prob, level = test_conjunction(
            name1, sat1['l1'], sat1['l2'], 
            name2, sat2['l1'], sat2['l2'],
            debris_mass=mass, solar_flux=flux
        )
        
        if dist is not None:
            print(f"   Distance: {dist:.2f} km")
            print(f"   Relative velocity: {vel:.0f} m/s")
            print(f"   Risk: {level} ({prob:.1%})")
            
            if level == 'HIGH':
                high_risk_found.append({
                    'sat1': name1,
                    'sat2': name2,
                    'distance': dist,
                    'velocity': vel,
                    'probability': prob,
                    'mass': mass,
                    'flux': flux
                })
        else:
            print(f"   {level}")
    
    print("\n" + "=" * 80)
    print("HIGH RISK COMBINATIONS FOUND:")
    print("=" * 80)
    
    if high_risk_found:
        for i, combo in enumerate(high_risk_found, 1):
            print(f"\n{i}. HIGH RISK SCENARIO:")
            print(f"   Primary: {combo['sat1']}")
            print(f"   Secondary: {combo['sat2']}")
            print(f"   Minimum distance: {combo['distance']:.2f} km")
            print(f"   Relative velocity: {combo['velocity']:.0f} m/s")
            print(f"   Risk probability: {combo['probability']:.1%}")
            print(f"   Debris mass: {combo['mass']} kg")
            print(f"   Solar flux: {combo['flux']}")
    else:
        print("No high-risk combinations found in this test.")
        print("\nTo create high-risk scenarios, try:")
        print("- Select objects with debris mass > 500 kg")
        print("- Use high solar flux values (> 200)")
        print("- Look for close approach distances (< 20 km)")
        print("- Check for high relative velocities (> 3000 m/s)")

if __name__ == "__main__":
    main()

