"""
Predict today's max temperature from current METAR observations.
All times are UTC (Zulu). Korea local = UTC+9.

Morning window: 21-00Z (06-09 local Korea)
Peak heating:   03-06Z (12-15 local Korea)
"""

import numpy as np
import xgboost as xgb
import json
import re
import os
import sys


MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# Morning window: Korea local 06-09 = UTC 21-00 (crosses midnight)
# We filter UTC hours 21,22,23,0
UTC_OFFSET = 9
MORNING_LOCAL_START = 6
MORNING_LOCAL_END = 9

FEATURE_COLS = [
    'morning_temp', 'morning_temp_max', 'morning_dewpoint_depression',
    'morning_wind_speed', 'morning_gust', 'morning_wind_u', 'morning_wind_v',
    'morning_cloud_score', 'morning_cloud_base', 'morning_precip',
    'morning_pressure', 'day_of_year', 'prev_day_max',
    'pressure_tendency', 'temp_trend',
]


def extract_zulu_hour(metar_text):
    match = re.search(r'\d{2}(\d{2})\d{2}Z', metar_text)
    return int(match.group(1)) if match else None


def is_in_morning_window(zulu_hour):
    """Check if UTC hour falls in local 06-09 KST window."""
    if zulu_hour is None:
        return False
    local_hour = (zulu_hour + UTC_OFFSET) % 24
    return MORNING_LOCAL_START <= local_hour <= MORNING_LOCAL_END


def filter_morning_metars(metar_list):
    morning = []
    rejected = []
    for m in metar_list:
        hour = extract_zulu_hour(m)
        if is_in_morning_window(hour):
            morning.append(m)
        else:
            rejected.append((m, hour))
    return morning, rejected


def parse_single_metar(metar_text):
    features = {}
    features['zulu_hour'] = extract_zulu_hour(metar_text)

    temp_match = re.search(r'\s(M?\d{2})/(M?\d{2})\s', metar_text)
    if temp_match:
        t_str, d_str = temp_match.group(1), temp_match.group(2)
        temp = -int(t_str[1:]) if t_str.startswith('M') else int(t_str)
        dewp = -int(d_str[1:]) if d_str.startswith('M') else int(d_str)
        features['temp'] = temp
        features['dewpoint'] = dewp
        features['dewpoint_depression'] = temp - dewp

    wind_match = re.search(r'(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT', metar_text)
    if wind_match:
        drct_str, spd_str, gust_str = wind_match.groups()
        features['wind_speed'] = int(spd_str)
        features['gust'] = int(gust_str) if gust_str else 0
        if drct_str == 'VRB':
            features['wind_u'] = 0.0
            features['wind_v'] = 0.0
        else:
            drct = int(drct_str)
            rad = np.radians(drct)
            features['wind_u'] = -np.sin(rad)
            features['wind_v'] = -np.cos(rad)
    else:
        features['wind_speed'] = 0
        features['gust'] = 0
        features['wind_u'] = 0.0
        features['wind_v'] = 0.0

    qnh_match = re.search(r'Q(\d{4})', metar_text)
    if qnh_match:
        features['pressure'] = int(qnh_match.group(1))
    altimeter_match = re.search(r'A(\d{4})', metar_text)
    if altimeter_match and 'pressure' not in features:
        features['pressure'] = float(altimeter_match.group(1)) / 100.0 * 33.8639

    cover_map = {"FEW": 1, "SCT": 3, "BKN": 6, "OVC": 8, "VV": 8}
    cloud_score = 0
    for code, val in cover_map.items():
        if code in metar_text:
            cloud_score = max(cloud_score, val)
    if "CAVOK" in metar_text or "CLR" in metar_text or "SKC" in metar_text:
        cloud_score = 0
    features['cloud_score'] = cloud_score

    cloud_bases = re.findall(r'(?:FEW|SCT|BKN|OVC|VV)(\d{3})', metar_text)
    features['cloud_base'] = min(int(b) for b in cloud_bases) if cloud_bases else 999

    precip_patterns = ["-RA", "RA ", "+RA", "-SN", "SN ", "+SN",
                       "-SHRA", "SHRA", "+SHRA", "TSRA", "DZ", "-DZ"]
    features['has_precip'] = 1 if any(p in metar_text for p in precip_patterns) else 0

    return features


def predict_from_metars(metar_list, prev_day_max=None, prev_morning_temp=None,
                        prev_pressure=None, day_of_year=None):
    model_path = os.path.join(MODEL_DIR, "max_temp_predictor.json")
    medians_path = os.path.join(MODEL_DIR, "feature_medians.json")

    if not os.path.exists(model_path):
        print("ERROR: Model not found. Run train_predictor.py first.")
        sys.exit(1)

    mdl = xgb.XGBRegressor()
    mdl.load_model(model_path)

    with open(medians_path) as f:
        medians = json.load(f)

    morning_metars, rejected = filter_morning_metars(metar_list)

    morning_start_z = (MORNING_LOCAL_START - UTC_OFFSET) % 24
    morning_end_z = (MORNING_LOCAL_END - UTC_OFFSET) % 24

    print("=" * 60)
    print("  RKSI Incheon - Daily Max Temperature Prediction")
    print("  All times UTC (Zulu). Korea local = UTC+9")
    print("=" * 60)
    print(f"\n  Total METARs provided:  {len(metar_list)}")
    print(f"  Morning window:         {morning_start_z:02d}Z - {morning_end_z:02d}Z "
          f"({MORNING_LOCAL_START:02d} - {MORNING_LOCAL_END:02d} local KST)")
    print(f"  METARs in window:       {len(morning_metars)}")
    print(f"  METARs outside window:  {len(rejected)}")

    if not morning_metars:
        print("\n  WARNING: No METARs in morning window. Using all provided METARs.")
        morning_metars = metar_list

    parsed = [parse_single_metar(m) for m in morning_metars]

    if not parsed:
        print("  ERROR: No METAR data parsed.")
        return None

    print(f"\n  Morning METARs used:")
    for m in morning_metars:
        hour = extract_zulu_hour(m)
        local_h = (hour + UTC_OFFSET) % 24 if hour is not None else None
        temp_match = re.search(r'\s(M?\d{2})/(M?\d{2})\s', m)
        temp_str = temp_match.group(0).strip() if temp_match else "??/??"
        hz = f"{hour:02d}Z" if hour is not None else "??Z"
        lh = f"{local_h:02d}L" if local_h is not None else "??L"
        print(f"    {hz} ({lh})  {temp_str}")

    temps = [p['temp'] for p in parsed if 'temp' in p]
    dewp_dep = [p['dewpoint_depression'] for p in parsed if 'dewpoint_depression' in p]
    speeds = [p['wind_speed'] for p in parsed]
    gusts = [p['gust'] for p in parsed]
    wind_us = [p['wind_u'] for p in parsed]
    wind_vs = [p['wind_v'] for p in parsed]
    cloud_scores = [p['cloud_score'] for p in parsed]
    cloud_bases = [p['cloud_base'] for p in parsed]
    precips = [p['has_precip'] for p in parsed]
    pressures = [p['pressure'] for p in parsed if 'pressure' in p]

    morning_temp = np.mean(temps) if temps else medians.get('morning_temp', 10)
    morning_temp_max = max(temps) if temps else medians.get('morning_temp_max', 12)
    morning_pressure = np.mean(pressures) if pressures else medians.get('morning_pressure', 1013)

    features = {
        'morning_temp': morning_temp,
        'morning_temp_max': morning_temp_max,
        'morning_dewpoint_depression': np.mean(dewp_dep) if dewp_dep else medians.get('morning_dewpoint_depression', 5),
        'morning_wind_speed': np.mean(speeds),
        'morning_gust': max(gusts),
        'morning_wind_u': np.mean(wind_us),
        'morning_wind_v': np.mean(wind_vs),
        'morning_cloud_score': np.mean(cloud_scores),
        'morning_cloud_base': min(cloud_bases),
        'morning_precip': max(precips),
        'morning_pressure': morning_pressure,
        'day_of_year': day_of_year if day_of_year else medians.get('day_of_year', 47),
        'prev_day_max': prev_day_max if prev_day_max is not None else medians.get('prev_day_max', 14),
        'pressure_tendency': (morning_pressure - prev_pressure) if prev_pressure else 0,
        'temp_trend': (morning_temp - prev_morning_temp) if prev_morning_temp else 0,
    }

    X = np.array([[features[col] for col in FEATURE_COLS]])
    prediction = mdl.predict(X)[0]

    print(f"\n  Aggregated Morning Features (local 06-09 KST):")
    print(f"    Temperature:      {morning_temp:.1f}C (max: {morning_temp_max:.1f}C)")
    print(f"    Dewpoint Dep:     {features['morning_dewpoint_depression']:.1f}C")
    print(f"    Wind Speed:       {features['morning_wind_speed']:.0f} kt")
    print(f"    Max Gust:         {features['morning_gust']:.0f} kt")
    print(f"    Cloud Score:      {features['morning_cloud_score']:.1f}/8")
    print(f"    Cloud Base:       {features['morning_cloud_base']*100} ft")
    print(f"    Precipitation:    {'Yes' if features['morning_precip'] else 'No'}")
    print(f"    Pressure:         {features['morning_pressure']:.1f} hPa")
    print(f"    Pressure Trend:   {features['pressure_tendency']:+.1f} hPa")
    print(f"    Prev Day Max:     {features['prev_day_max']:.1f}C")
    print(f"    Day of Year:      {features['day_of_year']}")
    print(f"\n  {'=' * 44}")
    print(f"  PREDICTED MAX TEMP:  {prediction:.1f}C")
    print(f"  {'=' * 44}")

    return prediction


if __name__ == "__main__":
    print("Run metar_fetcher.py and train_predictor.py first to build the model.")
