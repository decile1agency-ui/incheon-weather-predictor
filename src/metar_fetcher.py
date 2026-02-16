"""
Fetch historical METAR data from Iowa State Mesonet for RKSI (Incheon Intl, South Korea)
and parse into features for temperature prediction.
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re
import os


STATION = "RKSI"
BASE_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

# Korea = UTC+9. Local 06-09 morning = UTC 21-00 (crosses midnight)
UTC_OFFSET = 9
MORNING_LOCAL_START = 6
MORNING_LOCAL_END = 9


def fetch_metar_data(station=STATION, years=5):
    """Fetch historical METAR data from Iowa State Mesonet."""
    end = datetime.utcnow()
    start = end - timedelta(days=365 * years)

    params = {
        "station": station,
        "data": "all",
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "elev": "no",
        "missing": "empty",
        "trace": "0.0001",
        "direct": "no",
        "report_type": "3",
        "year1": start.year,
        "month1": start.month,
        "day1": start.day,
        "year2": end.year,
        "month2": end.month,
        "day2": end.day,
    }

    print(f"Fetching {years} years of METAR data for {station}...")
    resp = requests.get(BASE_URL, params=params, timeout=120)
    resp.raise_for_status()

    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)
    raw_path = os.path.join(data_dir, f"{station}_raw.csv")
    with open(raw_path, "w") as f:
        f.write(resp.text)
    print(f"Saved raw data to {raw_path}")
    return raw_path


def cloud_cover_score(metar_text):
    if not isinstance(metar_text, str):
        return 0
    cover_map = {"FEW": 1, "SCT": 3, "BKN": 6, "OVC": 8, "VV": 8}
    score = 0
    for code, val in cover_map.items():
        if code in metar_text:
            score = max(score, val)
    if "CAVOK" in metar_text or "CLR" in metar_text or "SKC" in metar_text:
        score = 0
    return score


def lowest_cloud_base(metar_text):
    if not isinstance(metar_text, str):
        return 999
    matches = re.findall(r'(?:FEW|SCT|BKN|OVC|VV)(\d{3})', metar_text)
    if matches:
        return min(int(m) for m in matches)
    if "CAVOK" in metar_text or "CLR" in metar_text:
        return 999
    return 999


def has_precipitation(metar_text):
    if not isinstance(metar_text, str):
        return 0
    precip_patterns = ["-RA", "RA", "+RA", "-SN", "SN", "+SN",
                       "-SHRA", "SHRA", "+SHRA", "TSRA", "DZ", "-DZ",
                       "FZRA", "-FZRA", "SG", "GR", "GS"]
    for p in precip_patterns:
        if p in metar_text:
            return 1
    return 0


def wind_direction_components(drct):
    if pd.isna(drct) or drct == 0:
        return 0.0, 0.0
    rad = np.radians(drct)
    u = -np.sin(rad)
    v = -np.cos(rad)
    return u, v


def parse_and_engineer_features(raw_path):
    """Parse raw METAR CSV and engineer features for prediction."""
    print("Parsing METAR data and engineering features...")

    df = pd.read_csv(raw_path, low_memory=False)
    df.columns = df.columns.str.strip().str.lower()

    df['valid'] = pd.to_datetime(df['valid'], errors='coerce')
    df = df.dropna(subset=['valid'])

    for col in ['tmpf', 'dwpf', 'drct', 'sknt', 'alti', 'mslp',
                'p01i', 'gust', 'relh', 'feel']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    if 'tmpf' in df.columns:
        df['tmpc'] = (df['tmpf'] - 32) * 5.0 / 9.0
    if 'dwpf' in df.columns:
        df['dwpc'] = (df['dwpf'] - 32) * 5.0 / 9.0

    df = df.dropna(subset=['tmpc'])

    # Convert to Korean local time for date assignment and morning window
    df['local_time'] = df['valid'] + pd.Timedelta(hours=UTC_OFFSET)
    df['local_date'] = df['local_time'].dt.date
    df['local_hour'] = df['local_time'].dt.hour

    metar_col = 'metar' if 'metar' in df.columns else None
    if metar_col:
        df['cloud_score'] = df[metar_col].apply(cloud_cover_score)
        df['cloud_base'] = df[metar_col].apply(lowest_cloud_base)
        df['has_precip'] = df[metar_col].apply(has_precipitation)
    else:
        df['cloud_score'] = 0
        df['cloud_base'] = 999
        df['has_precip'] = 0

    if 'drct' in df.columns:
        wind_comps = df['drct'].apply(lambda d: pd.Series(wind_direction_components(d), index=['wind_u', 'wind_v']))
        df = pd.concat([df, wind_comps], axis=1)
    else:
        df['wind_u'] = 0
        df['wind_v'] = 0

    if 'sknt' not in df.columns:
        df['sknt'] = 0
    else:
        df['sknt'] = df['sknt'].fillna(0)
    if 'gust' not in df.columns:
        df['gust'] = 0
    else:
        df['gust'] = df['gust'].fillna(0)

    if 'dwpc' in df.columns:
        df['dewpoint_depression'] = df['tmpc'] - df['dwpc']
    else:
        df['dewpoint_depression'] = np.nan

    pressure_col = 'mslp' if 'mslp' in df.columns else ('alti' if 'alti' in df.columns else None)
    if pressure_col:
        df['pressure'] = df[pressure_col]
    else:
        df['pressure'] = np.nan

    df['day_of_year'] = df['local_time'].dt.dayofyear

    # Daily max temperature using LOCAL dates
    daily_max = df.groupby('local_date')['tmpc'].max().reset_index()
    daily_max.columns = ['local_date', 'max_temp']

    # Morning features using LOCAL hours (06-09 KST)
    morning = df[(df['local_hour'] >= MORNING_LOCAL_START) & (df['local_hour'] <= MORNING_LOCAL_END)].copy()

    if len(morning) == 0:
        print("Warning: No morning observations found in local 06-09 window")
        morning = df[(df['local_hour'] >= 5) & (df['local_hour'] <= 10)].copy()

    print(f"Morning observations (local {MORNING_LOCAL_START:02d}-{MORNING_LOCAL_END:02d}): {len(morning)} rows")

    morning_agg = morning.groupby('local_date').agg(
        morning_temp=('tmpc', 'mean'),
        morning_temp_max=('tmpc', 'max'),
        morning_dewpoint_depression=('dewpoint_depression', 'mean'),
        morning_wind_speed=('sknt', 'mean'),
        morning_gust=('gust', 'max'),
        morning_wind_u=('wind_u', 'mean'),
        morning_wind_v=('wind_v', 'mean'),
        morning_cloud_score=('cloud_score', 'mean'),
        morning_cloud_base=('cloud_base', 'min'),
        morning_precip=('has_precip', 'max'),
        morning_pressure=('pressure', 'mean'),
        day_of_year=('day_of_year', 'first'),
    ).reset_index()

    daily_max_sorted = daily_max.sort_values('local_date')
    daily_max_sorted['prev_day_max'] = daily_max_sorted['max_temp'].shift(1)

    dataset = morning_agg.merge(daily_max_sorted, on='local_date', how='inner')
    dataset = dataset.dropna(subset=['max_temp'])
    dataset = dataset.rename(columns={'local_date': 'date'})

    dataset = dataset.sort_values('date')
    dataset['pressure_tendency'] = dataset['morning_pressure'].diff()
    dataset['temp_trend'] = dataset['morning_temp'].diff()

    dataset['pressure_tendency'] = dataset['pressure_tendency'].fillna(0)
    dataset['temp_trend'] = dataset['temp_trend'].fillna(0)
    dataset['prev_day_max'] = dataset['prev_day_max'].fillna(dataset['max_temp'])
    dataset['morning_pressure'] = dataset['morning_pressure'].fillna(dataset['morning_pressure'].median())
    dataset = dataset.dropna(subset=['max_temp', 'morning_temp']).reset_index(drop=True)

    features_path = os.path.join(os.path.dirname(raw_path), "features.csv")
    dataset.to_csv(features_path, index=False)
    print(f"Engineered {len(dataset)} daily samples, saved to {features_path}")

    return dataset


if __name__ == "__main__":
    raw_path = fetch_metar_data(STATION, years=5)
    dataset = parse_and_engineer_features(raw_path)
    print(f"\nDataset shape: {dataset.shape}")
    print(f"Date range: {dataset['date'].min()} to {dataset['date'].max()}")
    print(f"\nFeature columns: {list(dataset.columns)}")
    print(f"\nTarget (max_temp) stats:\n{dataset['max_temp'].describe()}")
