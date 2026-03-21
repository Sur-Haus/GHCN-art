"""
Export pre-computed station layout data as compact JSON for the web animation.
Mirrors v20 layout logic exactly.
Now includes per-station yearly cumulative data for dynamic size + color.
"""

import numpy as np
import pandas as pd
import json
from matplotlib.colors import Normalize, LinearSegmentedColormap

print("Loading station data...")
df = pd.read_parquet('us_stations_summary.parquet')
df = df[(df['latitude'].between(24, 50)) & (df['longitude'].between(-125, -66))].copy()
df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25
df['first_year_int'] = pd.to_datetime(df['first_obs']).dt.year

first = pd.to_datetime(df['first_obs'])
last = pd.to_datetime(df['last_obs'])
span_years = (last - first).dt.days / 365.25
df['density'] = df['total_rows'] / span_years.clip(lower=0.1)

df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Load per-station yearly counts ---
print("Loading yearly counts...")
yearly = pd.read_parquet('station_yearly_counts.parquet')
# Filter to only stations in our dataset
station_ids = set(df['id'].values)
yearly = yearly[yearly['id'].isin(station_ids)].copy()
print(f"  {len(yearly)} yearly records for {yearly['id'].nunique()} stations")

# Build lookup: station_id -> {year: row_count}
yearly_lookup = {}
for _, row in yearly.iterrows():
    sid = row['id']
    if sid not in yearly_lookup:
        yearly_lookup[sid] = {}
    yearly_lookup[sid][int(row['year'])] = int(row['row_count'])

# --- Dot sizes: power 0.8 (using FINAL total for scale factor k) ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.8
k = 0.05 / np.median(transformed)
# k is the scale factor; we'll export it so JS can compute radius dynamically
# max_node_r based on final totals (for zoom calculation)
node_rs_final = transformed * k
max_node_r = float(node_rs_final.max())

# --- Color: normalization range (using FINAL densities for consistent scale) ---
density = df['density'].values.astype(float)
log_density = np.log10(density.clip(1))
d_vmin = float(np.percentile(log_density, 2))
d_vmax = float(np.percentile(log_density, 98))

colors_list = [
    "#0a0a2e", "#1b3a8c", "#4361ee", "#4cc9f0",
    "#f0f0e0", "#ffd166", "#ef476f", "#9b2226",
]

# Export colormap as RGB stops so JS can interpolate
from matplotlib.colors import hex2color
cmap_rgb = [list(hex2color(c)) for c in colors_list]

# --- Fibonacci sunflower layout ---
golden_angle = np.pi * (3 - np.sqrt(5))
R = 25.0
theta = np.arange(n) * golden_angle
r_layout = R * np.sqrt(np.arange(n) / n)

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

# --- Build per-station data with yearly arrays ---
print("Building per-station yearly arrays...")
stations = []
global_year_min = int(df['first_year_int'].min())
global_year_max = 2021  # cap at dataset end

# For the running total of measurements across all stations by year
# We need to track cumulative measurements at each animation year
all_years = list(range(global_year_min, global_year_max + 1))
yearly_global_totals = {}  # year -> total new measurements across all stations that year

for i in range(n):
    sid = df.iloc[i]['id']
    station_yearly = yearly_lookup.get(sid, {})
    first_yr = int(df.iloc[i]['first_year_int'])

    # Build sparse cumulative array: [[year, cumulative_rows], ...]
    # Only include years where the station has data
    cumulative = 0
    yearly_data = []
    for y in sorted(station_yearly.keys()):
        cumulative += station_yearly[y]
        yearly_data.append([int(y), cumulative])
        # Track global totals
        if y not in yearly_global_totals:
            yearly_global_totals[y] = 0
        yearly_global_totals[y] += station_yearly[y]

    stations.append([
        round(float(xs[i]), 4),        # 0: x
        round(float(ys[i]), 4),        # 1: y
        round(float(node_rs_final[i]), 5),  # 2: final radius (for zoom calc)
        round(float(df.iloc[i]['first_year']), 2),  # 3: firstYear (fractional)
        yearly_data,                    # 4: [[year, cumRows], ...] sparse
    ])

# Build global cumulative measurements array (for the counter)
cumulative_by_year = {}
running = 0
for y in sorted(yearly_global_totals.keys()):
    running += yearly_global_totals[y]
    cumulative_by_year[y] = running

# Convert to sorted array for JS binary search
global_cumulative = [[y, cumulative_by_year[y]] for y in sorted(cumulative_by_year.keys())]

output = {
    "n": n,
    "layout_radius": float(R),
    "max_node_r": max_node_r,
    "size_power": 0.8,
    "size_k": float(k),
    "year_min": round(float(df['first_year'].min()), 2),
    "year_max": round(float(df['first_year'].max()), 2),
    "density_vmin": d_vmin,
    "density_vmax": d_vmax,
    "cmap_rgb": cmap_rgb,
    "stations": stations,
    "global_cumulative": global_cumulative,
}

with open('stations_web.json', 'w') as f:
    json.dump(output, f, separators=(',', ':'))

import os
size_mb = os.path.getsize('stations_web.json') / 1024 / 1024
print(f"  Saved stations_web.json ({size_mb:.1f} MB, {n} stations)")
print(f"  Layout extent: {R}")
print(f"  Year range: {output['year_min']} - {output['year_max']}")
print(f"  Max node radius: {max_node_r:.4f}")
print(f"  Size scale k: {k:.8f}")
print(f"  Density norm range: {d_vmin:.3f} - {d_vmax:.3f}")
print(f"  Colormap stops: {len(colors_list)}")
print("Done!")
