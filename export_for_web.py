"""
Export pre-computed station layout data as compact JSON for the web animation.
Mirrors v20 layout logic exactly.
"""

import numpy as np
import pandas as pd
import json
from matplotlib.colors import Normalize, LinearSegmentedColormap

print("Loading station data...")
df = pd.read_parquet('us_stations_summary.parquet')
df = df[(df['latitude'].between(24, 50)) & (df['longitude'].between(-125, -66))].copy()
df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25

first = pd.to_datetime(df['first_obs'])
last = pd.to_datetime(df['last_obs'])
span_years = (last - first).dt.days / 365.25
df['density'] = df['total_rows'] / span_years.clip(lower=0.1)

df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Dot sizes: power 0.8 ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.8
k = 0.05 / np.median(transformed)
node_rs = transformed * k

# --- Color: data density (log scale) ---
density = df['density'].values.astype(float)
log_density = np.log10(density.clip(1))
d_norm = Normalize(vmin=np.percentile(log_density, 2),
                   vmax=np.percentile(log_density, 98))

colors_list = [
    "#0a0a2e", "#1b3a8c", "#4361ee", "#4cc9f0",
    "#f0f0e0", "#ffd166", "#ef476f", "#9b2226",
]
cmap = LinearSegmentedColormap.from_list("density_heat", colors_list, N=256)

# Get RGB values for each station
normed = d_norm(log_density)
rgba = cmap(normed)  # shape (n, 4)

# --- Fibonacci sunflower layout ---
golden_angle = np.pi * (3 - np.sqrt(5))
R = 25.0
theta = np.arange(n) * golden_angle
r_layout = R * np.sqrt(np.arange(n) / n)

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

# --- Export as compact JSON ---
# Each station: [x, y, radius, r, g, b, firstYear]
# Truncate floats to save space
stations = []
for i in range(n):
    stations.append([
        round(float(xs[i]), 4),
        round(float(ys[i]), 4),
        round(float(node_rs[i]), 5),
        int(rgba[i, 0] * 255),
        int(rgba[i, 1] * 255),
        int(rgba[i, 2] * 255),
        round(float(df.iloc[i]['first_year']), 2),
    ])

output = {
    "n": n,
    "layout_radius": float(R),
    "max_node_r": float(node_rs.max()),
    "year_min": round(float(df['first_year'].min()), 2),
    "year_max": round(float(df['first_year'].max()), 2),
    "stations": stations,
}

with open('stations_web.json', 'w') as f:
    json.dump(output, f, separators=(',', ':'))

import os
size_mb = os.path.getsize('stations_web.json') / 1024 / 1024
print(f"  Saved stations_web.json ({size_mb:.1f} MB, {n} stations)")
print(f"  Layout extent: {R}")
print(f"  Year range: {output['year_min']} - {output['year_max']}")
print(f"  Max node radius: {node_rs.max():.4f}")
print("Done!")
