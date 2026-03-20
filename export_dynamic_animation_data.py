"""
Export dynamic animation data: per-station position + per-year cumulative rows & density.
The web animation will interpolate these to show circles growing and colors shifting.

Output format: a JSON with:
  - stations: [{x, y, firstYear, lastYear, yearlyData: {year: [cumRows, density]}}]
  - We only include US continental stations
  - yearlyData is sparse: only years with observations
"""

import numpy as np
import pandas as pd
import json
import struct

print("Loading data...")
summary = pd.read_parquet('us_stations_summary.parquet')
yearly = pd.read_parquet('station_yearly_counts.parquet')

# Filter to continental US
summary = summary[
    (summary['latitude'].between(24, 50)) &
    (summary['longitude'].between(-125, -66))
].copy()

us_ids = set(summary['id'].values)
yearly = yearly[yearly['id'].isin(us_ids)].copy()

print(f"  {len(summary)} US stations, {len(yearly)} yearly records")

# Sort summary by first_obs (oldest first)
summary['first_year_frac'] = pd.to_datetime(summary['first_obs']).dt.year + \
                              pd.to_datetime(summary['first_obs']).dt.dayofyear / 365.25
summary = summary.sort_values('first_year_frac').reset_index(drop=True)
n = len(summary)

# --- Fibonacci spiral layout (same as current viz) ---
golden_angle = np.pi * (3 - np.sqrt(5))
indices = np.arange(n)
theta = indices * golden_angle
r_base = np.sqrt(indices / n) * 20.0

# We need to compute max possible radius per station for spacing
# Max radius uses the station's total_rows with power 0.8
raw_total = summary['total_rows'].values.astype(float).clip(1)
max_radii = raw_total ** 0.8
max_radii_norm = (max_radii - max_radii.min()) / (max_radii.max() - max_radii.min())
r_min_viz, r_max_viz = 0.003, 0.5
max_node_radii = r_min_viz + max_radii_norm * (r_max_viz - r_min_viz)

cumulative_push = np.cumsum(max_node_radii) * 0.025
r = r_base + cumulative_push

x = r * np.cos(theta)
y = r * np.sin(theta)

# --- Build per-station yearly cumulative data ---
print("Computing per-station yearly dynamics...")

# Group yearly data by station
yearly_grouped = yearly.groupby('id')

# Build station index
station_data = []
id_to_idx = {sid: i for i, sid in enumerate(summary['id'].values)}

# Pre-compute the power transform parameters
# We need raw row_count -> radius mapping that matches the static viz
total_min_raw = raw_total.min()
total_max_raw = raw_total.max()
power_min = total_min_raw ** 0.8
power_max = total_max_raw ** 0.8

for i, row in summary.iterrows():
    sid = row['id']
    first_year = int(pd.to_datetime(row['first_obs']).year)
    last_year = int(pd.to_datetime(row['last_obs']).year)

    station_entry = {
        'x': round(float(x[i]), 3),
        'y': round(float(y[i]), 3),
        'fy': first_year,  # firstYear
    }

    # Get yearly row counts for this station
    if sid in yearly_grouped.groups:
        grp = yearly_grouped.get_group(sid).sort_values('year')
        years = grp['year'].values
        counts = grp['row_count'].values

        # Build cumulative data: for each year, cumulative rows and density
        cum_rows = 0
        years_active = 0
        yearly_entries = {}

        for yr, cnt in zip(years, counts):
            cum_rows += int(cnt)
            years_active += 1
            density = cum_rows / years_active  # avg rows per year so far

            # Compute radius from cumulative rows using same transform
            r_val = float(cum_rows) ** 0.8
            r_norm = (r_val - power_min) / (power_max - power_min)
            radius = r_min_viz + r_norm * (r_max_viz - r_min_viz)

            # Compute color value (density normalized) — we'll send raw density
            # and let JS map to colormap
            yearly_entries[int(yr)] = [round(radius, 4), round(density, 1)]

        station_entry['yd'] = yearly_entries  # yearlyData
    else:
        # Station has no yearly data (shouldn't happen but safety)
        station_entry['yd'] = {first_year: [r_min_viz, 0]}

    station_data.append(station_entry)

    if (i + 1) % 10000 == 0:
        print(f"  Processed {i+1}/{n}")

# Compute density range for color normalization
all_densities = []
for s in station_data:
    for yr, (rad, dens) in s['yd'].items():
        all_densities.append(dens)
all_densities = np.array(all_densities)

print(f"\nDensity stats:")
print(f"  min: {all_densities.min():.1f}")
print(f"  median: {np.median(all_densities):.1f}")
print(f"  95th: {np.percentile(all_densities, 95):.1f}")
print(f"  max: {all_densities.max():.1f}")

# Export
output = {
    'stations': station_data,
    'yearRange': [1763, 2021],
    'densityRange': [float(np.percentile(all_densities, 5)),
                     float(np.percentile(all_densities, 95))],
    'rMin': r_min_viz,
    'rMax': r_max_viz,
}

print(f"\nWriting JSON...")
with open('web/animation_data_dynamic.json', 'w') as f:
    json.dump(output, f, separators=(',', ':'))

import os
size_mb = os.path.getsize('web/animation_data_dynamic.json') / 1e6
print(f"  Saved animation_data_dynamic.json ({size_mb:.1f} MB)")
print("Done!")
