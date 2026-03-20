"""
Export dynamic animation data in a compact format.
Instead of per-year JSON objects, use arrays with delta encoding.

Format per station: [x, y, firstYear, [year_offsets], [radii], [densities]]
- year_offsets: years relative to firstYear (saves digits)
- radii/densities: quantized to reduce precision
"""

import numpy as np
import pandas as pd
import json

print("Loading data...")
summary = pd.read_parquet('us_stations_summary.parquet')
yearly = pd.read_parquet('station_yearly_counts.parquet')

summary = summary[
    (summary['latitude'].between(24, 50)) &
    (summary['longitude'].between(-125, -66))
].copy()

us_ids = set(summary['id'].values)
yearly = yearly[yearly['id'].isin(us_ids)].copy()
print(f"  {len(summary)} US stations, {len(yearly)} yearly records")

# Sort by first_obs
summary['first_year_frac'] = pd.to_datetime(summary['first_obs']).dt.year + \
                              pd.to_datetime(summary['first_obs']).dt.dayofyear / 365.25
summary = summary.sort_values('first_year_frac').reset_index(drop=True)
n = len(summary)

# Fibonacci spiral layout
golden_angle = np.pi * (3 - np.sqrt(5))
indices = np.arange(n)
theta = indices * golden_angle
r_base = np.sqrt(indices / n) * 20.0

raw_total = summary['total_rows'].values.astype(float).clip(1)
max_radii = raw_total ** 0.8
max_radii_norm = (max_radii - max_radii.min()) / (max_radii.max() - max_radii.min())
r_min_viz, r_max_viz = 0.003, 0.5
max_node_radii = r_min_viz + max_radii_norm * (r_max_viz - r_min_viz)
cumulative_push = np.cumsum(max_node_radii) * 0.025
r = r_base + cumulative_push
x_pos = r * np.cos(theta)
y_pos = r * np.sin(theta)

# Power transform params
power_min = 1.0 ** 0.8  # min possible cum_rows = 1
power_max = raw_total.max() ** 0.8

# Group yearly data
yearly_sorted = yearly.sort_values(['id', 'year'])
yearly_grouped = {sid: grp[['year', 'row_count']].values
                  for sid, grp in yearly_sorted.groupby('id')}

print("Building compact format...")

stations = []
all_densities = []

for i in range(n):
    sid = summary.iloc[i]['id']
    first_year = int(pd.to_datetime(summary.iloc[i]['first_obs']).year)

    sx = round(float(x_pos[i]), 2)
    sy = round(float(y_pos[i]), 2)

    if sid in yearly_grouped:
        data = yearly_grouped[sid]
        years = data[:, 0].astype(int)
        counts = data[:, 1].astype(int)

        # Cumulative
        cum_rows = np.cumsum(counts)
        years_active = np.arange(1, len(years) + 1)
        densities = cum_rows / years_active

        # Radius from cumulative rows
        r_vals = cum_rows.astype(float) ** 0.8
        r_norms = (r_vals - power_min) / (power_max - power_min)
        radii = r_min_viz + r_norms * (r_max_viz - r_min_viz)

        all_densities.extend(densities.tolist())

        # Compact: year offsets from first_year, quantized radius (x1000), quantized density (x10)
        yr_offsets = (years - first_year).tolist()
        radii_q = [int(round(rv * 1000)) for rv in radii]  # 0.003 -> 3, 0.5 -> 500
        dens_q = [int(round(d)) for d in densities]  # integer rows/year is fine

        stations.append([sx, sy, first_year, yr_offsets, radii_q, dens_q])
    else:
        stations.append([sx, sy, first_year, [0], [int(round(r_min_viz * 1000))], [1]])

    if (i + 1) % 10000 == 0:
        print(f"  {i+1}/{n}")

all_densities = np.array(all_densities)
dens_5 = float(np.percentile(all_densities, 5))
dens_95 = float(np.percentile(all_densities, 95))
print(f"  Density range for color: {dens_5:.0f} - {dens_95:.0f}")

output = {
    's': stations,  # short key
    'yr': [1763, 2021],
    'dr': [dens_5, dens_95],  # density range for color normalization
}

print("Writing JSON...")
with open('web/animation_data_dynamic.json', 'w') as f:
    json.dump(output, f, separators=(',', ':'))

import os
size_mb = os.path.getsize('web/animation_data_dynamic.json') / 1e6
print(f"  Saved: {size_mb:.1f} MB")
print("Done!")
