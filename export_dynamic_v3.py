"""
Export dynamic animation data — compact format with v20 radius formula.
Power 0.8, median-relative scaling (k = 0.05/median), R=25 layout.
Colors: send density integers, compute colors in JS (saves ~50% file size).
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

summary['first_year_frac'] = pd.to_datetime(summary['first_obs']).dt.year + \
                              pd.to_datetime(summary['first_obs']).dt.dayofyear / 365.25
summary = summary.sort_values('first_year_frac').reset_index(drop=True)
n = len(summary)

# === LAYOUT: v20 Fibonacci sunflower, R=25 ===
golden_angle = np.pi * (3 - np.sqrt(5))
R = 25.0
theta = np.arange(n) * golden_angle
r_layout = R * np.sqrt(np.arange(n) / n)
x_pos = r_layout * np.cos(theta)
y_pos = r_layout * np.sin(theta)

# === RADIUS: v20 formula with power 0.8 ===
POWER = 0.8
raw_total = summary['total_rows'].values.astype(float).clip(1)
transformed_total = raw_total ** POWER
k = 0.05 / np.median(transformed_total)
final_radii = transformed_total * k
print(f"  k={k:.8f}")
print(f"  Final radii: min={final_radii.min():.6f}, median={np.median(final_radii):.4f}, max={final_radii.max():.4f}")

# === COLOR: density percentile bounds (for JS to use) ===
first_dt = pd.to_datetime(summary['first_obs'])
last_dt = pd.to_datetime(summary['last_obs'])
span_years = (last_dt - first_dt).dt.days / 365.25
final_density = summary['total_rows'].values / span_years.values.clip(0.1)
log_final_density = np.log10(np.clip(final_density, 1, None))
d_vmin = float(np.percentile(log_final_density, 2))
d_vmax = float(np.percentile(log_final_density, 98))
print(f"  Density color range (log10): {d_vmin:.3f} - {d_vmax:.3f}")

# === BUILD PER-STATION YEARLY DATA ===
print("Building per-station yearly dynamics...")
yearly_sorted = yearly.sort_values(['id', 'year'])
yearly_grouped = {sid: grp[['year', 'row_count']].values
                  for sid, grp in yearly_sorted.groupby('id')}

stations = []
for i in range(n):
    sid = summary.iloc[i]['id']
    first_year = int(pd.to_datetime(summary.iloc[i]['first_obs']).year)

    sx = round(float(x_pos[i]), 3)
    sy = round(float(y_pos[i]), 3)

    if sid in yearly_grouped:
        data = yearly_grouped[sid]
        years = data[:, 0].astype(int)
        counts = data[:, 1].astype(int)

        cum_rows = np.cumsum(counts)
        years_active = np.arange(1, len(years) + 1)

        # Radius: same k factor as v20
        radii = (cum_rows.astype(float) ** POWER) * k

        # Density: cumulative rows / years active (as integer, compact)
        density_per_yr = (cum_rows / years_active).astype(int)

        yr_offsets = (years - first_year).tolist()
        radii_q = [int(round(rv * 10000)) for rv in radii]  # quantize to 4 decimals
        dens_q = density_per_yr.tolist()

        stations.append([sx, sy, first_year, yr_offsets, radii_q, dens_q])
    else:
        stations.append([sx, sy, first_year, [0], [int(round(final_radii.min() * 10000))], [1]])

    if (i + 1) % 10000 == 0:
        print(f"  {i+1}/{n}")

output = {
    's': stations,
    'yr': [1763, 2021],
    'R': R,
    'maxR': round(float(final_radii.max()), 4),
    'dMin': round(d_vmin, 3),  # log10 density percentile bounds for color
    'dMax': round(d_vmax, 3),
    'k': k,  # for reference
}

print("Writing JSON...")
with open('web/animation_data_dynamic.json', 'w') as f:
    json.dump(output, f, separators=(',', ':'))

import os
size_mb = os.path.getsize('web/animation_data_dynamic.json') / 1e6
print(f"  Saved: {size_mb:.1f} MB")
print("Done!")
