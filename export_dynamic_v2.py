"""
Export dynamic animation data matching EXACTLY the v20 visual parameters.
Key difference from previous: use the median-relative scaling (k = 0.05/median)
and R=25 layout, matching what produced the good-looking static renders.
"""

import numpy as np
import pandas as pd
import json
from matplotlib.colors import Normalize, LinearSegmentedColormap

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

# Sort by first_obs (oldest first) — matches v20
summary['first_year_frac'] = pd.to_datetime(summary['first_obs']).dt.year + \
                              pd.to_datetime(summary['first_obs']).dt.dayofyear / 365.25
summary = summary.sort_values('first_year_frac').reset_index(drop=True)
n = len(summary)

# === LAYOUT: exact v20 Fibonacci sunflower ===
golden_angle = np.pi * (3 - np.sqrt(5))
R = 25.0  # v20 uses R=25
theta = np.arange(n) * golden_angle
r_layout = R * np.sqrt(np.arange(n) / n)
x_pos = r_layout * np.cos(theta)
y_pos = r_layout * np.sin(theta)

# === RADIUS SCALING: exact v20 formula ===
# v20: transformed = raw^0.6, k = 0.05 / median(transformed), radius = transformed * k
# For dynamic: we apply the SAME k factor, but to cumulative rows at each year
POWER = 0.6
raw_total = summary['total_rows'].values.astype(float).clip(1)
transformed_total = raw_total ** POWER
k = 0.05 / np.median(transformed_total)
# Verify: final radii should match v20
final_radii = transformed_total * k
print(f"  Final radii: min={final_radii.min():.6f}, median={np.median(final_radii):.4f}, max={final_radii.max():.4f}")
print(f"  Ratio max/min: {final_radii.max()/final_radii.min():.0f}x")

# === COLOR: exact v20 formula ===
# v20: density = total_rows / span_years, log10, normalize to [2nd, 98th] percentile
# For dynamic: compute density at each year = cumulative_rows / years_active_so_far
# Apply same log10 + percentile normalization
# We need to compute the percentile bounds from the FINAL density values to match v20
first_dt = pd.to_datetime(summary['first_obs'])
last_dt = pd.to_datetime(summary['last_obs'])
span_years = (last_dt - first_dt).dt.days / 365.25
final_density = summary['total_rows'].values / span_years.values.clip(0.1)
log_final_density = np.log10(np.clip(final_density, 1, None))
d_vmin = float(np.percentile(log_final_density, 2))
d_vmax = float(np.percentile(log_final_density, 98))
print(f"  Density color range (log10): {d_vmin:.2f} - {d_vmax:.2f}")

# Colormap (exact v20)
colors_list = ["#0a0a2e", "#1b3a8c", "#4361ee", "#4cc9f0",
               "#f0f0e0", "#ffd166", "#ef476f", "#9b2226"]
cmap = LinearSegmentedColormap.from_list("density_heat", colors_list, N=256)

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

        # Radius at each year: same formula as v20
        radii = (cum_rows.astype(float) ** POWER) * k

        # Density at each year: cumulative_rows / years_active
        density_per_yr = cum_rows / years_active
        # Convert density to color (r,g,b)
        log_dens = np.log10(np.clip(density_per_yr, 1, None))
        normed = np.clip((log_dens - d_vmin) / (d_vmax - d_vmin), 0, 1)
        rgba = cmap(normed)  # (n_years, 4)
        colors_rgb = (rgba[:, :3] * 255).astype(int)

        yr_offsets = (years - first_year).tolist()
        radii_q = [int(round(rv * 10000)) for rv in radii]  # 4 decimal places
        colors_packed = [[int(c[0]), int(c[1]), int(c[2])] for c in colors_rgb]

        stations.append([sx, sy, first_year, yr_offsets, radii_q, colors_packed])
    else:
        # Minimal station
        c = cmap(0.0)
        rgb = [int(c[0]*255), int(c[1]*255), int(c[2]*255)]
        stations.append([sx, sy, first_year, [0], [int(round(final_radii.min() * 10000))], [rgb]])

    if (i + 1) % 10000 == 0:
        print(f"  {i+1}/{n}")

output = {
    's': stations,
    'yr': [1763, 2021],
    'R': R,
    'maxR': float(final_radii.max()),
}

print("Writing JSON...")
with open('web/animation_data_dynamic.json', 'w') as f:
    json.dump(output, f, separators=(',', ':'))

import os
size_mb = os.path.getsize('web/animation_data_dynamic.json') / 1e6
print(f"  Saved: {size_mb:.1f} MB")
print("Done!")
