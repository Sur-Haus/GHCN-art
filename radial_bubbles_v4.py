"""
Radial bubble viz v4: Dramatic size range, sparser outer ring.
Oldest at center (big bubbles, they have the most data).
Newest at edge (small dots, less history).
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize, LinearSegmentedColormap

print("Loading station data...")
df = pd.read_parquet('us_stations_summary.parquet')

df = df[
    (df['latitude'].between(24, 50)) &
    (df['longitude'].between(-125, -66)) &
    (df['avg_tmax_c'].notna()) &
    (df['avg_tmax_c'].between(-30, 55))
].copy()

df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + \
                   pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25

# Node radius from total_rows — use power scale for much wider spread
log_rows = np.log10(df['total_rows'].values.astype(float).clip(1))
row_norm = (log_rows - log_rows.min()) / (log_rows.max() - log_rows.min())
# Power curve: emphasize the big stations
r_min_viz, r_max_viz = 0.02, 0.55
df['node_r'] = r_min_viz + (row_norm ** 1.5) * (r_max_viz - r_min_viz)

# Sort oldest first
df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Fibonacci spiral layout ---
golden_angle = np.pi * (3 - np.sqrt(5))

indices = np.arange(n)
theta = indices * golden_angle
# Increase spacing toward edge to avoid overcrowding outer ring
r = np.sqrt(indices / n) * 22.0

# Scale spacing by node size — bigger nodes push further apart
# Add cumulative radius contribution
cumulative_r = np.cumsum(df['node_r'].values) * 0.02
r = r + cumulative_r

df['x'] = r * np.cos(theta)
df['y'] = r * np.sin(theta)

# --- Render ---
print("Rendering...")

temps = df['avg_tmax_c'].values.astype(float)
temp_norm = Normalize(vmin=-5, vmax=30)

colors_list = ["#0a0a3e", "#1a1a8e", "#4361ee", "#4cc9f0",
               "#e8e8f0", "#f8961e", "#f72585", "#7b2d8e"]
cmap = LinearSegmentedColormap.from_list("radial_thermal", colors_list, N=256)

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#050510')
ax.set_facecolor('#050510')

xs = df['x'].values
ys = df['y'].values
node_rs = df['node_r'].values

# Glow layer via scatter (fast)
glow_sizes = (node_rs * 300)**2
glow_colors = cmap(temp_norm(temps))
glow_colors[:, 3] = 0.04
ax.scatter(xs, ys, s=glow_sizes, c=glow_colors, edgecolors='none', zorder=1)

# Draw bubbles — largest first
sort_idx = np.argsort(-node_rs)

for count, i in enumerate(sort_idx):
    x, y = xs[i], ys[i]
    nr = node_rs[i]
    color = cmap(temp_norm(temps[i]))

    alpha = 0.4 + 0.5 * ((nr - r_min_viz) / (r_max_viz - r_min_viz)) ** 0.5

    bubble = Circle((x, y), nr, facecolor=(*color[:3], alpha),
                    edgecolor=(*color[:3], 0.15), linewidth=0.15, zorder=2)
    ax.add_patch(bubble)

    # Specular on bigger bubbles
    if nr > 0.08:
        hl = Circle((x - nr * 0.25, y + nr * 0.22), nr * 0.2,
                     facecolor=(1, 1, 1, 0.05), edgecolor='none', zorder=3)
        ax.add_patch(hl)

    if (count + 1) % 5000 == 0:
        print(f"  Rendered {count+1}/{n}")

# Year rings
year_min = df['first_year'].min()
year_max = df['first_year'].max()
for year in [1800, 1850, 1900, 1950, 2000]:
    frac = (year - year_min) / (year_max - year_min)
    if frac > 0:
        idx_at_year = int(frac * n)
        r_ring = r[min(idx_at_year, n-1)]
        ring = Circle((0, 0), r_ring, facecolor='none',
                      edgecolor='#ffffff08', linewidth=0.4, linestyle='--', zorder=0)
        ax.add_patch(ring)
        ax.text(r_ring * 0.707 + 0.3, r_ring * 0.707 + 0.3, str(year),
                fontsize=7, color='#ffffff12', fontfamily='monospace', zorder=4)

# Auto-frame
max_extent = np.max(np.sqrt(xs**2 + ys**2) + node_rs) + 1
ax.set_xlim(-max_extent, max_extent)
ax.set_ylim(-max_extent, max_extent)
ax.set_aspect('equal')
ax.axis('off')

ax.text(0.5, 0.012,
        "US WEATHER STATIONS  ·  RADIAL TIME  ·  1763–2021",
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=11, color='#ffffff25', fontfamily='monospace',
        fontweight='light')

legend_text = (
    f"{n:,} stations\n"
    f"center → oldest (1763)\n"
    f"edge → newest (2021)\n"
    f"bubble size → total observations\n"
    f"color → avg max temperature"
)
ax.text(0.01, 0.98, legend_text,
        transform=ax.transAxes, ha='left', va='top',
        fontsize=7, color='#ffffff18', fontfamily='monospace',
        linespacing=1.6)

plt.tight_layout(pad=0)

fig.savefig('radial_bubbles_v4.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v4.png")

plt.close()
print("Done!")
