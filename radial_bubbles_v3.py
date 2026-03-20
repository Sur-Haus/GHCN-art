"""
Radial bubble viz v3: Fibonacci spiral layout.
Oldest stations at center, newest at edge. Bubble size = total observations.
Uses sunflower/Fibonacci angular distribution for natural packing.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize, LinearSegmentedColormap

# --- Load data ---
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

# Node radius from total_rows (log scale)
log_rows = np.log10(df['total_rows'].values.astype(float).clip(1))
r_min_viz, r_max_viz = 0.015, 0.22
df['node_r'] = r_min_viz + (log_rows - log_rows.min()) / \
               (log_rows.max() - log_rows.min()) * (r_max_viz - r_min_viz)

# Sort oldest first
df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Fibonacci spiral layout ---
# Golden angle ensures each successive point is maximally distant angularly
golden_angle = np.pi * (3 - np.sqrt(5))  # ~137.5 degrees

# Radial distance: index-based sqrt scaling (sunflower pattern)
indices = np.arange(n)
theta = indices * golden_angle
# sqrt scaling gives uniform density
r = np.sqrt(indices / n) * 16.0

df['x'] = r * np.cos(theta)
df['y'] = r * np.sin(theta)

# --- Render ---
print("Rendering...")

temps = df['avg_tmax_c'].values.astype(float)
temp_norm = Normalize(vmin=-5, vmax=30)

colors_list = ["#0a0a3e", "#1a1a8e", "#4361ee", "#4cc9f0",
               "#f0f0f0", "#f8961e", "#f72585", "#7b2d8e"]
cmap = LinearSegmentedColormap.from_list("radial_thermal", colors_list, N=256)

fig, ax = plt.subplots(1, 1, figsize=(22, 22), facecolor='#050510')
ax.set_facecolor('#050510')

# Batch render: scatter for glow layer, then individual circles for bubbles
xs = df['x'].values
ys = df['y'].values
node_rs = df['node_r'].values

# Glow layer (fast scatter)
glow_sizes = (node_rs * 350)**2  # scatter size is in points^2
glow_colors = cmap(temp_norm(temps))
glow_colors[:, 3] = 0.06
ax.scatter(xs, ys, s=glow_sizes, c=glow_colors, edgecolors='none', zorder=1)

# Draw bubbles — sorted largest first so small ones sit on top
sort_idx = np.argsort(-node_rs)

for count, i in enumerate(sort_idx):
    x, y = xs[i], ys[i]
    nr = node_rs[i]
    color = cmap(temp_norm(temps[i]))

    alpha = 0.55 + 0.4 * (nr - r_min_viz) / (r_max_viz - r_min_viz)

    bubble = Circle((x, y), nr, facecolor=(*color[:3], alpha),
                    edgecolor=(*color[:3], 0.2), linewidth=0.15, zorder=2)
    ax.add_patch(bubble)

    # Specular highlight on larger bubbles
    if nr > 0.05:
        hl = Circle((x - nr * 0.25, y + nr * 0.25), nr * 0.22,
                     facecolor=(1, 1, 1, 0.06), edgecolor='none', zorder=3)
        ax.add_patch(hl)

    if (count + 1) % 5000 == 0:
        print(f"  Rendered {count+1}/{n}")

# Year rings
year_min = df['first_year'].min()
year_max = df['first_year'].max()
for year in [1800, 1850, 1900, 1950, 2000]:
    frac = (year - year_min) / (year_max - year_min)
    if frac > 0:
        # Find the index closest to this year fraction
        idx_at_year = int(frac * n)
        r_ring = np.sqrt(idx_at_year / n) * 16.0
        ring = Circle((0, 0), r_ring, facecolor='none',
                      edgecolor='#ffffff0a', linewidth=0.5, linestyle='--', zorder=0)
        ax.add_patch(ring)
        ax.text(r_ring * 0.707 + 0.2, r_ring * 0.707 + 0.2, str(year),
                fontsize=7, color='#ffffff15', fontfamily='monospace', zorder=4)

# Frame
extent = 16 + 1
ax.set_xlim(-extent, extent)
ax.set_ylim(-extent, extent)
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

fig.savefig('radial_bubbles_v3.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v3.png")

plt.close()
print("Done!")
