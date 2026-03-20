"""
Radial bubble viz v5: Cleaner rendering, dramatic center.
Kill the glow wash. Let individual bubbles read clearly.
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

# Size: power scale with dramatic range
log_rows = np.log10(df['total_rows'].values.astype(float).clip(1))
row_norm = (log_rows - log_rows.min()) / (log_rows.max() - log_rows.min())
r_min_viz, r_max_viz = 0.012, 0.6
df['node_r'] = r_min_viz + (row_norm ** 2.0) * (r_max_viz - r_min_viz)

# Sort oldest first
df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Fibonacci spiral layout with size-aware spacing ---
golden_angle = np.pi * (3 - np.sqrt(5))
indices = np.arange(n)
theta = indices * golden_angle

# Base radial distance
r_base = np.sqrt(indices / n) * 20.0

# Push outward cumulatively based on node sizes
node_rs = df['node_r'].values
cumulative_push = np.cumsum(node_rs) * 0.025
r = r_base + cumulative_push

df['x'] = r * np.cos(theta)
df['y'] = r * np.sin(theta)

# --- Render ---
print("Rendering...")

temps = df['avg_tmax_c'].values.astype(float)
temp_norm = Normalize(vmin=-5, vmax=30)

# Richer colormap with more contrast on dark background
colors_list = ["#0d1b4a", "#1b3a8c", "#4895ef", "#56cfe1",
               "#f0f0e8", "#ffd166", "#ef476f", "#9b2226"]
cmap = LinearSegmentedColormap.from_list("thermal_v5", colors_list, N=256)

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

xs = df['x'].values
ys = df['y'].values

# Draw largest first so small ones sit on top
sort_idx = np.argsort(-node_rs)

for count, i in enumerate(sort_idx):
    x, y = xs[i], ys[i]
    nr = node_rs[i]
    color = cmap(temp_norm(temps[i]))

    # Subtle glow only on bigger bubbles
    if nr > 0.05:
        glow = Circle((x, y), nr * 1.8,
                       facecolor=(*color[:3], 0.03),
                       edgecolor='none', zorder=1)
        ax.add_patch(glow)

    # Main bubble
    alpha = 0.5 + 0.45 * ((nr - r_min_viz) / (r_max_viz - r_min_viz)) ** 0.3
    bubble = Circle((x, y), nr,
                    facecolor=(*color[:3], alpha),
                    edgecolor=(*color[:3], 0.3),
                    linewidth=0.2, zorder=2)
    ax.add_patch(bubble)

    # Specular highlight on bigger bubbles
    if nr > 0.06:
        hl = Circle((x - nr * 0.22, y + nr * 0.22), nr * 0.18,
                     facecolor=(1, 1, 1, 0.08), edgecolor='none', zorder=3)
        ax.add_patch(hl)

    if (count + 1) % 5000 == 0:
        print(f"  Rendered {count+1}/{n}")

# Year rings
year_min = df['first_year'].min()
year_max = df['first_year'].max()
for year in [1800, 1850, 1900, 1950, 2000]:
    frac = (year - year_min) / (year_max - year_min)
    if frac > 0:
        idx_at_year = min(int(frac * n), n - 1)
        r_ring = r[idx_at_year]
        ring = Circle((0, 0), r_ring, facecolor='none',
                      edgecolor='#ffffff06', linewidth=0.4, linestyle='--', zorder=0)
        ax.add_patch(ring)
        # Place label at top of ring
        ax.text(0, r_ring + 0.3, str(year),
                fontsize=7, color='#ffffff10', fontfamily='monospace',
                ha='center', va='bottom', zorder=4)

# Frame
max_extent = np.max(np.sqrt(xs**2 + ys**2) + node_rs) + 1.5
ax.set_xlim(-max_extent, max_extent)
ax.set_ylim(-max_extent, max_extent)
ax.set_aspect('equal')
ax.axis('off')

ax.text(0.5, 0.012,
        "US WEATHER STATIONS  ·  RADIAL TIME  ·  1763 – 2021",
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=12, color='#ffffff20', fontfamily='monospace',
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
        fontsize=7.5, color='#ffffff15', fontfamily='monospace',
        linespacing=1.6)

plt.tight_layout(pad=0)

fig.savefig('radial_bubbles_v5.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v5.png")

fig.savefig('radial_bubbles_v5.svg', format='svg',
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v5.svg")

plt.close()
print("Done!")
