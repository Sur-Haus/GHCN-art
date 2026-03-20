"""
Radial bubble viz v10:
- Standard Fibonacci sunflower layout (uniform density)
- Per-dot radius: scale desired size to fit LOCAL neighbor distance
- No global shrink — each dot uses its own available space
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.spatial import cKDTree

print("Loading station data...")
df = pd.read_parquet('us_stations_summary.parquet')

df = df[
    (df['latitude'].between(24, 50)) &
    (df['longitude'].between(-125, -66))
].copy()

df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + \
                   pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25

df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Desired relative sizes: total_rows ^ 0.2, normalized to [0,1] ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.2
t_min, t_max = transformed.min(), transformed.max()
desired_norm = (transformed - t_min) / (t_max - t_min)  # 0 to 1

# Map to a ratio range: smallest dot = 0.25x, largest = 1.0x of available space
ratio_min, ratio_max = 0.25, 1.0
size_ratios = ratio_min + desired_norm * (ratio_max - ratio_min)

print(f"  Size ratios: {size_ratios.min():.2f} - {size_ratios.max():.2f}")
print(f"  Max/min ratio: {size_ratios.max()/size_ratios.min():.1f}x")

# --- Standard Fibonacci sunflower layout ---
golden_angle = np.pi * (3 - np.sqrt(5))
theta = np.arange(n) * golden_angle
R = 25.0  # overall radius
r_layout = R * np.sqrt(np.arange(n) / n)

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

# --- Compute local available space per dot ---
print("  Computing local neighbor distances...")
coords = np.column_stack([xs, ys])
tree = cKDTree(coords)

# Get distances to k nearest neighbors (more than 2 for robust estimate)
k = 6
dd, ii = tree.query(coords, k=k)
# Nearest neighbor distance (column 0 is self)
nn_dists = dd[:, 1]

# Each dot's max possible radius if all neighbors were equally sized:
# r_i + r_neighbor <= nn_dist → if equal: r_max = nn_dist / 2
# But neighbors have different sizes. Use an iterative approach:
# Start with max_r = nn_dist * 0.45 (leave margin for neighbor's radius)
# Then apply the size_ratio to get actual radius

max_available = nn_dists * 0.42  # conservative: 42% of nn distance
node_rs = max_available * size_ratios

print(f"  Node radii: {node_rs.min():.5f} - {node_rs.max():.5f}")
print(f"  Median: {np.median(node_rs):.5f}")
print(f"  Max/median: {node_rs.max()/np.median(node_rs):.1f}x")

# --- Verify no overlaps ---
print("  Verifying...")
sum_radii = node_rs + node_rs[ii[:, 1]]
overlap_ratio = sum_radii / nn_dists
max_overlap = overlap_ratio.max()
n_overlaps = np.sum(overlap_ratio > 1.0)
print(f"  Max overlap ratio: {max_overlap:.3f}")
print(f"  Overlapping pairs: {n_overlaps}")

if max_overlap > 1.0:
    # Shouldn't happen with 0.42 factor, but just in case
    shrink = 0.98 / max_overlap
    node_rs *= shrink
    print(f"  Safety shrink: {shrink:.3f}")

# --- Render ---
print("\nRendering...")

base_color = (0.85, 0.82, 0.75)

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

sort_idx = np.argsort(-node_rs)

for count, i in enumerate(sort_idx):
    x, y = xs[i], ys[i]
    nr = node_rs[i]

    bubble = Circle((x, y), nr,
                    facecolor=base_color,
                    edgecolor=(0.25, 0.24, 0.22, 0.35),
                    linewidth=0.05, zorder=2)
    ax.add_patch(bubble)

    if (count + 1) % 10000 == 0:
        print(f"  Rendered {count+1}/{n}")

# Year rings
year_min = df['first_year'].min()
year_max = df['first_year'].max()
for year in [1800, 1850, 1900, 1950, 2000]:
    frac = (year - year_min) / (year_max - year_min)
    if frac > 0:
        idx_at_year = min(int(frac * n), n - 1)
        r_ring = r_layout[idx_at_year]
        ring = Circle((0, 0), r_ring, facecolor='none',
                      edgecolor='#ffffff08', linewidth=0.4, linestyle='--', zorder=0)
        ax.add_patch(ring)
        ax.text(0, r_ring + 0.1, str(year),
                fontsize=7, color='#ffffff12', fontfamily='monospace',
                ha='center', va='bottom', zorder=4)

max_extent = R + 1
ax.set_xlim(-max_extent, max_extent)
ax.set_ylim(-max_extent, max_extent)
ax.set_aspect('equal')
ax.axis('off')

ax.text(0.5, 0.012,
        "US WEATHER OBSERVATION STATIONS  ·  1763 – 2021",
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=12, color='#ffffff18', fontfamily='monospace',
        fontweight='light')

legend_text = (
    f"{n:,} stations\n"
    f"center → first observation 1763\n"
    f"edge → first observation 2021\n"
    f"dot size → total data records"
)
ax.text(0.01, 0.98, legend_text,
        transform=ax.transAxes, ha='left', va='top',
        fontsize=7.5, color='#ffffff12', fontfamily='monospace',
        linespacing=1.6)

plt.tight_layout(pad=0)

fig.savefig('radial_bubbles_v10.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v10.png")

plt.close()
print("Done!")
