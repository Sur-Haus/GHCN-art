"""
Radial bubble viz v9:
- Conservative packing estimate to avoid post-hoc shrinking
- Bigger size range for visual clarity
- total_rows ^ 0.2
- Non-overlapping, full opacity, Fibonacci spiral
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

# --- Dot sizes: total_rows ^ 0.2, wider range ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.2
t_min, t_max = transformed.min(), transformed.max()
norm = (transformed - t_min) / (t_max - t_min)

r_min_viz = 0.018
r_max_viz = 0.18
node_rs = r_min_viz + norm * (r_max_viz - r_min_viz)

print(f"  Target radii: {node_rs.min():.4f} - {node_rs.max():.4f}")
print(f"  Max/median: {node_rs.max()/np.median(node_rs):.1f}x")

# --- Fibonacci spiral: area-based radial placement ---
# More conservative packing efficiency to avoid needing to shrink later
golden_angle = np.pi * (3 - np.sqrt(5))

gap = 0.006
areas_needed = np.pi * (node_rs + gap) ** 2
cum_area = np.cumsum(areas_needed)

# Use packing_efficiency = 0.55 (very conservative — guarantees no shrink)
packing_efficiency = 0.55
r_layout = np.sqrt(cum_area / (np.pi * packing_efficiency))

theta = np.arange(n) * golden_angle
xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

print(f"  Layout extent: {r_layout[-1]:.1f}")

# --- Verify ---
print("  Checking overlaps...")
coords = np.column_stack([xs, ys])
tree = cKDTree(coords)
dd, ii = tree.query(coords, k=2)
nn_dist = dd[:, 1]
neighbor_idx = ii[:, 1]
sum_radii = node_rs + node_rs[neighbor_idx]
overlap_ratio = sum_radii / nn_dist
max_overlap = overlap_ratio.max()
n_overlaps = np.sum(overlap_ratio > 1.0)
print(f"  Max overlap ratio: {max_overlap:.3f}")
print(f"  Overlapping pairs: {n_overlaps}")

if max_overlap > 1.0:
    shrink = 0.98 / max_overlap
    node_rs *= shrink
    print(f"  Shrunk by {shrink:.3f}")
else:
    # We have headroom — scale UP to use it
    grow = min(0.98 / max_overlap, 1.5)  # don't grow more than 50%
    node_rs *= grow
    print(f"  Headroom! Grew radii by {grow:.3f}x")

print(f"  Final radii: {node_rs.min():.5f} - {node_rs.max():.5f}")
print(f"  Final max/median: {node_rs.max()/np.median(node_rs):.1f}x")

# Final verify
sum_radii2 = node_rs + node_rs[ii[:, 1]]
print(f"  Verified max overlap: {(sum_radii2/nn_dist).max():.3f}")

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
        ax.text(0, r_ring + 0.15, str(year),
                fontsize=7, color='#ffffff12', fontfamily='monospace',
                ha='center', va='bottom', zorder=4)

max_extent = r_layout[-1] + node_rs.max() + 0.5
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

fig.savefig('radial_bubbles_v9.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v9.png")

plt.close()
print("Done!")
