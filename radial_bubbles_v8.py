"""
Radial bubble viz v8:
- Fix dot sizes first at visible values, then build spiral to fit
- total_rows ^ 0.2 for size
- Non-overlapping, full opacity
- Fibonacci spiral with size-aware radial placement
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

# --- Fix dot sizes at visible values ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.2
t_min, t_max = transformed.min(), transformed.max()
norm = (transformed - t_min) / (t_max - t_min)

# These are FINAL pixel-meaningful sizes (in plot units)
# At 250 dpi, 24-inch canvas, if extent ~30 → 1 unit ≈ 100px
# So 0.015 = 3px diameter (tiny dot), 0.12 = 24px diameter (clearly visible)
r_min_viz = 0.015
r_max_viz = 0.12
node_rs = r_min_viz + norm * (r_max_viz - r_min_viz)

print(f"  Fixed radii: {node_rs.min():.4f} - {node_rs.max():.4f}")
print(f"  Max/median: {node_rs.max()/np.median(node_rs):.1f}x")

# --- Build spiral: place each dot along Fibonacci angles, ---
# --- advancing radially just enough to avoid its predecessor ---

golden_angle = np.pi * (3 - np.sqrt(5))

xs = np.zeros(n)
ys = np.zeros(n)
gap = 0.005  # minimum edge-to-edge gap

# For the first dot, place at origin
xs[0] = 0.0
ys[0] = 0.0

# Build a KDTree incrementally is too slow for 68K.
# Instead: use the Fibonacci sunflower but inflate the radius
# to account for variable dot sizes.
#
# Standard sunflower: r_i = c * sqrt(i)
# We want spacing ~ (node_r[i] + node_r[neighbor]) + gap
# In sunflower, neighbor distance ~ c * 0.5 / sqrt(i) * sqrt(i) ~ c / sqrt(n) * const
# Average nn distance = c * sqrt(pi/n) (approximately)
# For non-overlap: c * sqrt(pi/n) >= 2 * max_r + gap
# So c >= (2 * max_r + gap) / sqrt(pi/n)

# But we want VARIABLE sizes. Use a modified sunflower where
# each point's radial position is inflated by cumulative area.

# Approach: accumulate area, place each point at radius = sqrt(cumulative_area / pi)
# This guarantees roughly equal local density everywhere,
# but density adapts to dot sizes.

# Area each dot needs (circle + half the gap ring around it)
areas_needed = np.pi * (node_rs + gap) ** 2

# Cumulative area → radius of circle containing that much area
cum_area = np.cumsum(areas_needed)
# Packing efficiency of sunflower ≈ 0.82 (not perfect packing)
packing_efficiency = 0.78
r_layout = np.sqrt(cum_area / (np.pi * packing_efficiency))

theta = np.arange(n) * golden_angle

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

print(f"  Layout extent: {r_layout[-1]:.1f}")

# --- Verify overlaps with KDTree ---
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

# If still overlapping, scale down radii
if max_overlap > 1.0:
    shrink = 0.98 / max_overlap
    node_rs = node_rs * shrink
    print(f"  Shrunk radii by {shrink:.3f}")
    print(f"  New range: {node_rs.min():.5f} - {node_rs.max():.5f}")
    print(f"  New max/median: {node_rs.max()/np.median(node_rs):.1f}x")

    # Re-verify
    sum_radii2 = node_rs + node_rs[ii[:, 1]]
    print(f"  Verified max overlap: {(sum_radii2/nn_dist).max():.3f}")

# --- Render ---
print("\nRendering...")

base_color = (0.85, 0.82, 0.75)

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

# Draw largest first
sort_idx = np.argsort(-node_rs)

for count, i in enumerate(sort_idx):
    x, y = xs[i], ys[i]
    nr = node_rs[i]

    bubble = Circle((x, y), nr,
                    facecolor=base_color,
                    edgecolor=(0.25, 0.24, 0.22, 0.4),
                    linewidth=0.06, zorder=2)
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

# Frame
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

fig.savefig('radial_bubbles_v8.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v8.png")

plt.close()
print("Done!")
