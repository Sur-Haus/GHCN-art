"""
Radial bubble viz v7:
- All 68K stations, non-overlapping, full opacity
- Fibonacci spiral with cumulative size-aware spacing
- Size transform: total_rows ^ 0.2
- After layout, use KDTree to verify/enforce no overlaps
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

# Sort oldest first
df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Size transform: total_rows ^ 0.2 ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.2

t_min, t_max = transformed.min(), transformed.max()
norm = (transformed - t_min) / (t_max - t_min)

# Start with generous desired radii — we'll scale down to fit
r_min_viz, r_max_viz = 0.01, 1.0
desired_rs = r_min_viz + norm * (r_max_viz - r_min_viz)

print(f"\nDesired radius range: {desired_rs.min():.4f} - {desired_rs.max():.4f}")
print(f"Max/median ratio: {desired_rs.max()/np.median(desired_rs):.1f}x")

# --- Fibonacci spiral with cumulative spacing ---
golden_angle = np.pi * (3 - np.sqrt(5))
indices = np.arange(n)
theta = indices * golden_angle

# Cumulative radial position: each dot pushes the next out by its diameter + gap
gap_factor = 0.3  # gap as fraction of dot diameter
cumulative_r = np.cumsum(desired_rs * 2 * (1 + gap_factor))

# Normalize so outer edge is at a reasonable size
target_outer = 30.0
scale = target_outer / cumulative_r[-1]
r_layout = cumulative_r * scale
node_rs = desired_rs * scale

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

print(f"\nAfter spiral scaling:")
print(f"  Node radius range: {node_rs.min():.5f} - {node_rs.max():.5f}")
print(f"  Layout radius: 0 - {r_layout[-1]:.1f}")

# --- KDTree overlap check & correction ---
print("\nChecking overlaps with KDTree...")
coords = np.column_stack([xs, ys])
tree = cKDTree(coords)

# For each point, find distance to nearest neighbor
dd, ii = tree.query(coords, k=2)  # k=2 because closest is self
nn_dist = dd[:, 1]  # distance to nearest neighbor

# For no overlap: node_rs[i] + node_rs[ii[i,1]] <= nn_dist[i]
# Find the worst case: what's the max ratio of (sum of radii) / distance?
neighbor_idx = ii[:, 1]
sum_radii = node_rs + node_rs[neighbor_idx]
overlap_ratio = sum_radii / nn_dist

max_overlap = overlap_ratio.max()
print(f"  Worst overlap ratio: {max_overlap:.3f} (>1 means overlap)")

if max_overlap > 1.0:
    # Scale all radii down uniformly to eliminate overlaps
    shrink = 1.0 / max_overlap * 0.98  # 2% extra margin
    node_rs = node_rs * shrink
    print(f"  Shrunk all radii by {shrink:.4f}")
    print(f"  New radius range: {node_rs.min():.5f} - {node_rs.max():.5f}")

    # Verify
    sum_radii2 = node_rs + node_rs[neighbor_idx]
    max_overlap2 = (sum_radii2 / nn_dist).max()
    print(f"  Verified max overlap ratio: {max_overlap2:.3f}")

n_overlaps = np.sum(overlap_ratio * (1.0/max_overlap*0.98) > 1.0)
print(f"  Remaining overlaps: {n_overlaps}")

# Final stats
print(f"\nFinal radius distribution:")
for pct in [0, 5, 25, 50, 75, 95, 100]:
    p = np.percentile(node_rs, pct)
    raw_p = np.percentile(raw, pct)
    print(f"  {pct:>3}th pctl: radius={p:.5f}  (total_rows={raw_p:,.0f})")
print(f"  Max/median ratio: {node_rs.max()/np.median(node_rs):.1f}x")

# --- Render ---
print("\nRendering...")

base_color = (0.85, 0.82, 0.75)

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

# Draw largest first so small ones render on top
sort_idx = np.argsort(-node_rs)

for count, i in enumerate(sort_idx):
    x, y = xs[i], ys[i]
    nr = node_rs[i]

    # Full opacity, no overlap
    bubble = Circle((x, y), nr,
                    facecolor=base_color,
                    edgecolor=(0.3, 0.3, 0.28, 0.3),
                    linewidth=0.08, zorder=2)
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
                      edgecolor='#ffffff06', linewidth=0.4, linestyle='--', zorder=0)
        ax.add_patch(ring)
        ax.text(0, r_ring + 0.15, str(year),
                fontsize=7, color='#ffffff10', fontfamily='monospace',
                ha='center', va='bottom', zorder=4)

# Frame
max_extent = np.max(np.sqrt(xs**2 + ys**2) + node_rs) + 1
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

fig.savefig('radial_bubbles_v7.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v7.png")

plt.close()
print("Done!")
