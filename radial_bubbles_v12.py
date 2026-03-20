"""
Radial bubble viz v12:
- 100x ratio in dot radius (smallest to largest)
- Minimal flattening — let the data speak
- Area-based spiral so big dots get room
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

# --- Find the right power to get 100x radius ratio ---
raw = df['total_rows'].values.astype(float).clip(1)
raw_min, raw_max = raw.min(), raw.max()

# We want: r_max / r_min = 100
# With power transform: raw^p mapped to [r_min, r_max]
# norm = (raw^p - raw_min^p) / (raw_max^p - raw_min^p)
# r = r_min + norm * (r_max - r_min)
# At raw_min: r = r_min. At raw_max: r = r_max.
# Ratio = r_max/r_min = 100.
#
# But we need to pick p so the distribution looks reasonable.
# Let's try a few and report:

r_min_viz = 0.005  # ~1px at 250dpi/24in
r_max_viz = 0.5    # ~100px diameter — big but not insane

print(f"\n  Target: r_min={r_min_viz}, r_max={r_max_viz}, ratio={r_max_viz/r_min_viz:.0f}x")
print(f"  Raw range: {raw_min:.0f} - {raw_max:.0f}")

# Try different powers to see median placement
for p in [0.5, 0.4, 0.35, 0.3, 0.25]:
    t = raw ** p
    t_norm = (t - t.min()) / (t.max() - t.min())
    radii = r_min_viz + t_norm * (r_max_viz - r_min_viz)
    med = np.median(radii)
    p90 = np.percentile(radii, 90)
    print(f"    p={p:.2f}: median_r={med:.4f} ({med/r_min_viz:.1f}x min), "
          f"p90={p90:.4f} ({p90/r_min_viz:.1f}x min), "
          f"max/med={r_max_viz/med:.1f}x")

# Use p=0.35 — median is ~18x min, max is ~5.5x median
# This gives real visual drama while keeping median dots visible
p = 0.35
t = raw ** p
t_norm = (t - t.min()) / (t.max() - t.min())
node_rs = r_min_viz + t_norm * (r_max_viz - r_min_viz)

print(f"\n  Using p={p}")
print(f"  Radii: {node_rs.min():.4f} - {node_rs.max():.4f} ({node_rs.max()/node_rs.min():.0f}x)")
print(f"  Median: {np.median(node_rs):.4f}")

# Distribution
print(f"\n  Distribution:")
for pct in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
    rv = np.percentile(node_rs, pct)
    raw_v = np.percentile(raw, pct)
    print(f"    {pct:>3}th: radius={rv:.5f} ({rv/r_min_viz:>6.1f}x min)  rows={raw_v:>10,.0f}")

# --- Area-based Fibonacci spiral ---
golden_angle = np.pi * (3 - np.sqrt(5))
theta = np.arange(n) * golden_angle

gap = 0.003
areas_needed = np.pi * (node_rs + gap) ** 2
cum_area = np.cumsum(areas_needed)

packing_eff = 0.42  # conservative
r_layout = np.sqrt(cum_area / (np.pi * packing_eff))

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

print(f"\n  Layout extent: {r_layout[-1]:.1f}")

# --- Overlap resolution ---
print("  Resolving overlaps...")
for iteration in range(8):
    coords = np.column_stack([xs, ys])
    tree = cKDTree(coords)
    max_pair_dist = 2 * r_max_viz + gap
    pairs = tree.query_pairs(max_pair_dist, output_type='ndarray')

    if len(pairs) == 0:
        print(f"    Iteration {iteration+1}: 0 overlaps")
        break

    i_idx, j_idx = pairs[:, 0], pairs[:, 1]
    dx = xs[j_idx] - xs[i_idx]
    dy = ys[j_idx] - ys[i_idx]
    dists = np.sqrt(dx**2 + dy**2)
    min_dists = node_rs[i_idx] + node_rs[j_idx] + gap * 0.3

    overlapping = dists < min_dists
    n_overlaps = overlapping.sum()

    if n_overlaps == 0:
        print(f"    Iteration {iteration+1}: 0 overlaps")
        break

    print(f"    Iteration {iteration+1}: {n_overlaps} overlapping pairs")

    ov_i = i_idx[overlapping]
    ov_j = j_idx[overlapping]
    ov_dists = dists[overlapping]
    ov_min = min_dists[overlapping]
    push = (ov_min - ov_dists) * 0.55

    for k in range(len(ov_i)):
        j = ov_j[k]
        r_j = np.sqrt(xs[j]**2 + ys[j]**2)
        if r_j < 1e-6:
            continue
        ux, uy = xs[j] / r_j, ys[j] / r_j
        xs[j] += ux * push[k]
        ys[j] += uy * push[k]

# Final verify
coords = np.column_stack([xs, ys])
tree = cKDTree(coords)
dd, ii = tree.query(coords, k=2)
nn_dist = dd[:, 1]
sum_radii = node_rs + node_rs[ii[:, 1]]
n_final = np.sum(sum_radii > nn_dist)
print(f"  Final overlapping pairs: {n_final}")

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
                    edgecolor=(0.3, 0.28, 0.25, 0.3),
                    linewidth=0.03, zorder=2)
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
    f"dot size → total data records\n"
    f"radius ratio: {node_rs.max()/node_rs.min():.0f}x"
)
ax.text(0.01, 0.98, legend_text,
        transform=ax.transAxes, ha='left', va='top',
        fontsize=7.5, color='#ffffff12', fontfamily='monospace',
        linespacing=1.6)

plt.tight_layout(pad=0)

fig.savefig('radial_bubbles_v12.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v12.png")

plt.close()
print("Done!")
