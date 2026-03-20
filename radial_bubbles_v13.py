"""
Radial bubble viz v13: 500x radius ratio (5x more than v12)
r_min=0.001, r_max=0.5, p=0.35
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
df = df[(df['latitude'].between(24, 50)) & (df['longitude'].between(-125, -66))].copy()
df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25
df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

raw = df['total_rows'].values.astype(float).clip(1)
t = raw ** 0.35
t_norm = (t - t.min()) / (t.max() - t.min())

r_min_viz, r_max_viz = 0.001, 0.5
node_rs = r_min_viz + t_norm * (r_max_viz - r_min_viz)

print(f"  Radii: {node_rs.min():.4f} - {node_rs.max():.4f} ({node_rs.max()/node_rs.min():.0f}x)")
print(f"  Median: {np.median(node_rs):.4f}")

for pct in [0, 5, 25, 50, 75, 95, 100]:
    rv = np.percentile(node_rs, pct)
    raw_v = np.percentile(raw, pct)
    print(f"    {pct:>3}th: r={rv:.5f} ({rv/r_min_viz:>6.0f}x min)  rows={raw_v:>10,.0f}")

# --- Area-based Fibonacci spiral ---
golden_angle = np.pi * (3 - np.sqrt(5))
theta = np.arange(n) * golden_angle

gap = 0.003
areas_needed = np.pi * (node_rs + gap) ** 2
cum_area = np.cumsum(areas_needed)
r_layout = np.sqrt(cum_area / (np.pi * 0.42))

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)
print(f"  Layout extent: {r_layout[-1]:.1f}")

# --- Render ---
print("Rendering...")
base_color = (0.85, 0.82, 0.75)

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

sort_idx = np.argsort(-node_rs)
for count, i in enumerate(sort_idx):
    bubble = Circle((xs[i], ys[i]), node_rs[i],
                    facecolor=base_color,
                    edgecolor=(0.3, 0.28, 0.25, 0.3),
                    linewidth=0.03, zorder=2)
    ax.add_patch(bubble)
    if (count + 1) % 10000 == 0:
        print(f"  Rendered {count+1}/{n}")

# Year rings
year_min, year_max = df['first_year'].min(), df['first_year'].max()
for year in [1800, 1850, 1900, 1950, 2000]:
    frac = (year - year_min) / (year_max - year_min)
    if frac > 0:
        idx = min(int(frac * n), n - 1)
        rr = r_layout[idx]
        ax.add_patch(Circle((0, 0), rr, facecolor='none', edgecolor='#ffffff08',
                            linewidth=0.4, linestyle='--', zorder=0))
        ax.text(0, rr + 0.15, str(year), fontsize=7, color='#ffffff12',
                fontfamily='monospace', ha='center', va='bottom', zorder=4)

max_extent = np.max(np.sqrt(xs**2 + ys**2) + node_rs) + 1
ax.set_xlim(-max_extent, max_extent)
ax.set_ylim(-max_extent, max_extent)
ax.set_aspect('equal')
ax.axis('off')

ax.text(0.5, 0.012, "US WEATHER OBSERVATION STATIONS  ·  1763 – 2021",
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=12, color='#ffffff18', fontfamily='monospace', fontweight='light')

ax.text(0.01, 0.98,
        f"{n:,} stations\ncenter → first observation 1763\nedge → first observation 2021\ndot size → total data records\nradius ratio: {node_rs.max()/node_rs.min():.0f}x",
        transform=ax.transAxes, ha='left', va='top',
        fontsize=7.5, color='#ffffff12', fontfamily='monospace', linespacing=1.6)

plt.tight_layout(pad=0)
fig.savefig('radial_bubbles_v13.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v13.png")
plt.close()
print("Done!")
