"""
Radial bubble viz v18: Color = data density (rows per year active)
Cool (blue) = least faithful reporters → Hot (red/gold) = most active
Fixed sunflower layout, sqrt sizing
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
df = df[(df['latitude'].between(24, 50)) & (df['longitude'].between(-125, -66))].copy()
df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25

# Compute data density
first = pd.to_datetime(df['first_obs'])
last = pd.to_datetime(df['last_obs'])
span_years = (last - first).dt.days / 365.25
df['density'] = df['total_rows'] / span_years.clip(lower=0.1)

df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Dot sizes: sqrt scaling ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.5
k = 0.05 / np.median(transformed)
node_rs = transformed * k

print(f"  Radii: {node_rs.min():.6f} - {node_rs.max():.4f} ({node_rs.max()/node_rs.min():.0f}x)")

# --- Color: data density ---
density = df['density'].values.astype(float)
print(f"\n  Density range: {density.min():.0f} - {density.max():.0f} rows/year")
print(f"  Density median: {np.median(density):.0f}")

for pct in [0, 5, 25, 50, 75, 95, 99, 100]:
    print(f"    {pct:>3}th: {np.percentile(density, pct):>7,.0f} rows/year")

# Use log scale for density color (spans ~1 to 5000)
log_density = np.log10(density.clip(1))
d_norm = Normalize(vmin=np.percentile(log_density, 2),
                   vmax=np.percentile(log_density, 98))

# Cool → hot colormap
colors_list = [
    "#0a0a2e",  # deep navy (barely reporting)
    "#1b3a8c",  # dark blue
    "#4361ee",  # blue
    "#4cc9f0",  # cyan
    "#f0f0e0",  # neutral white (middle)
    "#ffd166",  # gold
    "#ef476f",  # hot pink
    "#9b2226",  # deep red (most active)
]
cmap = LinearSegmentedColormap.from_list("density_heat", colors_list, N=256)

# --- Fixed Fibonacci sunflower ---
golden_angle = np.pi * (3 - np.sqrt(5))
R = 25.0
theta = np.arange(n) * golden_angle
r_layout = R * np.sqrt(np.arange(n) / n)

xs = r_layout * np.cos(theta)
ys = r_layout * np.sin(theta)

# --- Render ---
print("\nRendering...")

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

# Smallest first so big dots render on top
sort_idx = np.argsort(node_rs)
for count, i in enumerate(sort_idx):
    nr = node_rs[i]
    color = cmap(d_norm(log_density[i]))

    bubble = Circle((xs[i], ys[i]), nr,
                    facecolor=color,
                    edgecolor=(*color[:3], 0.25),
                    linewidth=0.02, zorder=2 + nr)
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
                fontfamily='monospace', ha='center', va='bottom', zorder=100)

max_extent = R + node_rs.max() + 0.5
ax.set_xlim(-max_extent, max_extent)
ax.set_ylim(-max_extent, max_extent)
ax.set_aspect('equal')
ax.axis('off')

ax.text(0.5, 0.012, "US WEATHER OBSERVATION STATIONS  ·  1763 – 2021",
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=12, color='#ffffff18', fontfamily='monospace', fontweight='light')

ax.text(0.01, 0.98,
        f"{n:,} stations\ncenter → first observation 1763\nedge → first observation 2021\ndot size → total data records\ncolor → reporting density (rows/year)\nblue = sparse · gold/red = prolific",
        transform=ax.transAxes, ha='left', va='top',
        fontsize=7.5, color='#ffffff15', fontfamily='monospace', linespacing=1.6)

plt.tight_layout(pad=0)
fig.savefig('radial_bubbles_v18.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v18.png")
plt.close()
print("Done!")
