"""
Radial bubble viz v20: Open circles, linewidth=0.5, power=0.6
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

first = pd.to_datetime(df['first_obs'])
last = pd.to_datetime(df['last_obs'])
span_years = (last - first).dt.days / 365.25
df['density'] = df['total_rows'] / span_years.clip(lower=0.1)

df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Dot sizes: power 0.6 ---
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.6
k = 0.05 / np.median(transformed)
node_rs = transformed * k

print(f"  Radii: {node_rs.min():.6f} - {node_rs.max():.4f} ({node_rs.max()/node_rs.min():.0f}x)")
print(f"  Median: {np.median(node_rs):.4f}")

# --- Color: data density (log scale) ---
density = df['density'].values.astype(float)
log_density = np.log10(density.clip(1))
d_norm = Normalize(vmin=np.percentile(log_density, 2),
                   vmax=np.percentile(log_density, 98))

colors_list = [
    "#0a0a2e", "#1b3a8c", "#4361ee", "#4cc9f0",
    "#f0f0e0", "#ffd166", "#ef476f", "#9b2226",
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
print("Rendering...")

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

sort_idx = np.argsort(node_rs)
for count, i in enumerate(sort_idx):
    nr = node_rs[i]
    color = cmap(d_norm(log_density[i]))

    bubble = Circle((xs[i], ys[i]), nr,
                    facecolor='none',
                    edgecolor=color,
                    linewidth=0.5,
                    zorder=2 + nr)
    ax.add_patch(bubble)
    if (count + 1) % 10000 == 0:
        print(f"  Rendered {count+1}/{n}")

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
        f"{n:,} stations\ncenter → first observation 1763\nedge → first observation 2021\ncircle size → total data records\ncolor → reporting density (rows/year)\nblue = sparse · gold/red = prolific",
        transform=ax.transAxes, ha='left', va='top',
        fontsize=7.5, color='#ffffff15', fontfamily='monospace', linespacing=1.6)

plt.tight_layout(pad=0)
fig.savefig('radial_bubbles_v20.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v20.png")
plt.close()
print("Done!")
