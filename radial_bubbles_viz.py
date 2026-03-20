"""
Radial bubble visualization: oldest stations at center, newest at edge.
Node radius = total observations. Like a cross-section of bubbles in a container.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from matplotlib.colors import Normalize, LinearSegmentedColormap

# --- Load data ---
print("Loading station data...")
df = pd.read_parquet('us_stations_summary.parquet')

# Filter to continental US with valid data
df = df[
    (df['latitude'].between(24, 50)) &
    (df['longitude'].between(-125, -66)) &
    (df['avg_tmax_c'].notna()) &
    (df['avg_tmax_c'].between(-30, 55))
].copy()

print(f"  {len(df)} stations")

# --- Compute layout ---
# Extract first observation year as float
df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + \
                   pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25

# Radial distance: oldest → center, newest → edge
year_min = df['first_year'].min()
year_max = df['first_year'].max()
# Normalize to [0, 1] then map to radial distance
# Use sqrt scaling so area grows linearly with time (avoids center overcrowding)
df['r_norm'] = (df['first_year'] - year_min) / (year_max - year_min)
df['r'] = np.sqrt(df['r_norm']) * 10.0  # max radius of layout = 10 units

# Random angle for each station (deterministic seed)
rng = np.random.RandomState(42)
df['theta'] = rng.uniform(0, 2 * np.pi, len(df))

# Convert polar to cartesian
df['x'] = df['r'] * np.cos(df['theta'])
df['y'] = df['r'] * np.sin(df['theta'])

# Node radius from total_rows (log scale, mapped to visual size)
log_rows = np.log10(df['total_rows'].values.astype(float).clip(1))
# Map to a reasonable visual radius range
# Smallest stations: tiny dot. Largest (462K rows): big bubble.
r_min_viz, r_max_viz = 0.008, 0.18
df['node_r'] = r_min_viz + (log_rows - log_rows.min()) / (log_rows.max() - log_rows.min()) * (r_max_viz - r_min_viz)

# --- Physics-lite: push overlapping bubbles apart ---
print("Resolving overlaps (simple repulsion)...")
xs = df['x'].values.copy()
ys = df['y'].values.copy()
radii = df['node_r'].values.copy()

# Sort by radial distance so inner (older) stations get priority placement
order = np.argsort(df['r'].values)

# Simple iterative repulsion — run a few passes
for iteration in range(8):
    moved = 0
    for idx in range(len(order)):
        i = order[idx]
        # Check against nearby points (brute force is fine for display)
        dx = xs - xs[i]
        dy = ys - ys[i]
        dist = np.sqrt(dx**2 + dy**2)
        overlap = (radii[i] + radii) - dist
        overlap[i] = 0  # skip self

        # Find overlapping neighbors
        mask = overlap > 0
        if mask.any():
            # Push neighbors outward (away from this node)
            for j in np.where(mask)[0]:
                if dist[j] < 1e-6:
                    # Coincident — nudge randomly
                    angle = rng.uniform(0, 2 * np.pi)
                    push = overlap[j] * 0.5
                    xs[j] += push * np.cos(angle)
                    ys[j] += push * np.sin(angle)
                else:
                    push = overlap[j] * 0.5
                    xs[j] += push * dx[j] / dist[j] * -1
                    ys[j] += push * dy[j] / dist[j] * -1
                moved += 1
    print(f"  Pass {iteration+1}: {moved} nudges")
    if moved == 0:
        break

df['x'] = xs
df['y'] = ys

# --- Render ---
print("Rendering...")

# Color by avg max temperature
temps = df['avg_tmax_c'].values.astype(float)
temp_norm = Normalize(vmin=-5, vmax=30)

# Colormap: deep blue → cyan → white/gold → magenta
colors_list = ["#0a0a3e", "#1a1a8e", "#4361ee", "#4cc9f0",
               "#f0f0f0", "#f8961e", "#f72585", "#7b2d8e"]
cmap = LinearSegmentedColormap.from_list("radial_thermal", colors_list, N=256)

fig, ax = plt.subplots(1, 1, figsize=(20, 20), facecolor='#050510')
ax.set_facecolor('#050510')

# Draw bubbles as circles (sorted so small ones render on top)
sort_idx = np.argsort(-df['node_r'].values)  # largest first (background)

for i in sort_idx:
    x, y, nr = df.iloc[i]['x'], df.iloc[i]['y'], df.iloc[i]['node_r']
    temp = temps[i]
    color = cmap(temp_norm(temp))

    # Outer glow
    glow = Circle((x, y), nr * 1.5, facecolor=(*color[:3], 0.06),
                  edgecolor='none', zorder=1)
    ax.add_patch(glow)

    # Main bubble — slight transparency, subtle edge
    alpha = 0.7 + 0.25 * (nr - r_min_viz) / (r_max_viz - r_min_viz)
    bubble = Circle((x, y), nr, facecolor=(*color[:3], alpha),
                    edgecolor=(*color[:3], 0.3), linewidth=0.3, zorder=2)
    ax.add_patch(bubble)

    # Inner highlight (specular-ish)
    highlight_r = nr * 0.35
    highlight = Circle((x - nr * 0.2, y + nr * 0.2), highlight_r,
                        facecolor=(1, 1, 1, 0.08), edgecolor='none', zorder=3)
    ax.add_patch(highlight)

# Concentric year rings as subtle guides
for year in [1800, 1850, 1900, 1950, 2000]:
    r_ring = np.sqrt((year - year_min) / (year_max - year_min)) * 10.0
    ring = Circle((0, 0), r_ring, facecolor='none',
                  edgecolor='#ffffff08', linewidth=0.5, linestyle='--', zorder=0)
    ax.add_patch(ring)
    ax.text(r_ring * 0.707, r_ring * 0.707, str(int(year)),
            fontsize=6, color='#ffffff15', fontfamily='monospace',
            ha='left', va='bottom', zorder=0)

# Frame
pad = 1.5
lim = 10 + pad
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect('equal')
ax.axis('off')

# Title
ax.text(0.5, 0.015,
        "US WEATHER STATIONS  ·  RADIAL TIME  ·  1763–2021",
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=11, color='#ffffff25', fontfamily='monospace',
        fontweight='light')

# Legend
legend_text = (
    f"{len(df):,} stations\n"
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

fig.savefig('radial_bubbles_2021.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_2021.png")

fig.savefig('radial_bubbles_2021.svg', format='svg',
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_2021.svg")

plt.close()
print("Done!")
