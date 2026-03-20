"""
Radial bubble viz v2: proper circle packing.
Oldest stations at center, newest at edge. Bubble size = total observations.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize, LinearSegmentedColormap

# --- Load data ---
print("Loading station data...")
df = pd.read_parquet('us_stations_summary.parquet')

df = df[
    (df['latitude'].between(24, 50)) &
    (df['longitude'].between(-125, -66)) &
    (df['avg_tmax_c'].notna()) &
    (df['avg_tmax_c'].between(-30, 55))
].copy()

# Extract first year
df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + \
                   pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25

# Node radius from total_rows (log scale)
log_rows = np.log10(df['total_rows'].values.astype(float).clip(1))
r_min_viz, r_max_viz = 0.03, 0.35
df['node_r'] = r_min_viz + (log_rows - log_rows.min()) / \
               (log_rows.max() - log_rows.min()) * (r_max_viz - r_min_viz)

# Sort oldest first
df = df.sort_values('first_year').reset_index(drop=True)

print(f"  {len(df)} stations, packing...")

# --- Greedy circle packing ---
# For each station, try to place it at its target radius (based on first_year),
# scanning angles. If blocked, push outward slightly.

year_min = df['first_year'].min()
year_max = df['first_year'].max()

rng = np.random.RandomState(42)

placed_x = np.zeros(len(df))
placed_y = np.zeros(len(df))
placed_r = df['node_r'].values.copy()

# Target radial distance (sqrt scaling for area-proportional bands)
target_r = np.sqrt((df['first_year'].values - year_min) / (year_max - year_min)) * 18.0

# Spatial grid for fast collision detection
grid_cell = 0.8  # cell size > max bubble diameter
grid = {}

def grid_key(x, y):
    return (int(x // grid_cell), int(y // grid_cell))

def check_overlap(x, y, r, up_to):
    """Check if circle (x,y,r) overlaps any placed circle using grid."""
    gx, gy = int(x // grid_cell), int(y // grid_cell)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            key = (gx + dx, gy + dy)
            if key in grid:
                for j in grid[key]:
                    dist = np.sqrt((x - placed_x[j])**2 + (y - placed_y[j])**2)
                    if dist < r + placed_r[j]:
                        return True
    return False

def add_to_grid(i, x, y):
    key = grid_key(x, y)
    if key not in grid:
        grid[key] = []
    grid[key].append(i)

n = len(df)
report_every = n // 10

for i in range(n):
    r = placed_r[i]
    tr = target_r[i]

    # Try a random angle first, then scan
    base_angle = rng.uniform(0, 2 * np.pi)
    placed = False

    # Try at target radius with different angles, then expand outward
    for r_offset in np.arange(0, 12, r * 0.5):
        test_r = tr + r_offset
        # Number of angle samples proportional to circumference
        n_angles = max(12, int(2 * np.pi * test_r / (r * 0.8)))
        angles = base_angle + np.linspace(0, 2 * np.pi, n_angles, endpoint=False)

        for angle in angles:
            tx = test_r * np.cos(angle)
            ty = test_r * np.sin(angle)

            if not check_overlap(tx, ty, r, i):
                placed_x[i] = tx
                placed_y[i] = ty
                add_to_grid(i, tx, ty)
                placed = True
                break

        if placed:
            break

    if not placed:
        # Fallback: just push it way out
        placed_x[i] = (tr + 15) * np.cos(base_angle)
        placed_y[i] = (tr + 15) * np.sin(base_angle)
        add_to_grid(i, placed_x[i], placed_y[i])

    if (i + 1) % report_every == 0:
        print(f"  Placed {i+1}/{n} ({100*(i+1)//n}%)")

print(f"  All {n} placed.")

df['x'] = placed_x
df['y'] = placed_y

# --- Render ---
print("Rendering...")

temps = df['avg_tmax_c'].values.astype(float)
temp_norm = Normalize(vmin=-5, vmax=30)

colors_list = ["#0a0a3e", "#1a1a8e", "#4361ee", "#4cc9f0",
               "#f0f0f0", "#f8961e", "#f72585", "#7b2d8e"]
cmap = LinearSegmentedColormap.from_list("radial_thermal", colors_list, N=256)

fig, ax = plt.subplots(1, 1, figsize=(22, 22), facecolor='#050510')
ax.set_facecolor('#050510')

# Draw from largest to smallest so small bubbles sit on top
sort_idx = np.argsort(-df['node_r'].values)

for i in sort_idx:
    x, y = df.iloc[i]['x'], df.iloc[i]['y']
    nr = df.iloc[i]['node_r']
    temp = temps[i]
    color = cmap(temp_norm(temp))

    # Glow
    glow = Circle((x, y), nr * 1.6, facecolor=(*color[:3], 0.05),
                  edgecolor='none', zorder=1)
    ax.add_patch(glow)

    # Bubble
    alpha = 0.65 + 0.3 * (nr - r_min_viz) / (r_max_viz - r_min_viz)
    bubble = Circle((x, y), nr, facecolor=(*color[:3], alpha),
                    edgecolor=(*color[:3], 0.25), linewidth=0.2, zorder=2)
    ax.add_patch(bubble)

    # Specular highlight
    if nr > 0.06:
        hl = Circle((x - nr * 0.25, y + nr * 0.25), nr * 0.25,
                     facecolor=(1, 1, 1, 0.07), edgecolor='none', zorder=3)
        ax.add_patch(hl)

# Year rings
for year in [1800, 1850, 1900, 1950, 2000]:
    frac = (year - year_min) / (year_max - year_min)
    if frac > 0:
        r_ring = np.sqrt(frac) * 18.0
        ring = Circle((0, 0), r_ring, facecolor='none',
                      edgecolor='#ffffff08', linewidth=0.5, linestyle='--', zorder=0)
        ax.add_patch(ring)
        ax.text(r_ring * 0.707 + 0.3, r_ring * 0.707 + 0.3, str(year),
                fontsize=7, color='#ffffff12', fontfamily='monospace', zorder=0)

# Frame
extent = max(np.sqrt(placed_x**2 + placed_y**2) + placed_r) + 1
ax.set_xlim(-extent, extent)
ax.set_ylim(-extent, extent)
ax.set_aspect('equal')
ax.axis('off')

ax.text(0.5, 0.012,
        "US WEATHER STATIONS  ·  RADIAL TIME  ·  1763–2021",
        transform=ax.transAxes, ha='center', va='bottom',
        fontsize=11, color='#ffffff25', fontfamily='monospace',
        fontweight='light')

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

fig.savefig('radial_bubbles_v2.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v2.png")

plt.close()
print("Done!")
