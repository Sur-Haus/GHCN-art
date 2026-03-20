"""
Radial bubble viz v6:
- Only two data mappings: first_obs → radial position, total_rows → dot radius
- Single neutral color (no data on color axis yet)
- Gentler size transform: raw total_rows ^ 0.3 (between linear and log)
- Cumulative spacing: each bubble pushes subsequent ones outward by its own radius
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

print("Loading station data...")
df = pd.read_parquet('us_stations_summary.parquet')

df = df[
    (df['latitude'].between(24, 50)) &
    (df['longitude'].between(-125, -66))
].copy()

df['first_year'] = pd.to_datetime(df['first_obs']).dt.year + \
                   pd.to_datetime(df['first_obs']).dt.dayofyear / 365.25

# Sort oldest first (determines radial position)
df = df.sort_values('first_year').reset_index(drop=True)
n = len(df)
print(f"  {n} stations")

# --- Size transform: total_rows ^ 0.3 ---
# This is gentler than log (which compresses too much)
# but tames the 38,000x raw range into something visible
raw = df['total_rows'].values.astype(float).clip(1)
transformed = raw ** 0.3  # 12^0.3=2.0, 462270^0.3=52.8 → 26x range

# Normalize to [0, 1] then scale to visual radius
t_min, t_max = transformed.min(), transformed.max()
norm = (transformed - t_min) / (t_max - t_min)

r_min_viz, r_max_viz = 0.02, 0.8
node_rs = r_min_viz + norm * (r_max_viz - r_min_viz)
df['node_r'] = node_rs

# Report the resulting distribution
print(f"\nRadius distribution:")
for pct in [0, 5, 25, 50, 75, 95, 100]:
    p = np.percentile(node_rs, pct)
    raw_p = np.percentile(raw, pct)
    print(f"  {pct:>3}th pctl: radius={p:.3f}  (total_rows={raw_p:,.0f})")
print(f"  Max/median ratio: {node_rs.max()/np.median(node_rs):.1f}x")

# --- Fibonacci spiral with size-aware cumulative spacing ---
golden_angle = np.pi * (3 - np.sqrt(5))
indices = np.arange(n)
theta = indices * golden_angle

# Each station's radial position = cumulative sum of all previous bubble diameters
# plus a small base gap. This means big bubbles literally push everything after them out.
gap = 0.01  # minimum gap between bubble edges
cumulative_r = np.cumsum(node_rs * 2 + gap)
# Scale down so the overall thing isn't enormous
# Target: outermost ring at ~25 units
scale_factor = 25.0 / cumulative_r[-1]
r = cumulative_r * scale_factor

df['x'] = r * np.cos(theta)
df['y'] = r * np.sin(theta)

# --- Render ---
print("\nRendering...")

# Single neutral color: warm off-white / champagne
base_color = (0.85, 0.82, 0.75)

fig, ax = plt.subplots(1, 1, figsize=(24, 24), facecolor='#040408')
ax.set_facecolor('#040408')

xs = df['x'].values
ys = df['y'].values

# Draw largest first so small ones sit on top
sort_idx = np.argsort(-node_rs)

for count, i in enumerate(sort_idx):
    x, y = xs[i], ys[i]
    nr = node_rs[i]

    # Alpha: bigger = more opaque
    alpha = 0.35 + 0.55 * ((nr - r_min_viz) / (r_max_viz - r_min_viz)) ** 0.4

    # Subtle glow on bigger bubbles
    if nr > 0.06:
        glow = Circle((x, y), nr * 1.6,
                       facecolor=(*base_color, 0.02),
                       edgecolor='none', zorder=1)
        ax.add_patch(glow)

    # Main bubble
    bubble = Circle((x, y), nr,
                    facecolor=(*base_color, alpha),
                    edgecolor=(*base_color, 0.2),
                    linewidth=0.15, zorder=2)
    ax.add_patch(bubble)

    # Specular highlight
    if nr > 0.06:
        hl = Circle((x - nr * 0.22, y + nr * 0.22), nr * 0.18,
                     facecolor=(1, 1, 1, 0.06), edgecolor='none', zorder=3)
        ax.add_patch(hl)

    if (count + 1) % 5000 == 0:
        print(f"  Rendered {count+1}/{n}")

# Year rings
year_min = df['first_year'].min()
year_max = df['first_year'].max()
for year in [1800, 1850, 1900, 1950, 2000]:
    frac = (year - year_min) / (year_max - year_min)
    if frac > 0:
        idx_at_year = min(int(frac * n), n - 1)
        r_ring = r[idx_at_year]
        ring = Circle((0, 0), r_ring, facecolor='none',
                      edgecolor='#ffffff06', linewidth=0.4, linestyle='--', zorder=0)
        ax.add_patch(ring)
        ax.text(0, r_ring + 0.2, str(year),
                fontsize=7, color='#ffffff10', fontfamily='monospace',
                ha='center', va='bottom', zorder=4)

# Frame
max_extent = np.max(np.sqrt(xs**2 + ys**2) + node_rs) + 1.5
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

fig.savefig('radial_bubbles_v6.png', format='png', dpi=250,
            facecolor=fig.get_facecolor(), edgecolor='none',
            bbox_inches='tight', pad_inches=0.1)
print("  Saved radial_bubbles_v6.png")

plt.close()
print("Done!")
