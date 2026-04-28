"""Render the hybrid cloud from a few angles for visual QA."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "output_box_hybrid"

def read_ply(p):
    with open(p, "rb") as f:
        # parse header
        line = b""
        while True:
            c = f.read(1)
            line += c
            if c == b"\n":
                if line.strip() == b"end_header":
                    break
                line = b""
        # binary body
        dt = np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),
                       ("r","u1"),("g","u1"),("b","u1")])
        arr = np.frombuffer(f.read(), dtype=dt)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1)
    rgb = np.stack([arr["r"], arr["g"], arr["b"]], axis=1)
    return xyz, rgb

xyz_h, rgb_h = read_ply(OUT / "box_hybrid.ply")
xyz_s, rgb_s = read_ply(OUT / "box_hybrid_by_source.ply")
xyz_m, rgb_m = read_ply(OUT / "box_ml2_only.ply")
xyz_v, rgb_v = read_ply(OUT / "box_vggt_only.ply")

print(f"hybrid: {len(xyz_h)}  ml2: {len(xyz_m)}  vggt: {len(xyz_v)}")

# bbox of iToF (the "trusted" anchor)
mn, mx = xyz_m.min(0), xyz_m.max(0)
print(f"ML2 bbox: min={mn} max={mx} diag={(mx-mn)*1000} mm")

# Center on ML2 centroid for plotting
ctr = xyz_m.mean(0)

def scatter(ax, xyz, rgb, axes, title, *, s=0.6, alpha=0.6, sub=None):
    if sub is not None and len(xyz) > sub:
        idx = np.random.default_rng(0).choice(len(xyz), sub, replace=False)
        xyz = xyz[idx]; rgb = rgb[idx]
    a, b = axes
    ax.scatter(xyz[:, a] - ctr[a], xyz[:, b] - ctr[b],
               c=rgb / 255.0, s=s, alpha=alpha, linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlabel("xyz"[a]); ax.set_ylabel("xyz"[b])
    ax.grid(alpha=0.2)


# ---- Figure 1: 3 views (XY, XZ, YZ) of the source-coded cloud ----
fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=110)

# top row: ML2 only
scatter(axes[0, 0], xyz_m, rgb_m, (0, 1), "ML2 only — XY  (top-down)", s=2.5, alpha=0.9)
scatter(axes[0, 1], xyz_m, rgb_m, (0, 2), "ML2 only — XZ  (front)", s=2.5, alpha=0.9)
scatter(axes[0, 2], xyz_m, rgb_m, (1, 2), "ML2 only — YZ  (side)", s=2.5, alpha=0.9)

# bottom row: hybrid (red=iToF, blue=VGGT)
scatter(axes[1, 0], xyz_s, rgb_s, (0, 1), "Hybrid — XY (red=iToF, blue=VGGT)",
        s=0.6, alpha=0.45, sub=80000)
scatter(axes[1, 1], xyz_s, rgb_s, (0, 2), "Hybrid — XZ", s=0.6, alpha=0.45, sub=80000)
scatter(axes[1, 2], xyz_s, rgb_s, (1, 2), "Hybrid — YZ", s=0.6, alpha=0.45, sub=80000)

plt.tight_layout()
fig.savefig(OUT / "compare_ml2_vs_hybrid.png", dpi=110)
print("Saved", OUT / "compare_ml2_vs_hybrid.png")

# ---- Figure 2: hybrid RGB-textured from 3 angles ----
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5), dpi=110)
scatter(axes2[0], xyz_h, rgb_h, (0, 1), "Hybrid RGB — XY (top-down)", s=0.5, alpha=0.5, sub=80000)
scatter(axes2[1], xyz_h, rgb_h, (0, 2), "Hybrid RGB — XZ (front)", s=0.5, alpha=0.5, sub=80000)
scatter(axes2[2], xyz_h, rgb_h, (1, 2), "Hybrid RGB — YZ (side)", s=0.5, alpha=0.5, sub=80000)
plt.tight_layout()
fig2.savefig(OUT / "hybrid_rgb_views.png", dpi=110)
print("Saved", OUT / "hybrid_rgb_views.png")
