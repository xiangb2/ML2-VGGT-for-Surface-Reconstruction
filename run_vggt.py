"""Run VGGT on a folder of JPEG images and export point cloud + depth maps.

Looks for *.jpg files alongside this script (or pass a folder via env var IMG_DIR).
Auto-applies EXIF rotation so phone-portrait images come out upright.
"""
import sys, os, glob, shutil
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vggt_repo"))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
UPRIGHT = ROOT / "images_upright"
UPRIGHT.mkdir(exist_ok=True)

# 1. Apply EXIF rotation and save upright copies (VGGT loader ignores EXIF)
src_images = sorted(glob.glob(str(ROOT / "*.jpg")))
upright_paths = []
for p in src_images:
    img = Image.open(p)
    img = ImageOps.exif_transpose(img).convert("RGB")
    dst = UPRIGHT / Path(p).name
    img.save(dst, quality=95)
    upright_paths.append(str(dst))
print(f"Prepared {len(upright_paths)} upright images")

# 2. Load model
device = "cuda"
dtype = torch.bfloat16  # RTX 5070 supports bf16
print("Loading VGGT-1B from HuggingFace...")
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

# 3. Inference
images = load_and_preprocess_images(upright_paths, mode="crop").to(device)
print(f"Input tensor: {tuple(images.shape)}")

with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=dtype):
        images_b = images[None]  # add batch dim
        agg_tokens, ps_idx = model.aggregator(images_b)

    # Camera
    pose_enc = model.camera_head(agg_tokens)[-1]
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_b.shape[-2:])

    # Depth
    depth_map, depth_conf = model.depth_head(agg_tokens, images_b, ps_idx)

    # Unproject depth->points using cameras (more accurate than point head)
    points_world = unproject_depth_map_to_point_map(
        depth_map.squeeze(0), extrinsic.squeeze(0), intrinsic.squeeze(0)
    )  # (N, H, W, 3)

# 4. Convert to numpy
depth_np = depth_map.squeeze(0).squeeze(-1).float().cpu().numpy()  # (N, H, W)
conf_np = depth_conf.squeeze(0).float().cpu().numpy()              # (N, H, W)
pts_np = np.asarray(points_world)                                  # (N, H, W, 3)
imgs_np = images.float().cpu().numpy().transpose(0, 2, 3, 1)       # (N, H, W, 3) in [0,1]
ext_np = extrinsic.squeeze(0).float().cpu().numpy()                # (N, 3, 4)
int_np = intrinsic.squeeze(0).float().cpu().numpy()                # (N, 3, 3)

N, H, W, _ = pts_np.shape
print(f"Depth maps: {depth_np.shape}, confidence range=[{conf_np.min():.2f},{conf_np.max():.2f}]")

# 5. Save per-image depth maps (raw .npy + normalized PNG)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
for i, p in enumerate(upright_paths):
    name = Path(p).stem
    np.save(OUT / f"depth_{name}.npy", depth_np[i])
    np.save(OUT / f"conf_{name}.npy", conf_np[i])
    d = depth_np[i]
    vmin, vmax = np.percentile(d, [2, 98])
    plt.imsave(OUT / f"depth_{name}.png",
               np.clip((d - vmin) / max(vmax - vmin, 1e-6), 0, 1), cmap="turbo")

# 6. Save cameras
np.savez(OUT / "cameras.npz", extrinsic=ext_np, intrinsic=int_np)

# 7. Build colored point cloud (filter by confidence)
conf_thresh = np.percentile(conf_np, 30)  # keep top 70% by conf
mask = conf_np > conf_thresh
pts = pts_np[mask]                    # (M, 3)
cols = (imgs_np[mask] * 255).astype(np.uint8)  # (M, 3)
print(f"Kept {len(pts):,} / {N*H*W:,} points (conf > {conf_thresh:.2f})")

# Write PLY (ascii header + binary little-endian body is simplest as text for portability, use binary)
ply_path = OUT / "points.ply"
with open(ply_path, "wb") as f:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    f.write(header.encode("ascii"))
    # Interleave xyz float32 and rgb uint8
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.empty(len(pts), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["r"], arr["g"], arr["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    arr.tofile(f)
print(f"Wrote {ply_path} ({ply_path.stat().st_size/1e6:.1f} MB)")

# Also save per-view point clouds for debugging
for i, p in enumerate(upright_paths):
    name = Path(p).stem
    m = conf_np[i] > conf_thresh
    np.savez(OUT / f"points_{name}.npz",
             xyz=pts_np[i][m].astype(np.float32),
             rgb=(imgs_np[i][m] * 255).astype(np.uint8))

print("Done. Outputs in", OUT)
