"""Extract N evenly-spaced frames from a video and reconstruct with VGGT.

Set the video path via the VIDEO env var, or edit the default below.
"""
import os, sys, glob
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
VIDEO = Path(os.environ.get("VIDEO", str(ROOT / "video.mp4")))
N_FRAMES = int(os.environ.get("N_FRAMES", 20))
sys.path.insert(0, str(ROOT / "vggt_repo"))

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map

OUT = ROOT / "output_video"
OUT.mkdir(exist_ok=True)
FRAMES = ROOT / "video_frames"
FRAMES.mkdir(exist_ok=True)
for old in FRAMES.glob("*.jpg"):
    old.unlink()

# 1. Extract N evenly-spaced frames
cap = cv2.VideoCapture(str(VIDEO))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
indices = np.linspace(0, total - 1, N_FRAMES).astype(int)
print(f"Video: {total} frames -> sampling {N_FRAMES} at indices {indices.tolist()}")

frame_paths = []
for k, idx in enumerate(indices):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, bgr = cap.read()
    if not ok:
        print(f"Failed read at {idx}"); continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    p = FRAMES / f"frame_{k:03d}.jpg"
    Image.fromarray(rgb).save(p, quality=95)
    frame_paths.append(str(p))
cap.release()
print(f"Extracted {len(frame_paths)} frames to {FRAMES}")

# 2. Load model
device = "cuda"
dtype = torch.bfloat16
print("Loading VGGT-1B...")
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

# 3. Inference
images = load_and_preprocess_images(frame_paths, mode="crop").to(device)
print(f"Input tensor: {tuple(images.shape)}")

with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=dtype):
        images_b = images[None]
        agg_tokens, ps_idx = model.aggregator(images_b)

    pose_enc = model.camera_head(agg_tokens)[-1]
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_b.shape[-2:])
    depth_map, depth_conf = model.depth_head(agg_tokens, images_b, ps_idx)
    points_world = unproject_depth_map_to_point_map(
        depth_map.squeeze(0), extrinsic.squeeze(0), intrinsic.squeeze(0)
    )

# 4. Numpy
depth_np = depth_map.squeeze(0).squeeze(-1).float().cpu().numpy()
conf_np = depth_conf.squeeze(0).float().cpu().numpy()
pts_np = np.asarray(points_world)
imgs_np = images.float().cpu().numpy().transpose(0, 2, 3, 1)
ext_np = extrinsic.squeeze(0).float().cpu().numpy()
int_np = intrinsic.squeeze(0).float().cpu().numpy()
N, H, W, _ = pts_np.shape
print(f"Depth: {depth_np.shape}, conf=[{conf_np.min():.2f},{conf_np.max():.2f}]")

# 5. Save depths + cameras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
for i, p in enumerate(frame_paths):
    name = Path(p).stem
    np.save(OUT / f"depth_{name}.npy", depth_np[i])
    np.save(OUT / f"conf_{name}.npy", conf_np[i])
    d = depth_np[i]
    vmin, vmax = np.percentile(d, [2, 98])
    plt.imsave(OUT / f"depth_{name}.png",
               np.clip((d - vmin) / max(vmax - vmin, 1e-6), 0, 1), cmap="turbo")
np.savez(OUT / "cameras.npz", extrinsic=ext_np, intrinsic=int_np)

# 6. Colored PLY
conf_thresh = np.percentile(conf_np, 30)
mask = conf_np > conf_thresh
pts = pts_np[mask]
cols = (imgs_np[mask] * 255).astype(np.uint8)
print(f"Kept {len(pts):,} / {N*H*W:,} points (conf > {conf_thresh:.2f})")

ply = OUT / "points.ply"
with open(ply, "wb") as f:
    f.write((
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii"))
    dt = np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("r","u1"),("g","u1"),("b","u1")])
    arr = np.empty(len(pts), dtype=dt)
    arr["x"], arr["y"], arr["z"] = pts[:,0], pts[:,1], pts[:,2]
    arr["r"], arr["g"], arr["b"] = cols[:,0], cols[:,1], cols[:,2]
    arr.tofile(f)
print(f"Wrote {ply} ({ply.stat().st_size/1e6:.1f} MB)")
print("Done. Outputs in", OUT)
