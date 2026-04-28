"""
ML2 (sparse iToF) + VGGT hybrid reconstruction for the segmented box.

Pipeline
--------
1. Load 5 ML2 scans: RGB + sparse iToF anchors (world XYZ per pixel) + SAM2 mask.
2. Run VGGT on the 5 RGBs → dense per-view depth + cameras (relative scale, VGGT frame).
3. For each view, sample VGGT 3D points at the iToF anchor pixel locations inside
   the mask → forms 3D ↔ 3D correspondences (P_VGGT in VGGT frame, P_ML2 in ML2 world).
4. RANSAC + Umeyama → 7-DoF similarity (s, R, t) that maps VGGT frame → ML2 world.
5. Apply the transform to ALL VGGT mask pixels → dense aligned VGGT box cloud.
6. Build hybrid cloud:
     - keep all iToF anchors inside the mask (trusted, metric ground truth)
     - add aligned VGGT for the mask pixels that iToF did not cover (gap fill)
7. Export RGB-textured PLY + diagnostic source-coloured PLY (red=iToF, blue=VGGT).

Assumptions (user has no calibration yet)
-----------------------------------------
- σ_ml2 treated as constant; iToF anchors are always trusted where they exist.
- σ_vggt approximated as inverse of VGGT's confidence head; used only to drop
  the lowest-confidence VGGT pixels (bottom 30%) before fusion.
- RANSAC threshold: 2% of the box's bounding-box diagonal in ML2 metres.
"""
import sys, glob, shutil
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "example"
OUT  = ROOT / "output_box_hybrid"
OUT.mkdir(exist_ok=True)
TMP  = ROOT / "tmp_vggt_box_in"
TMP.mkdir(exist_ok=True)
for f in TMP.glob("*"): f.unlink()

# vggt_repo is expected to be cloned alongside this file (see README.md).
sys.path.insert(0, str(ROOT / "vggt_repo"))
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


# ---------------------------------------------------------------------------
# 1. Load scans
# ---------------------------------------------------------------------------
def load_scans(folder):
    stems = sorted({Path(p).stem for p in glob.glob(str(folder / "scan_*.png"))})
    scans = []
    for stem in stems:
        rgb = np.array(Image.open(folder / f"{stem}.png").convert("RGB"))
        H, W = rgb.shape[:2]
        csv = np.genfromtxt(folder / f"{stem}.csv", delimiter=",", skip_header=1)
        if csv.ndim == 1:
            csv = csv.reshape(1, -1)
        u = csv[:, 0].astype(np.int32)
        v = (H - 1 - csv[:, 1].astype(np.int32))      # Unity bottom-left → image top-left
        xyz = csv[:, 2:5].astype(np.float32)

        obj_stem = stem.replace("scan_", "object_")
        mask_path = folder / f"{obj_stem}_mask.png"
        if mask_path.exists():
            mask = np.array(Image.open(mask_path)) > 127
        else:
            mask = None
        scans.append(dict(stem=stem, rgb=rgb, u=u, v=v, xyz=xyz,
                          mask=mask, H=H, W=W))
    return scans


scans = load_scans(DATA)
print(f"Loaded {len(scans)} scans")
for s in scans:
    n_anchors_in_mask = (
        int(s["mask"][s["v"], s["u"]].sum()) if s["mask"] is not None else 0
    )
    print(f"  {s['stem']}: {len(s['u'])} iToF pts | "
          f"mask={'yes' if s['mask'] is not None else 'NO'}"
          f"{f' ({n_anchors_in_mask} anchors in mask)' if s['mask'] is not None else ''}")


# ---------------------------------------------------------------------------
# 2. Run VGGT
# ---------------------------------------------------------------------------
img_paths = []
for i, s in enumerate(scans):
    p = TMP / f"img_{i:02d}.png"
    Image.fromarray(s["rgb"]).save(p)
    img_paths.append(str(p))

device = "cuda"
dtype = torch.bfloat16
print("\nLoading VGGT-1B...")
model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()

images = load_and_preprocess_images(img_paths, mode="crop").to(device)
print(f"VGGT input: {tuple(images.shape)}")
N, _, h_v, w_v = images.shape

with torch.no_grad():
    with torch.amp.autocast("cuda", dtype=dtype):
        ib = images[None]
        agg, ps = model.aggregator(ib)
    pose_enc = model.camera_head(agg)[-1]
    extr, intr = pose_encoding_to_extri_intri(pose_enc, ib.shape[-2:])
    depth, conf = model.depth_head(agg, ib, ps)
    pts_world = unproject_depth_map_to_point_map(
        depth.squeeze(0), extr.squeeze(0), intr.squeeze(0))

pts_vggt   = np.asarray(pts_world)                          # (N, h_v, w_v, 3) VGGT frame
conf_vggt  = conf.squeeze(0).float().cpu().numpy()          # (N, h_v, w_v)
depth_vggt = depth.squeeze(0).squeeze(-1).float().cpu().numpy()
imgs_vggt  = images.float().cpu().numpy().transpose(0, 2, 3, 1)  # (N, h, w, 3) [0,1]
print(f"VGGT pts: {pts_vggt.shape}  conf=[{conf_vggt.min():.2f},{conf_vggt.max():.2f}]")


# ---------------------------------------------------------------------------
# 3. Build correspondences (iToF anchors ↔ VGGT-sampled points)
# ---------------------------------------------------------------------------
H_o, W_o = scans[0]["H"], scans[0]["W"]
sx = w_v / W_o
sy = h_v / H_o
print(f"\nResolution: ML2 {W_o}x{H_o}  →  VGGT {w_v}x{h_v}  scale=({sx:.3f}, {sy:.3f})")

P_ml2_pairs  = []
P_vggt_pairs = []
view_id      = []

for i, s in enumerate(scans):
    if s["mask"] is None:
        continue
    keep_mask = s["mask"][s["v"], s["u"]]              # in-mask anchors
    if keep_mask.sum() < 3:
        continue
    p_ml2 = s["xyz"][keep_mask]
    u_o = s["u"][keep_mask]; v_o = s["v"][keep_mask]
    # map to VGGT pixel grid (bilinear would be better, but nearest is fine for ~thousands of pts)
    u_v = np.clip(np.round(u_o * sx).astype(int), 0, w_v - 1)
    v_v = np.clip(np.round(v_o * sy).astype(int), 0, h_v - 1)
    p_vggt = pts_vggt[i, v_v, u_v]                     # (M, 3) VGGT frame

    # drop pts where VGGT depth is nonsensical or very low confidence
    cf = conf_vggt[i, v_v, u_v]
    good = np.isfinite(p_vggt).all(axis=1) & np.isfinite(p_ml2).all(axis=1) & (cf > 1.05)
    P_ml2_pairs.append(p_ml2[good])
    P_vggt_pairs.append(p_vggt[good])
    view_id.append(np.full(int(good.sum()), i, dtype=np.int32))

P_ml2_anch  = np.concatenate(P_ml2_pairs)
P_vggt_anch = np.concatenate(P_vggt_pairs)
view_id     = np.concatenate(view_id)
print(f"Total in-mask anchor pairs: {len(P_ml2_anch)}")


# ---------------------------------------------------------------------------
# 4. RANSAC + Umeyama similarity
# ---------------------------------------------------------------------------
def umeyama(src, dst):
    """Closed-form similarity dst ≈ s·R·src + t  (Umeyama 1991)."""
    src_mean = src.mean(0); dst_mean = dst.mean(0)
    src_c = src - src_mean; dst_c = dst - dst_mean
    Sigma = src_c.T @ dst_c / len(src)
    U, D, Vt = np.linalg.svd(Sigma)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = (U @ S @ Vt).T                          # = V S U^T
    var_src = (src_c ** 2).sum() / len(src)
    s = (D * np.diag(S)).sum() / max(var_src, 1e-12)
    t = dst_mean - s * R @ src_mean
    return s, R, t


def ransac_umeyama(src, dst, iters=2000, n_min=4, thresh=0.005, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    M = len(src)
    best_inl, best_count = None, 0
    for _ in range(iters):
        idx = rng.choice(M, n_min, replace=False)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        proj = (s * (R @ src.T)).T + t
        err = np.linalg.norm(proj - dst, axis=1)
        inl = err < thresh
        c = int(inl.sum())
        if c > best_count:
            best_count = c
            best_inl = inl
    s, R, t = umeyama(src[best_inl], dst[best_inl])
    return s, R, t, best_inl


# threshold = 2% of bbox diagonal of the iToF anchors (or floor 5 mm)
diag = np.linalg.norm(P_ml2_anch.max(0) - P_ml2_anch.min(0))
thresh = max(0.005, 0.02 * diag)
print(f"\nRANSAC threshold = {thresh*1000:.1f} mm  (bbox diag = {diag*1000:.1f} mm)")

s, R, t, inliers = ransac_umeyama(P_vggt_anch, P_ml2_anch,
                                  iters=3000, thresh=thresh)
print(f"Umeyama: scale = {s:.5f}   |t| = {np.linalg.norm(t)*1000:.1f} mm")
print(f"Inliers: {inliers.sum()} / {len(P_ml2_anch)} "
      f"({100*inliers.sum()/len(P_ml2_anch):.1f}%)")

# residuals
proj_inl = (s * (R @ P_vggt_anch[inliers].T)).T + t
rmse = float(np.sqrt(((proj_inl - P_ml2_anch[inliers]) ** 2).sum(1).mean()))
print(f"Inlier RMSE: {rmse*1000:.2f} mm")

# per-view residual report
print("Per-view inlier counts and RMSE:")
for i in range(N):
    mask_v = (view_id == i) & inliers
    if mask_v.sum() == 0:
        continue
    pj = (s * (R @ P_vggt_anch[mask_v].T)).T + t
    r = float(np.sqrt(((pj - P_ml2_anch[mask_v]) ** 2).sum(1).mean()))
    print(f"  view {i} ({scans[i]['stem']}): {int(mask_v.sum()):5d} inliers, RMSE={r*1000:.2f} mm")


def transform(p):
    return (s * (R @ p.T)).T + t


# ---------------------------------------------------------------------------
# 5. Build hybrid cloud
# ---------------------------------------------------------------------------
all_xyz = []
all_rgb = []
all_src = []   # 0 = iToF, 1 = aligned VGGT

for i, s_ in enumerate(scans):
    if s_["mask"] is None:
        continue

    # ---- (a) iToF anchors inside mask ------------------------------------
    keep = s_["mask"][s_["v"], s_["u"]]
    p_ml2 = s_["xyz"][keep]
    rgb_ml2 = s_["rgb"][s_["v"][keep], s_["u"][keep]]
    all_xyz.append(p_ml2)
    all_rgb.append(rgb_ml2)
    all_src.append(np.zeros(len(p_ml2), dtype=np.uint8))

    # ---- (b) Aligned VGGT for the rest of the mask -----------------------
    # mask in VGGT working res
    mask_vres = np.array(
        Image.fromarray(s_["mask"].astype(np.uint8) * 255).resize(
            (w_v, h_v), Image.NEAREST)) > 127

    # build a sparse "iToF coverage" mask at VGGT res (so VGGT doesn't double-up there)
    itof_cov = np.zeros((h_v, w_v), dtype=bool)
    u_v = np.clip(np.round(s_["u"] * sx).astype(int), 0, w_v - 1)
    v_v = np.clip(np.round(s_["v"] * sy).astype(int), 0, h_v - 1)
    itof_cov[v_v, u_v] = True
    # dilate by 1 px to avoid duplicates at fractional rounding
    from scipy.ndimage import binary_dilation
    itof_cov = binary_dilation(itof_cov, iterations=1)

    # final fill mask: inside box mask, NOT already covered by iToF, conf passes
    cf = conf_vggt[i]
    if mask_vres.any():
        c_thresh = float(np.percentile(cf[mask_vres], 30))
    else:
        c_thresh = 1.0
    fill = mask_vres & (~itof_cov) & (cf > c_thresh) & np.isfinite(depth_vggt[i])

    if fill.sum() == 0:
        continue
    pts_v = pts_vggt[i][fill]
    pts_v_aligned = transform(pts_v)
    rgb_v = (imgs_vggt[i][fill] * 255).astype(np.uint8)
    all_xyz.append(pts_v_aligned)
    all_rgb.append(rgb_v)
    all_src.append(np.ones(len(pts_v_aligned), dtype=np.uint8))

all_xyz = np.concatenate(all_xyz).astype(np.float32)
all_rgb = np.concatenate(all_rgb).astype(np.uint8)
all_src = np.concatenate(all_src)

# Optional outlier rejection: drop points absurdly far from the iToF anchor cloud
anch_min = P_ml2_anch.min(0); anch_max = P_ml2_anch.max(0)
margin = 0.5 * (anch_max - anch_min) + 0.05  # half bbox extent + 5cm
within = np.all((all_xyz >= anch_min - margin) & (all_xyz <= anch_max + margin), axis=1)
print(f"\nOutlier filter: kept {within.sum()} / {len(all_xyz)} points "
      f"(removed {len(all_xyz) - within.sum()} far outliers)")
all_xyz = all_xyz[within]; all_rgb = all_rgb[within]; all_src = all_src[within]

n_ml2  = int((all_src == 0).sum())
n_vggt = int((all_src == 1).sum())
print(f"\nHybrid cloud: {len(all_xyz):,} pts  ({n_ml2:,} iToF + {n_vggt:,} aligned VGGT)")
print(f"  ratio: VGGT/iToF = {n_vggt/max(n_ml2,1):.1f}×")


# ---------------------------------------------------------------------------
# 6. Save PLYs
# ---------------------------------------------------------------------------
def write_ply_bin(path, xyz, rgb):
    with open(path, "wb") as f:
        hdr = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        )
        f.write(hdr.encode("ascii"))
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                       ("r", "u1"), ("g", "u1"), ("b", "u1")])
        arr = np.empty(len(xyz), dtype=dt)
        arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        arr.tofile(f)

# A. RGB-textured combined cloud
write_ply_bin(OUT / "box_hybrid.ply", all_xyz, all_rgb)

# B. Source-coded combined cloud (red = iToF, blue = aligned VGGT)
src_rgb = np.where(all_src[:, None] == 0,
                   np.array([220, 50, 50], dtype=np.uint8),
                   np.array([60, 90, 220], dtype=np.uint8))
write_ply_bin(OUT / "box_hybrid_by_source.ply", all_xyz, src_rgb)

# C. ML2-only baseline
m = all_src == 0
write_ply_bin(OUT / "box_ml2_only.ply", all_xyz[m], all_rgb[m])

# D. VGGT-only (aligned)
m = all_src == 1
write_ply_bin(OUT / "box_vggt_only.ply", all_xyz[m], all_rgb[m])

# Save transform + diagnostics
np.savez(OUT / "alignment.npz",
         scale=s, R=R, t=t,
         rmse_m=rmse,
         n_anchors=len(P_ml2_anch),
         n_inliers=int(inliers.sum()),
         ransac_thresh_m=thresh)

print(f"\nSaved to {OUT}:")
for name in ["box_hybrid.ply", "box_hybrid_by_source.ply",
             "box_ml2_only.ply", "box_vggt_only.ply", "alignment.npz"]:
    p = OUT / name
    sz = p.stat().st_size / 1e6
    print(f"  {name:32s}  {sz:6.2f} MB")
