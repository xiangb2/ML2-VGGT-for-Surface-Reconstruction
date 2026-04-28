# ML2 + VGGT for Surface Reconstruction

A reconstruction pipeline that fuses **Magic Leap 2** RGB-D captures (sparse, metric,
trusted poses from the device) with **[VGGT](https://github.com/facebookresearch/vggt)**
predictions (dense, learned geometry, relative scale) to produce a denser, textured
point cloud of a SAM 2-segmented object than either source alone.

The motivating failure mode: ML2's iToF sensor returns very few valid pixels on
glancing top surfaces and along high-curvature edges of textureless objects.
VGGT's depth head fills those holes; the iToF anchors put the VGGT geometry
into the ML2 metric world frame.

---

## What's in this repo

| File | What it does |
|------|--------------|
| `run_box_hybrid.py` | **Main pipeline.** Loads ML2 scans + SAM 2 masks from `example/`, runs VGGT, RANSAC-aligns VGGT to ML2 via Umeyama, exports a hybrid PLY. |
| `run_vggt.py` | Plain VGGT on a folder of JPEGs (auto-applies EXIF rotation). |
| `run_vggt_video.py` | Sample N evenly-spaced frames from a video and run VGGT on them. |
| `render_box_result.py` | Render diagnostic 2D scatter plots of the hybrid cloud for visual QA. |
| `make_flowchart.py` | Rebuild the editable PPTX flowchart of the pipeline (`ML2_VGGT_pipeline.pptx`). |
| `ML2_VGGT_pipeline.pptx` | Editable flowchart of the full pipeline (Stages 1–5). |
| `preview_flowchart.png` | PNG preview of the flowchart. |
| `example/` | Sample dataset — 5 ML2 box captures + 4 SAM 2 masks (see below). |

---

## Example dataset (`example/`)

A single object (a Magic Leap 2 box) captured from 5 viewpoints with the ML2
RGB camera + iToF depth, plus SAM 2 masks for 4 of the 5 views.

For each capture timestamp `<ts>`:

| File | Description |
|------|-------------|
| `scan_<ts>.png` | RGB image, 640×480. |
| `scan_<ts>.csv` | Sparse iToF points: `pixel_u, pixel_v, world_x, world_y, world_z`. **`pixel_v` uses Unity bottom-left origin** — flip with `v = H - 1 - v` for image indexing. World XYZ is metric, in the ML2 world frame. |
| `scan_<ts>.ply` | Same as the CSV but in PLY form (untextured). |
| `object_<ts>_mask.png` | Binary SAM 2 mask of the box, 640×480. |
| `object_<ts>.ply` | Sparse iToF points filtered by the mask, with per-pixel RGB. |
| `object_<ts>_depth.vtk` | Same filtered points, no colour, ParaView-ready. |

There's also a `liverphantom/` subfolder with a similar dataset of a liver
phantom (no masks yet — useful for the `run_box_hybrid.py` workflow once you
add SAM 2 masks).

The data is sparse on purpose: this is exactly the situation where iToF alone
under-covers an object and VGGT can help. ~5k iToF points per view inside the
mask; VGGT fills the rest.

---

## Setup

```bash
# 1. Clone this repo
git clone https://github.com/xiangb2/ML2-VGGT-for-Surface-Reconstruction.git
cd ML2-VGGT-for-Surface-Reconstruction

# 2. Clone VGGT alongside it (the scripts expect it at ./vggt_repo/)
git clone https://github.com/facebookresearch/vggt.git vggt_repo

# 3. Install Python deps
pip install numpy Pillow huggingface_hub einops safetensors scipy matplotlib python-pptx opencv-python lxml

# 4. Install PyTorch with the right CUDA build for your GPU.
#    For RTX 50-series (Blackwell, sm_120) you need a nightly with CUDA 12.8+.
#    Other GPUs: see https://pytorch.org/get-started/locally/
```

The first run downloads the VGGT-1B checkpoint (~3 GB) from Hugging Face into
the standard `~/.cache/huggingface/` directory.

---

## Quick start: hybrid box reconstruction

```bash
python run_box_hybrid.py
```

This reads `example/`, runs VGGT on the 5 RGB images, RANSAC-aligns to the
iToF anchors via Umeyama, and writes:

```
output_box_hybrid/
├── box_hybrid.ply              ← RGB-textured hybrid cloud (the deliverable)
├── box_hybrid_by_source.ply    ← red = iToF, blue = aligned VGGT (for inspection)
├── box_ml2_only.ply            ← iToF baseline
├── box_vggt_only.ply           ← aligned VGGT only
└── alignment.npz               ← (scale, R, t, RMSE, inlier counts)
```

Open `box_hybrid.ply` in **CloudCompare** or **MeshLab**.

Then optionally:

```bash
python render_box_result.py
# writes compare_ml2_vs_hybrid.png and hybrid_rgb_views.png to output_box_hybrid/
```

### Expected output (on the example dataset)

```
Total in-mask anchor pairs: ~5,800
RANSAC threshold = ~13 mm  (= 2% of bbox diagonal)
Inliers: ~73%
Inlier RMSE: ~8 mm
Hybrid cloud: ~80,000 pts  (~6,000 iToF + ~76,000 aligned VGGT, ~13× fill)
```

The 8 mm alignment RMSE is the floor for downstream uncertainty-aware fusion;
to push it lower you'll want bundle adjustment with ML2 poses as priors,
or per-view scale recovery if you can pull metric poses from the ML2 SDK.

---

## Pipeline overview

See `ML2_VGGT_pipeline.pptx` for the full, editable Stage 1–5 diagram. In short:

1. **Stage 1 — offline calibration:** RGB intrinsics, depth→RGB extrinsic,
   iToF noise model σ²_ml2, VGGT confidence calibration σ²_vggt.
2. **Stage 2 — per-view processing:** SAM 2 mask, RGB-D fusion → ML2 cloud,
   VGGT prediction → relative cloud.
3. **Stage 3 — decoupled alignment:** scale recovery from per-pixel iToF/VGGT
   ratios, optional BA, then 6-DoF camera-center alignment, then alignment
   residual diagnostic ε_align.
4. **Stage 4 — disagreement-aware fusion:** per-pixel normalised residual,
   connected-component analysis to separate coherent (MPI / SSS) from
   isolated disagreement, four-regime decision rule, TSDF integration.
5. **Stage 5 — validation:** phantom + CT ground truth, MPI-correction
   experiment, ex vivo / in vivo demos.

This repo currently implements an early version of Stages 2–3 with a 7-DoF
Umeyama alignment instead of the decoupled scale step. The CC-based fusion
(Stage 4) is not implemented yet.

---

## Notes & known limitations

- **Alignment is 7-DoF Umeyama** (couples scale + pose). VGGT pose error per
  view propagates into the alignment. Decoupling scale recovery from rigid
  alignment requires ML2 camera poses, which aren't in the example CSVs.
- **No iToF on the box top face** in the example dataset means rotation around
  the vertical axis is poorly constrained by the anchors. More views or a
  rotated capture would help.
- **σ_ml2 and σ_vggt are not calibrated** in this code — iToF anchors are
  trusted unconditionally and VGGT's confidence head is used only to drop the
  bottom 30% of pixels. The disagreement-aware four-regime fusion needs the
  calibration step before it can be turned on (see `ML2_VGGT_pipeline.pptx`,
  Stage 1.3).
- **GPU memory:** VGGT at 518×518 needs ~5 GB for ~6 frames. ~12 GB is enough
  for ~50 frames. Going to 1024×1024 quadruples token count → memory.

---

## License

The Python code in this repo is MIT. VGGT itself has its own license — see
the [VGGT repo](https://github.com/facebookresearch/vggt) before any
commercial use.
