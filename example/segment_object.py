"""
segment_object.py
Segment an object in a Magic Leap 2 scan using SAM 2, then export a filtered
colored point cloud (PLY) containing only the depth points that project into
the segmented region.

Usage:
    python segment_object.py                 # auto-picks latest scan_*.png
    python segment_object.py scan_20260420_163045
    python segment_object.py scan_20260420_163045.png

Controls (after the image window opens):
    LEFT  CLICK   add an INCLUDE point on the object
    RIGHT CLICK   add an EXCLUDE point on the background
    R             reset all points
    ENTER         save the filtered object PLY and exit
    Q or ESC      quit without saving

Output (in the same folder):
    object_<timestamp>.ply         — filtered colored point cloud (with RGB)
    object_<timestamp>_depth.vtk   — same points, no color (ParaView-ready)
    object_<timestamp>_mask.png    — the binary mask used (for debugging)
"""

import os
import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

# ── Paths (hard-coded for clarity) ────────────────────────────────────────────
SAM2_REPO   = r"C:\Users\xiangb2\sam2"
CHECKPOINT  = r"C:\Users\xiangb2\sam2\checkpoints\sam2.1_hiera_large.pt"
MODEL_CFG   = "configs/sam2.1/sam2.1_hiera_l.yaml"
DATA_FOLDER = os.path.dirname(os.path.abspath(__file__))

# sam2 must be importable — it is installed editable from C:\Users\xiangb2\sam2
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ──────────────────────────────────────────────────────────────────────────────
def find_scan(arg):
    """Resolve a scan basename from an optional CLI argument, or pick the latest."""
    if arg:
        stem = os.path.splitext(os.path.basename(arg))[0]
        png = os.path.join(DATA_FOLDER, stem + ".png")
        csv = os.path.join(DATA_FOLDER, stem + ".csv")
    else:
        pngs = sorted(glob.glob(os.path.join(DATA_FOLDER, "scan_*.png")))
        if not pngs:
            print(f"ERROR: no scan_*.png files found in {DATA_FOLDER}")
            sys.exit(1)
        png  = pngs[-1]
        stem = os.path.splitext(os.path.basename(png))[0]
        csv  = os.path.join(DATA_FOLDER, stem + ".csv")

    if not os.path.exists(png):
        print(f"ERROR: missing {png}")
        sys.exit(1)
    if not os.path.exists(csv):
        print(f"ERROR: missing {csv}")
        sys.exit(1)
    return stem, png, csv


def load_csv(csv_path, image_height):
    """Load correspondence CSV as a structured numpy array.

    NOTE: Unity stores pixel arrays with (0,0) at the BOTTOM-LEFT, so the
    `pixel_v` column in the CSV uses bottom-left origin. PIL / numpy image
    arrays use TOP-LEFT origin. We flip v here so indexing `image[v, u]`
    and `mask[v, u]` works directly.
    """
    # header: pixel_u,pixel_v,world_x,world_y,world_z
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    u = data[:, 0].astype(np.int32)
    v = data[:, 1].astype(np.int32)
    v = image_height - 1 - v      # ← flip to match PIL/numpy image indexing
    xyz = data[:, 2:5].astype(np.float32)
    return u, v, xyz


def save_ply(path, xyz, rgb):
    """Write an ASCII PLY with XYZ + RGB per point."""
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(xyz, rgb):
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")


def save_vtk(path, xyz):
    """Write a legacy ASCII VTK PolyData file — ParaView opens this directly.
    No color, just the 3D depth points as vertices."""
    n = len(xyz)
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("Segmented object point cloud (depth only)\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n} float\n")
        for x, y, z in xyz:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
        # Each point becomes its own VERTICES cell so ParaView renders dots.
        f.write(f"VERTICES {n} {n * 2}\n")
        for i in range(n):
            f.write(f"1 {i}\n")


# ──────────────────────────────────────────────────────────────────────────────
class SegmentUI:
    def __init__(self, image, predictor, stem, u, v, xyz):
        self.image     = image      # H x W x 3 uint8 (RGB)
        self.predictor = predictor
        self.stem      = stem
        self.u         = u          # CSV pixel-u column
        self.v         = v          # CSV pixel-v column
        self.xyz       = xyz        # CSV world xyz column
        self.H, self.W = image.shape[:2]

        self.include_pts = []       # list of (x, y)
        self.exclude_pts = []
        self.current_mask = None    # H x W bool

        # Tell SAM 2 the image once — it caches features until set_image is called again
        self.predictor.set_image(image)

        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.fig.canvas.manager.set_window_title(f"Segment object — {stem}")
        self.ax.set_title(
            "LEFT click = include   |   RIGHT click = exclude   |   "
            "R = reset   |   ENTER = save PLY   |   Q = quit"
        )
        self.img_artist  = self.ax.imshow(image)
        self.mask_artist = None
        self.dot_artists = []
        self.info_text   = self.ax.text(
            0.01, 0.99, "", transform=self.ax.transAxes,
            va="top", ha="left",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="black"),
            fontsize=10,
        )
        self._update_info()

        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event",   self.on_key)

    # ── UI helpers ────────────────────────────────────────────────────────────
    def _update_info(self):
        pts_in  = len(self.include_pts)
        pts_out = len(self.exclude_pts)
        n_mask  = int(self.current_mask.sum()) if self.current_mask is not None else 0
        n_pts   = int(self.current_mask[self.v, self.u].sum()) if self.current_mask is not None else 0
        self.info_text.set_text(
            f"Include: {pts_in}   Exclude: {pts_out}\n"
            f"Mask pixels: {n_mask}\n"
            f"Depth points in mask: {n_pts} / {len(self.u)}"
        )

    def _redraw_dots(self):
        for a in self.dot_artists:
            a.remove()
        self.dot_artists = []
        for (x, y) in self.include_pts:
            self.dot_artists.append(self.ax.plot(x, y, "o", color="lime", markersize=10,
                                                 markeredgecolor="black")[0])
        for (x, y) in self.exclude_pts:
            self.dot_artists.append(self.ax.plot(x, y, "x", color="red", markersize=12,
                                                 markeredgewidth=3)[0])

    def _redraw_mask(self):
        if self.mask_artist is not None:
            self.mask_artist.remove()
            self.mask_artist = None
        if self.current_mask is not None:
            overlay = np.zeros((self.H, self.W, 4), dtype=np.float32)
            overlay[self.current_mask, 0] = 1.0   # red
            overlay[self.current_mask, 3] = 0.45  # alpha
            self.mask_artist = self.ax.imshow(overlay)

    def _predict(self):
        if not self.include_pts and not self.exclude_pts:
            self.current_mask = None
            return
        coords = np.array(self.include_pts + self.exclude_pts, dtype=np.float32)
        labels = np.array([1] * len(self.include_pts) + [0] * len(self.exclude_pts),
                          dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=coords,
            point_labels=labels,
            multimask_output=True,
        )
        best = int(np.argmax(scores))
        self.current_mask = masks[best].astype(bool)

    # ── Events ────────────────────────────────────────────────────────────────
    def on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        x, y = int(round(event.xdata)), int(round(event.ydata))
        if x < 0 or x >= self.W or y < 0 or y >= self.H:
            return
        if event.button == 1:    # left → include
            self.include_pts.append((x, y))
        elif event.button == 3:  # right → exclude
            self.exclude_pts.append((x, y))
        else:
            return
        self._predict()
        self._redraw_dots()
        self._redraw_mask()
        self._update_info()
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key in ("q", "escape"):
            print("Quitting without saving.")
            plt.close(self.fig)
        elif event.key == "r":
            self.include_pts = []
            self.exclude_pts = []
            self.current_mask = None
            self._redraw_dots()
            self._redraw_mask()
            self._update_info()
            self.fig.canvas.draw_idle()
        elif event.key == "enter":
            if self.current_mask is None:
                print("No mask yet — click at least one include point first.")
                return
            self.save()
            plt.close(self.fig)

    # ── Save ──────────────────────────────────────────────────────────────────
    def save(self):
        keep = self.current_mask[self.v, self.u]   # bool array, length = rows in CSV
        if keep.sum() == 0:
            print("No depth points fell inside the mask — nothing to save.")
            return

        kept_xyz = self.xyz[keep]
        kept_u   = self.u[keep]
        kept_v   = self.v[keep]
        # Sample RGB from the image at each kept pixel (option A)
        kept_rgb = self.image[kept_v, kept_u]      # (N, 3) uint8

        ply_path   = os.path.join(DATA_FOLDER, f"object_{self.stem[5:]}.ply")
        vtk_path   = os.path.join(DATA_FOLDER, f"object_{self.stem[5:]}_depth.vtk")
        mask_path  = os.path.join(DATA_FOLDER, f"object_{self.stem[5:]}_mask.png")

        save_ply(ply_path, kept_xyz, kept_rgb)
        save_vtk(vtk_path, kept_xyz)
        Image.fromarray((self.current_mask * 255).astype(np.uint8)).save(mask_path)

        print(f"\n✔ Saved {len(kept_xyz)} points:\n"
              f"  {ply_path}\n"
              f"  {vtk_path}\n"
              f"  {mask_path}")

    def run(self):
        plt.show()


# ──────────────────────────────────────────────────────────────────────────────
def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    stem, png_path, csv_path = find_scan(arg)
    print(f"Scan      : {stem}")
    print(f"Image     : {png_path}")
    print(f"CSV       : {csv_path}")

    image = np.array(Image.open(png_path).convert("RGB"))
    u, v, xyz = load_csv(csv_path, image.shape[0])
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    print(f"CSV rows  : {len(u)} depth points with color")

    print(f"\nLoading SAM 2 model on {torch.cuda.get_device_name(0)}...")
    sam2 = build_sam2(MODEL_CFG, CHECKPOINT, device="cuda")
    predictor = SAM2ImagePredictor(sam2)
    print(f"Model ready. GPU memory: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    ui = SegmentUI(image, predictor, stem, u, v, xyz)
    print("\nClick the object in the image window to segment it.")
    ui.run()


if __name__ == "__main__":
    main()
