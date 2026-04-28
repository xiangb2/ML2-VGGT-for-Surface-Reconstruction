"""Build an editable PowerPoint flowchart for the ML2 + VGGT liver pipeline."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

prs = Presentation()
prs.slide_width = Inches(16); prs.slide_height = Inches(9)
slide = prs.slides.add_slide(prs.slide_layouts[6])

NAVY = RGBColor(0x1E, 0x27, 0x61)
INK = RGBColor(0x21, 0x29, 0x5C)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x2C, 0x5F, 0x2D)
GREY = RGBColor(0x55, 0x55, 0x55)
FILL_LIGHT = RGBColor(0xF5, 0xF7, 0xFB)

def add_box(x, y, w, h, title, sub="", *,
            fill=FILL_LIGHT, line=NAVY, line_w=1.25,
            title_color=NAVY, sub_color=GREY,
            title_size=13, sub_size=10):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line; shp.line.width = Pt(line_w)
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = title
    r.font.name = "Calibri"; r.font.size = Pt(title_size); r.font.bold = True
    r.font.color.rgb = title_color
    if sub:
        for line_text in sub.split("\n"):
            p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
            r2 = p2.add_run(); r2.text = line_text
            r2.font.name = "Calibri"; r2.font.size = Pt(sub_size)
            r2.font.color.rgb = sub_color
    return shp

def add_label(x, y, w, h, text, *, size=22, bold=True, color=INK, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    r.font.name = "Calibri"
    return tb

def arrow(x1, y1, x2, y2, *, color=INK, width=1.5, dash=False, head=True):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                       Inches(x1), Inches(y1),
                                       Inches(x2), Inches(y2))
    conn.line.color.rgb = color; conn.line.width = Pt(width)
    ln = conn.line._get_or_add_ln()
    if dash:
        d = etree.SubElement(ln, qn("a:prstDash")); d.set("val", "dash")
    if head:
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")
    return conn

# =======================================================================
# STAGE 1
# =======================================================================
add_label(0.4, 0.12, 6, 0.4, "Stage 1: Offline Calibration", size=22)

s1y = 0.55
add_box(0.6, s1y, 3.4, 0.78, "Checkerboard capture",
        "ML2 RGB camera, multiple poses")
add_box(0.6, s1y + 0.95, 3.4, 0.78, "RGB Intrinsics K, distortion",
        "fx, fy, cx, cy, FOV")
arrow(0.6 + 1.7, s1y + 0.78, 0.6 + 1.7, s1y + 0.95)

add_box(4.6, s1y, 3.6, 0.78, "ML2 SDK query",
        "RGB ↔ Depth extrinsic")
add_box(4.6, s1y + 0.95, 3.6, 0.78, "Transform T (Depth → RGB)",
        "Rotation and translation")
arrow(4.6 + 1.8, s1y + 0.78, 4.6 + 1.8, s1y + 0.95)

# Legend in top-right (uses dead space)
add_label(9.5, 0.55, 3, 0.3, "Legend", size=12, color=GREY, bold=True)
arrow(9.5, 0.95, 10.1, 0.95, color=INK)
add_label(10.2, 0.83, 5, 0.3, "Data flow", size=11, color=GREY, bold=False)
arrow(9.5, 1.30, 10.1, 1.30, color=RED, dash=True)
add_label(10.2, 1.18, 6, 0.3, "Pixel correspondence (relative ↔ metric)",
          size=11, color=GREY, bold=False)
arrow(9.5, 1.65, 10.1, 1.65, color=INK, dash=True)
add_label(10.2, 1.53, 6, 0.3, "Mask supply (SAM 2 → liver-cloud extraction)",
          size=11, color=GREY, bold=False)

# =======================================================================
# STAGE 2
# =======================================================================
add_label(0.4, 2.55, 8, 0.4, "Stage 2: Liver Reconstruction", size=22)

# ---- Column 1: Inputs ----
add_box(0.3, 3.05, 2.4, 0.85, "RGB images {I₁ … Iₙ}",
        "Multi-view ML2 captures")
add_box(0.3, 4.55, 2.4, 0.85, "Depth maps {D₁ … Dₙ}",
        "iToF, 0.2 – 1.0 m, valid mask Vᵢ")

# ---- Column 2: Processing ----
b_vggt = add_box(3.0, 3.05, 2.4, 0.85, "VGGT Reconstruction",
        "Whole scene + cameras (relative scale)")
b_fuse = add_box(3.0, 4.55, 2.4, 0.85, "RGB-D Fusion",
        "Using K, T → ML2 world frame")
b_sam = add_box(3.0, 6.10, 2.4, 0.85, "SAM 2",
        "Liver mask Mᵢ (per view)")

# ---- Column 3: Liver clouds + comprehensive ----
b_vggtL = add_box(5.7, 3.05, 2.4, 0.85, "VGGT Liver Cloud",
                  "Relative scale, in VGGT frame")
b_ml2L = add_box(5.7, 4.55, 2.4, 0.85, "ML2 Liver Cloud (per view)",
                 "Metric, in ML2 world frame")
b_compr = add_box(5.7, 5.95, 2.4, 1.05, "Comprehensive ML2 Surface",
                  "Direct concat in ML2 world frame\n(holes where iToF fails)")

# ---- Column 4: Alignment (red) ----
b_align = add_box(8.4, 3.55, 3.1, 1.55,
        "Similarity Alignment  (Umeyama, 7-DoF)",
        "Inputs: pixel-corresp pairs (P_ML2, P_VGGT)\n"
        "  inside Mᵢ  AND  iToF valid (Vᵢ)\n"
        "Solve:  P_ML2 ≈ s · R · P_VGGT + t\n"
        "Output: (R, t, s) → applied to ALL VGGT pts",
        fill=RGBColor(0xFD, 0xEC, 0xEA),
        line=RED, line_w=2.5, title_color=RED,
        title_size=13, sub_size=10)

b_aligned = add_box(8.4, 5.45, 3.1, 0.85, "Aligned VGGT Cloud",
                    "Metric, in ML2 world frame")

# ---- Column 5: Hybrid + Final ----
b_hybrid = add_box(11.8, 4.50, 3.9, 1.4, "Hybrid Fusion Rule",
        "Per pixel:\n"
        "  iToF valid → ML2 point\n"
        "  iToF invalid → aligned VGGT point\n"
        "(confidence-weighted blend at boundaries)")

b_final = add_box(11.8, 7.20, 3.9, 1.05,
        "Most Accurate Liver Reconstruction",
        "Metric · ML2 world frame · gap-free",
        fill=RGBColor(0xE6, 0xF2, 0xE6),
        line=GREEN, title_color=GREEN, line_w=2.0,
        title_size=14, sub_size=10)

# =======================================================================
# ARROWS
# =======================================================================
# RGB → VGGT, RGB-D Fusion, SAM 2
arrow(2.7, 3.475, 3.0, 3.475)                    # RGB → VGGT
arrow(2.7, 3.475, 3.0, 4.975, color=GREY)        # RGB → RGBD (diagonal)
arrow(2.7, 3.475, 3.0, 6.525, color=GREY)        # RGB → SAM2 (long diagonal)

# Depth → RGBD Fusion
arrow(2.7, 4.975, 3.0, 4.975)

# Processing → Liver clouds (mask is APPLIED, not an input — solid arrow + small note)
arrow(5.4, 3.475, 5.7, 3.475)                    # VGGT → VGGT Liver
arrow(5.4, 4.975, 5.7, 4.975)                    # RGBD Fusion → ML2 Liver

# SAM 2 supplies the mask Mᵢ to both liver clouds (dashed)
arrow(5.4, 6.525, 5.7, 5.0,  color=INK, dash=True)   # SAM2 → ML2 Liver Cloud
arrow(5.4, 6.525, 5.7, 3.85, color=INK, dash=True)   # SAM2 → VGGT Liver Cloud

# ML2 Liver Cloud → Comprehensive ML2 Surface
arrow(6.9, 5.4, 6.9, 5.95)

# VGGT Liver Cloud → Alignment (RED dashed = correspondence input)
arrow(8.1, 3.475, 8.4, 4.0, color=RED, dash=True)

# Comprehensive ML2 → Alignment (RED dashed)
arrow(8.1, 6.475, 8.4, 4.7, color=RED, dash=True)

# Alignment → Aligned VGGT Cloud
arrow(9.95, 5.10, 9.95, 5.45, color=RED, width=2.0)

# Aligned VGGT Cloud → Hybrid Fusion (clean horizontal)
arrow(11.5, 5.875, 11.8, 5.875)

# Comprehensive ML2 → Hybrid Fusion (L-shape, routed below Aligned VGGT box)
arrow(8.1, 6.475, 11.65, 6.475, head=False)   # horizontal under Aligned VGGT
arrow(11.65, 6.475, 11.8, 5.90)                # up into Hybrid bottom-left

# Hybrid Fusion → Most Accurate
arrow(13.75, 5.90, 13.75, 7.20, color=GREEN, width=2.0)

# Apply-mask annotations on the two extraction arrows
add_label(5.42, 3.21, 0.4, 0.25, "× Mᵢ", size=10, bold=True, color=NAVY)
add_label(5.42, 4.71, 0.4, 0.25, "× Mᵢ", size=10, bold=True, color=NAVY)

# Note under alignment box explaining the change
add_label(8.4, 5.16, 3.1, 0.28,
          "Replaces scalar metric/relative ratio with full 7-DoF fit",
          size=9, bold=False, color=RED, align=PP_ALIGN.CENTER)

from pathlib import Path
out = Path(__file__).resolve().parent / "ML2_VGGT_pipeline.pptx"
prs.save(str(out))
print("Saved:", out)
