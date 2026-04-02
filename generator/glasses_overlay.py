"""
glasses_overlay.py — Realistic glasses compositing using face geometry.

Pipeline:
  1. Auto-crop glasses image to bounding box of its frame (removes white padding).
  2. Darkness-based alpha: only dark frame pixels opaque, clear lenses transparent.
  3. Estimate eye and nose-bridge positions (OpenCV DNN → FFHQ fallback).
  4. Scale and position the frame over the eyes.
  5. Drop shadow beneath the frame for depth.
  6. Nose-bridge occlusion: the original nose region is pasted back on top of the
     glasses so the nose appears to rest in front of the bridge — the single most
     important cue that makes glasses look worn rather than floating.
"""

import os
import math
import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GLASSES_DIR  = os.path.join(PROJECT_ROOT, "generator", "glasses")

# ── OpenCV face/eye landmark detection ───────────────────────────────────────

_face_cascade = None
_eye_cascade  = None

def _ensure_cv():
    global _face_cascade, _eye_cascade
    if _face_cascade is not None:
        return
    try:
        import cv2
        _face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        _eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
    except Exception as exc:
        print(f"[glasses_overlay] cv2 unavailable: {exc}")


def _detect_eye_positions_cv(face_rgb: np.ndarray):
    """
    Detect both eyes using OpenCV Haar cascades.
    Returns (left_outer_xy, right_outer_xy, iris_mid_y) or None.
    """
    _ensure_cv()
    if _face_cascade is None:
        return None
    try:
        import cv2
        h, w = face_rgb.shape[:2]
        gray  = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)

        # Limit eye search to upper half of face
        roi_y2 = int(h * 0.60)
        roi    = gray[:roi_y2]

        # Loose params: works well on FFHQ faces (high quality, frontal)
        eyes = _eye_cascade.detectMultiScale(
            roi, scaleFactor=1.05, minNeighbors=4,
            minSize=(int(w * 0.05), int(h * 0.04)),
            maxSize=(int(w * 0.25), int(h * 0.20)),
        )

        if len(eyes) < 2:
            return None

        # Sort eyes by x → left, right (in image coordinates)
        eyes = sorted(eyes, key=lambda e: e[0])[:2]
        (lx, ly, lw, lh), (rx, ry, rw, rh) = eyes[0], eyes[1]

        # Use outer edges as "outer canthus" approximations
        left_outer  = (lx, ly + lh // 2)
        right_outer = (rx + rw, ry + rh // 2)
        iris_mid_y  = (left_outer[1] + right_outer[1]) // 2

        print(f"[glasses_overlay] cv2 eyes: L={left_outer} R={right_outer} iris_y={iris_mid_y}")
        return left_outer, right_outer, iris_mid_y

    except Exception as exc:
        print(f"[glasses_overlay] cv2 detection failed: {exc}")
        return None


def _ffhq_fallback(w: int, h: int):
    """
    Hardcoded proportions for FFHQ 1024×1024 aligned faces.
    Iris centres at ~40 % from top; outer canthi at ~27 % / ~73 % from left.
    """
    iris_y = int(h * 0.40)
    lo     = (int(w * 0.27), iris_y)
    ro     = (int(w * 0.73), iris_y)
    print(f"[glasses_overlay] FFHQ fallback: lo={lo} ro={ro} iris_y={iris_y}")
    return lo, ro, iris_y


# ── Glasses image preparation ─────────────────────────────────────────────────

def _crop_to_frame(img: Image.Image, dark_thresh: int = 120, pad: int = 14) -> Image.Image:
    """
    Crop the glasses image to the tight bounding box of its dark frame pixels
    plus a small pad.  Removes excess white padding from product photos so the
    aspect ratio after scaling is correct.
    """
    arr  = np.array(img.convert("RGB"), dtype=np.float32)
    dark = arr.mean(axis=2) < dark_thresh    # True where frame pixels are

    rows = np.any(dark, axis=1)
    cols = np.any(dark, axis=0)
    if not rows.any():
        return img

    h, w = arr.shape[:2]
    r0 = max(0,   int(np.argmax(rows))              - pad)
    r1 = min(h-1, int(len(rows) - 1 - np.argmax(rows[::-1])) + pad)
    c0 = max(0,   int(np.argmax(cols))              - pad)
    c1 = min(w-1, int(len(cols) - 1 - np.argmax(cols[::-1])) + pad)

    return img.crop((c0, r0, c1 + 1, r1 + 1))


def _make_frame_alpha(img: Image.Image) -> Image.Image:
    """
    RGBA where only dark frame pixels are opaque.
    Background (white) and clear lens area become fully transparent.
    Gaussian-smoothed alpha edge — no hard jaggies.
    """
    rgb  = img.convert("RGB")
    arr  = np.array(rgb, dtype=np.float32)
    dark = 255.0 - arr.mean(axis=2)          # 0 = white, 255 = black

    lo, hi = 25.0, 95.0
    alpha  = np.clip((dark - lo) / (hi - lo), 0.0, 1.0) * 255.0

    alpha_pil  = Image.fromarray(alpha.astype(np.uint8), mode="L")
    alpha_soft = alpha_pil.filter(ImageFilter.GaussianBlur(radius=1.5))

    r, g, b = rgb.split()
    return Image.merge("RGBA", (r, g, b, alpha_soft))


def _make_drop_shadow(frames_rgba: Image.Image,
                      blur: int = 6, opacity: float = 0.28) -> Image.Image:
    """Soft black drop shadow with the same shape as the frame alpha."""
    arr = np.array(frames_rgba, dtype=np.float32)
    shadow = np.zeros_like(arr)
    shadow[:, :, 3] = arr[:, :, 3] * opacity
    shadow_pil = Image.fromarray(shadow.astype(np.uint8), "RGBA")
    return shadow_pil.filter(ImageFilter.GaussianBlur(radius=blur))


# ── Main compositing function ─────────────────────────────────────────────────

def overlay_glasses(face_img: Image.Image, glasses_path: str) -> Image.Image:
    """
    Overlay glasses frames realistically onto face_img:
      - Drop shadow adds depth.
      - Nose-bridge occlusion lets the nose appear in front of the bridge.

    Args:
        face_img:     PIL Image (RGB) — the generated face.
        glasses_path: Path to glasses image (JPEG/PNG with white background).

    Returns:
        PIL Image (RGB) with glasses composited naturally onto the face.
    """
    face_img = face_img.convert("RGB")
    face_rgb  = np.array(face_img)
    fh, fw    = face_rgb.shape[:2]

    # ── 1. Eye positions ──────────────────────────────────────────────────────
    result = _detect_eye_positions_cv(face_rgb) or _ffhq_fallback(fw, fh)
    left_outer, right_outer, iris_mid_y = result

    if left_outer[0] > right_outer[0]:
        left_outer, right_outer = right_outer, left_outer

    # ── 2. Prepare glasses ────────────────────────────────────────────────────
    glasses_src     = Image.open(glasses_path).convert("RGB")
    glasses_cropped = _crop_to_frame(glasses_src)

    eye_span = max(right_outer[0] - left_outer[0], 1)
    h_pad    = int(eye_span * 0.20)
    g_w      = eye_span + 2 * h_pad
    aspect   = glasses_cropped.height / max(glasses_cropped.width, 1)
    g_h      = int(g_w * aspect)

    glasses_rgba = _make_frame_alpha(glasses_cropped).resize((g_w, g_h), Image.LANCZOS)

    print(f"[glasses_overlay] cropped={glasses_cropped.size} "
          f"g_w={g_w} g_h={g_h} eye_span={eye_span}")

    # ── 3. Head-tilt rotation ─────────────────────────────────────────────────
    dy    = right_outer[1] - left_outer[1]
    dx    = right_outer[0] - left_outer[0] + 1e-9
    angle = math.degrees(math.atan2(dy, dx))
    if abs(angle) > 0.5:
        glasses_rgba = glasses_rgba.rotate(
            -angle, expand=True, resample=Image.BICUBIC,
            fillcolor=(0, 0, 0, 0),
        )

    # ── 4. Paste position ─────────────────────────────────────────────────────
    paste_x = max(0, min(left_outer[0] - h_pad,  fw - glasses_rgba.width))
    paste_y = max(0, min(iris_mid_y - glasses_rgba.height // 2,
                         fh - glasses_rgba.height))

    print(f"[glasses_overlay] paste=({paste_x},{paste_y}) iris_y={iris_mid_y}")

    # ── 5. Composite: shadow → frames → nose occlusion ────────────────────────
    face_rgba = face_img.convert("RGBA")

    # Drop shadow (offset 3 px down)
    shadow = _make_drop_shadow(glasses_rgba)
    sx = max(0, min(paste_x,     fw - shadow.width))
    sy = max(0, min(paste_y + 3, fh - shadow.height))
    face_rgba.paste(shadow, (sx, sy), shadow)

    # Glasses frames
    face_rgba.paste(glasses_rgba, (paste_x, paste_y), glasses_rgba)

    # ── 6. Nose-bridge occlusion ──────────────────────────────────────────────
    # The nose bridge of the glasses sits at the centre of the face just at
    # iris level.  Paste the original face pixels back over that small region
    # so the nose appears to rest in front of the glasses bridge.
    nose_cx = fw // 2
    nose_cy = iris_mid_y + int(fh * 0.015)   # just below the iris line

    # Ellipse size: ~3.5% of width, ~2.5% of height
    rx = max(int(fw * 0.035), 12)
    ry = max(int(fh * 0.025), 8)

    # Soft elliptical mask centred on nose bridge
    yy, xx = np.mgrid[0:fh, 0:fw]
    dist2   = ((xx - nose_cx) / rx) ** 2 + ((yy - nose_cy) / ry) ** 2
    # dist2==1 → edge; dist2==0 → fully opaque centre
    # Smooth falloff: full at centre, 0 beyond radius 1.4
    nose_alpha_f = np.clip((1.4 - dist2) / 1.4, 0.0, 1.0) * 255.0
    nose_alpha   = Image.fromarray(
        nose_alpha_f.astype(np.uint8), mode="L"
    ).filter(ImageFilter.GaussianBlur(radius=4))

    # Build nose patch from original face
    orig_rgba          = np.array(face_img.convert("RGBA"), dtype=np.uint8)
    orig_rgba[:, :, 3] = np.array(nose_alpha, dtype=np.uint8)
    face_rgba.paste(Image.fromarray(orig_rgba, "RGBA"), (0, 0),
                    Image.fromarray(orig_rgba, "RGBA"))

    return face_rgba.convert("RGB")
