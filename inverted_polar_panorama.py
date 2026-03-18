"""
inverted_polar_panorama.py
──────────────────────────
Convert an equirectangular (360°) panorama to a seam-free inverted ("Wee Planet")
polar projection.

Usage
-----
  python inverted_polar_panorama.py input.jpg output.jpg [--size N] [--angle DEG] [--show]
"""

import argparse
import os
import sys

import cv2
import numpy as np


def blend_seam(image: np.ndarray, blend_width_px: int) -> np.ndarray:
    """
    Crossfade the left and right edges of a panorama so that when the image
    is wrapped into a circle the join is invisible.

    A blend_width_px-wide strip on the right edge is alpha-blended with the
    corresponding strip from the left edge, producing a smooth transition.
    """
    h, w = image.shape[:2]
    bw = min(blend_width_px, w // 4)  # never blend more than 25% of width

    # Ramp: 1.0 at the far-right edge, 0.0 at (w - bw)
    ramp = np.linspace(0.0, 1.0, bw, dtype=np.float32)   # shape (bw,)
    ramp = ramp[np.newaxis, :, np.newaxis]                # (1, bw, 1) for broadcasting

    img_f = image.astype(np.float32)

    # Right strip of the image blends toward the matching left strip
    right_strip = img_f[:, w - bw:]          # pixels that will sit at the seam
    left_strip  = img_f[:, :bw]              # what the seam should look like

    blended = right_strip * (1.0 - ramp) + left_strip * ramp
    out = img_f.copy()
    out[:, w - bw:] = blended

    return out.astype(image.dtype)


def build_polar_maps(
    output_size: int,
    src_w: int,
    src_h: int,
    start_angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    half = output_size / 2.0
    R    = half

    u = np.arange(output_size, dtype=np.float64)
    v = np.arange(output_size, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)

    dx    = uu - (half - 0.5)
    dy    = vv - (half - 0.5)
    r     = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    # Radius → source X
    r_norm = np.clip(r / R, 0.0, 1.0)
    src_x  = (1.0 - r_norm) * (src_w - 1)

    # Angle → source Y, mapped into [0, src_h) for wrap-safe interpolation
    start_rad  = np.deg2rad(start_angle_deg)
    angle_norm = ((theta - start_rad) % (2.0 * np.pi)) / (2.0 * np.pi)
    src_y      = angle_norm * src_h   # [0, src_h) — top row tiled below handles boundary

    return src_x.astype(np.float32), src_y.astype(np.float32)


def inverted_polar_panorama(
    image: np.ndarray,
    output_size: int = 1024,
    start_angle_deg: float = 0.0,
    border_mode: int = cv2.BORDER_REFLECT,
    seam_blend_px: int = 60,
) -> np.ndarray:
    src_h, src_w = image.shape[:2]

    # 1. Blend left/right edges of the panorama so the wrap join is invisible
    if seam_blend_px > 0:
        image = blend_seam(image, seam_blend_px)

    # 2. Tile one extra row at bottom so bilinear interp wraps the angle axis cleanly
    tiled = np.concatenate([image, image[:1, :]], axis=0)

    # 3. Build remap tables
    map_x, map_y = build_polar_maps(output_size, src_w, src_h, start_angle_deg)

    # 4. Remap
    remapped = cv2.remap(
        tiled,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=0,
    )

    if remapped.ndim == 2:
        remapped = cv2.cvtColor(remapped, cv2.COLOR_GRAY2BGR)

    return remapped


_BORDER_MAP = {
    "reflect": cv2.BORDER_REFLECT,
    "wrap":    cv2.BORDER_WRAP,
    "black":   cv2.BORDER_CONSTANT,
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert an equirectangular panorama to a seam-free inverted polar image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input",  help="Input equirectangular panorama.")
    parser.add_argument("output", nargs="?", default="wee_planet.jpg", help="Output image file path.")
    parser.add_argument("--size",  type=int,   default=1024, help="Side length of square output (pixels).")
    parser.add_argument("--angle", type=float, default=0.0,
                        help="Rotate the panorama in the output circle (degrees).")
    parser.add_argument("--blend", type=int,   default=60,
                        help="Width in pixels of the seam blend zone on the source panorama. "
                             "Increase if seam is still visible, decrease if content looks smeared.")
    parser.add_argument("--border", choices=list(_BORDER_MAP), default="reflect",
                        help="Border fill for the radius axis.")
    parser.add_argument("--show",  action="store_true", help="Preview result in an OpenCV window.")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.input):
        print(f"ERROR: Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    img = cv2.imread(args.input, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"ERROR: Failed to read image: {args.input}", file=sys.stderr)
        sys.exit(1)

    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    result = inverted_polar_panorama(
        img,
        output_size=args.size,
        start_angle_deg=args.angle,
        border_mode=_BORDER_MAP[args.border],
        seam_blend_px=args.blend,
    )

    cv2.imwrite(args.output, result)
    print(f"Saved: {args.output}  ({args.size}x{args.size} px)")

    if args.show:
        cv2.imshow("Input panorama", img)
        cv2.imshow("Wee Planet", result)
        print("Press any key to close ...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()