"""
2D Image → Cartoon Converter
Uses Hugging Face Inference Providers (free tier) + FLUX.1-schnell for
AI-powered cartoonification.

Strategy:
  1. Analyse the input image with basic CV to extract dominant colours,
     subjects, and composition description.
  2. Build a rich cartoon-style prompt from that analysis.
  3. Send to FLUX.1-schnell via HF InferenceClient (text-to-image).
  4. Save the result.

Requires:
  pip install huggingface_hub Pillow opencv-python numpy

Usage:
  $env:HF_TOKEN = "hf_..."          # PowerShell
  export HF_TOKEN=hf_...            # bash/zsh

  python cartoon_converter.py input.jpg output.png
  python cartoon_converter.py input.jpg output.png --style ghibli
  python cartoon_converter.py input.jpg output.png --style comic
"""

import os
import sys
import argparse
import textwrap
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from huggingface_hub import InferenceClient


# ── Style prompt templates ────────────────────────────────────────────────────

STYLE_PROMPTS = {
    "standard": (
        "cartoon illustration, {description}, "
        "flat cel-shaded colors, bold black outlines, vibrant palette, "
        "clean animation style, high quality digital art"
    ),
    "ghibli": (
        "Studio Ghibli anime style illustration, {description}, "
        "soft watercolor textures, painterly backgrounds, warm lighting, "
        "hand-drawn feel, Miyazaki aesthetic, beautiful detailed scenery"
    ),
    "comic": (
        "comic book illustration, {description}, "
        "bold ink outlines, halftone dot shading, high contrast, "
        "Marvel/DC style, dynamic composition, vivid primary colors"
    ),
    "pixar": (
        "Pixar 3D animation style, {description}, "
        "smooth subsurface shading, expressive features, cinematic lighting, "
        "highly detailed, warm color grading, family-friendly"
    ),
    "sketch": (
        "pencil sketch cartoon, {description}, "
        "clean line art, cross-hatching, monochrome with subtle color washes, "
        "hand-drawn illustration, sketchbook style"
    ),
}

# Model — FLUX.1-schnell is fast, free-tier compatible, high quality
MODEL = "black-forest-labs/FLUX.1-schnell"


# ── Image analysis ────────────────────────────────────────────────────────────

def _dominant_colors(image_bgr: np.ndarray, k: int = 4) -> list[str]:
    """Return k dominant colours as English descriptions."""
    pixels = image_bgr.reshape(-1, 3).astype(np.float32)
    # Subsample for speed
    if len(pixels) > 5000:
        idx = np.random.choice(len(pixels), 5000, replace=False)
        pixels = pixels[idx]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(
        pixels, k, None, criteria, attempts=2, flags=cv2.KMEANS_RANDOM_CENTERS
    )

    color_names = []
    for b, g, r in centers.astype(int):
        h, s, v = _bgr_to_hsv_approx(b, g, r)
        color_names.append(_hsv_to_name(h, s, v))
    return list(dict.fromkeys(color_names))  # dedupe, preserve order


def _bgr_to_hsv_approx(b, g, r):
    r, g, b = r / 255, g / 255, b / 255
    cmax, cmin = max(r, g, b), min(r, g, b)
    delta = cmax - cmin
    v = cmax
    s = 0 if cmax == 0 else delta / cmax
    if delta == 0:
        h = 0
    elif cmax == r:
        h = 60 * (((g - b) / delta) % 6)
    elif cmax == g:
        h = 60 * (((b - r) / delta) + 2)
    else:
        h = 60 * (((r - g) / delta) + 4)
    return h, s, v


def _hsv_to_name(h, s, v) -> str:
    if v < 0.2:
        return "dark"
    if s < 0.15:
        return "white" if v > 0.8 else "gray"
    if h < 15 or h >= 345:
        return "red"
    if h < 45:
        return "orange"
    if h < 70:
        return "yellow"
    if h < 150:
        return "green"
    if h < 195:
        return "cyan"
    if h < 255:
        return "blue"
    if h < 290:
        return "purple"
    return "pink"


def _scene_complexity(image_bgr: np.ndarray) -> str:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    density = edges.sum() / (edges.size * 255)
    if density < 0.03:
        return "simple, minimal background"
    if density < 0.08:
        return "moderately detailed scene"
    return "complex, highly detailed scene"


def _brightness_desc(image_bgr: np.ndarray) -> str:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].mean()
    if v < 80:
        return "dark, moody lighting"
    if v < 160:
        return "natural lighting"
    return "bright, well-lit"


def build_image_description(image_bgr: np.ndarray) -> str:
    """Derive a short natural-language description from the image."""
    colors = _dominant_colors(image_bgr, k=3)
    complexity = _scene_complexity(image_bgr)
    brightness = _brightness_desc(image_bgr)
    h, w = image_bgr.shape[:2]
    orientation = "landscape" if w > h else "portrait" if h > w else "square"

    color_str = ", ".join(colors[:3]) + " color palette"
    return f"{orientation} composition, {color_str}, {brightness}, {complexity}"


# ── Core conversion ───────────────────────────────────────────────────────────

def cartoonify(
    input_path: str,
    output_path: str,
    style: str = "standard",
    custom_prompt: str | None = None,
    width: int = 1024,
    height: int = 1024,
    num_inference_steps: int = 4,
) -> None:
    """
    Convert an image to cartoon style using FLUX.1-schnell via HF Inference.

    Args:
        input_path:           Source image path.
        output_path:          Where to save the cartoon image.
        style:                Style preset key.
        custom_prompt:        Fully override the generated prompt.
        width / height:       Output resolution (multiples of 8).
        num_inference_steps:  FLUX schnell works well at 4 steps.
    """
    input_path  = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise EnvironmentError(
            "HF_TOKEN not set.\n"
            "  PowerShell : $env:HF_TOKEN = 'hf_...'\n"
            "  bash/zsh   : export HF_TOKEN=hf_...\n"
            "Get a free token at https://huggingface.co/settings/tokens\n"
            "(Enable 'Make calls to Inference Providers' permission)"
        )

    # ── Analyse input image ───────────────────────────────────────────────────
    img_bgr = cv2.imread(str(input_path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {input_path}")

    description = build_image_description(img_bgr)
    print(f"Image analysis : {description}")

    # ── Build prompt ──────────────────────────────────────────────────────────
    if custom_prompt:
        prompt = custom_prompt
    else:
        template = STYLE_PROMPTS.get(style, STYLE_PROMPTS["standard"])
        prompt = template.format(description=description)

    print(f"Style          : {style}")
    print(f"Model          : {MODEL}")
    print(f"Prompt         : {textwrap.shorten(prompt, 120)}")

    # ── Call HF Inference ─────────────────────────────────────────────────────
    client = InferenceClient(provider="auto", api_key=token)

    print("Generating cartoon image… (this may take 10–30s)")
    result: Image.Image = client.text_to_image(
        prompt,
        model=MODEL,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(str(output_path))
    print(f"✓ Cartoon saved → {output_path}  ({result.width}×{result.height})")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cartoon_converter",
        description="AI-powered 2D image → cartoon converter (FLUX.1-schnell via HF).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input",  help="Path to the input image.")
    p.add_argument("output", help="Path to save the cartoon output.")
    p.add_argument(
        "--style",
        choices=list(STYLE_PROMPTS.keys()),
        default="standard",
        help="Cartoon style preset.",
    )
    p.add_argument("--prompt",  help="Fully custom prompt (overrides style).")
    p.add_argument("--width",   type=int, default=1024, help="Output width in pixels.")
    p.add_argument("--height",  type=int, default=1024, help="Output height in pixels.")
    p.add_argument("--steps",   type=int, default=4,    help="Diffusion steps (4 is ideal for schnell).")
    return p


def main() -> None:
    args = _parser().parse_args()
    try:
        cartoonify(
            args.input,
            args.output,
            style=args.style,
            custom_prompt=args.prompt,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
        )
    except (FileNotFoundError, EnvironmentError, ValueError, RuntimeError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()