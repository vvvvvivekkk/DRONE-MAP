"""
Domain-randomization augmentations beyond Ultralytics defaults.

These target the specific sim-to-real gap we see on Indian aerial imagery:
  - Haze / fog (Delhi winter)
  - Dust (common in North Indian plains)
  - Rain streaks (monsoon ops)
  - Motion blur (gusty approach)
  - Chromatic aberration (cheap camera on cheap drone)

Apply at training time via Ultralytics' `on_preprocess_batch` callback,
or offline in a pre-processing pass that doubles your dataset.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter


def add_haze(img: np.ndarray, density: float = 0.3, tint: tuple[int, int, int] = (200, 200, 210)) -> np.ndarray:
    """Alpha-blend a flat tinted layer over the image. density in [0, 1]."""
    density = float(np.clip(density, 0.0, 1.0))
    haze = np.full_like(img, tint, dtype=np.uint8)
    return (img.astype(np.float32) * (1 - density) + haze.astype(np.float32) * density).astype(np.uint8)


def add_dust(img: np.ndarray, intensity: float = 0.2) -> np.ndarray:
    """Noisy brown-ish particulate layer."""
    intensity = float(np.clip(intensity, 0.0, 1.0))
    noise = np.random.rand(*img.shape[:2])
    dust = (noise < intensity * 0.02).astype(np.float32)  # sparse particles
    dust_color = np.array([160, 130, 90], dtype=np.float32)
    mask = dust[..., None]
    out = img.astype(np.float32) * (1 - mask) + dust_color * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def add_rain(img: np.ndarray, density: float = 0.4, length_px: int = 20, angle_deg: float = -15.0) -> np.ndarray:
    """
    Draw slanted white streaks on top of the image.
    `density` in [0, 1] controls streak count; `length_px` is the streak length.
    """
    density = float(np.clip(density, 0.0, 1.0))
    H, W = img.shape[:2]
    canvas = Image.fromarray(img.copy())
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    n_streaks = int(density * W * H / 3000)
    a = np.deg2rad(angle_deg)
    dx, dy = int(length_px * np.sin(a)), int(length_px * np.cos(a))
    for _ in range(n_streaks):
        x = random.randint(0, W - 1)
        y = random.randint(0, H - 1)
        draw.line([(x, y), (x + dx, y + dy)], fill=(230, 230, 240), width=1)
    blurred = canvas.filter(ImageFilter.GaussianBlur(radius=0.7))
    return np.array(blurred)


def add_motion_blur(img: np.ndarray, kernel_size: int = 9, angle_deg: float = 0.0) -> np.ndarray:
    """Directional motion blur (gusty approach, drone yaw)."""
    kernel_size = max(3, kernel_size | 1)  # odd, >= 3
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    a = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(a), np.sin(a)
    center = kernel_size // 2
    rot_kernel = np.zeros_like(kernel)
    for i in range(kernel_size):
        for j in range(kernel_size):
            ii = int(round((i - center) * cos_a - (j - center) * sin_a + center))
            jj = int(round((i - center) * sin_a + (j - center) * cos_a + center))
            if 0 <= ii < kernel_size and 0 <= jj < kernel_size:
                rot_kernel[ii, jj] = kernel[i, j]
    s = rot_kernel.sum()
    if s > 0:
        rot_kernel /= s

    # Simple convolution via PIL
    from PIL import ImageFilter
    pil = Image.fromarray(img).filter(ImageFilter.Kernel(
        (kernel_size, kernel_size),
        rot_kernel.flatten().tolist(),
        scale=1.0,
        offset=0,
    ))
    return np.array(pil)


def add_chromatic_aberration(img: np.ndarray, shift_px: int = 2) -> np.ndarray:
    """Shift R and B channels by a few pixels — cheap-lens look."""
    H, W = img.shape[:2]
    out = img.copy()
    # Shift R right
    out[:, shift_px:, 0] = img[:, :-shift_px or W, 0]
    # Shift B left
    out[:, :-shift_px or W, 2] = img[:, shift_px:, 2]
    return out


def random_indian_sky_augment(
    img: np.ndarray,
    p_haze: float = 0.4,
    p_dust: float = 0.2,
    p_rain: float = 0.1,
    p_motion: float = 0.2,
    p_chroma: float = 0.15,
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """One-stop augmentation pass with India-tuned probabilities."""
    rng = rng or random
    if rng.random() < p_haze:
        img = add_haze(img, density=rng.uniform(0.1, 0.5))
    if rng.random() < p_dust:
        img = add_dust(img, intensity=rng.uniform(0.05, 0.3))
    if rng.random() < p_rain:
        img = add_rain(
            img,
            density=rng.uniform(0.2, 0.6),
            length_px=rng.randint(10, 30),
            angle_deg=rng.uniform(-30, -5),
        )
    if rng.random() < p_motion:
        img = add_motion_blur(img, kernel_size=rng.choice([5, 7, 9]), angle_deg=rng.uniform(-45, 45))
    if rng.random() < p_chroma:
        img = add_chromatic_aberration(img, shift_px=rng.randint(1, 3))
    return img
