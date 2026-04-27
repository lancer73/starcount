"""
Calibration helpers: master dark frame and hot-pixel mask.

Both are built from a stack of "lens cap on" exposures taken at the SAME
exposure time and temperature as the science frames. With the lens cap on
the camera sees no light, so anything bright is sensor noise, dark current,
or a permanently-on hot pixel.

Master dark frame (`build_master_dark`):
    Per-pixel median of the stack. Subtracted from science frames to remove
    fixed-pattern thermal noise. This is what reduces sensor-induced false
    detections.

Hot-pixel mask (`build_hot_pixel_mask`):
    Boolean array, True = bad pixel. A pixel is flagged as hot if its mean
    across the dark stack is far above the global background. These pixels
    are then forced to zero in detection so they never produce candidates.

Note on terminology:
    A real *flat field* requires a UNIFORMLY ILLUMINATED scene (twilight
    sky, electroluminescent panel, evenly-lit white wall) - it captures
    pixel-to-pixel sensitivity variations and vignetting. With the lens
    cap on you cannot make a flat; you can only make a dark. Don't be
    misled by other people calling it a "dark flat" - that's a different
    thing again (a flat-field exposure with the same exposure time as the
    flat, used to dark-subtract the flat itself).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Union
import io
import os

import numpy as np

try:
    from PIL import Image as _PILImage
    _HAS_PIL = True
except ImportError:  # pragma: no cover
    _HAS_PIL = False


ImageLike = Union[str, bytes, "os.PathLike", np.ndarray]


# ---------------------------------------------------------------------------
# Calibration data container
# ---------------------------------------------------------------------------

@dataclass
class Calibration:
    """Bundle of calibration data passed to detect_stars().

    Attributes:
        master_dark: 2D float32 array, shape matching science frames.
            Per-pixel dark level; subtracted from each frame before
            detection. None to skip dark subtraction.
        hot_pixel_mask: 2D bool array, True at known-bad pixel positions.
            These pixels are zeroed out before peak finding so they cannot
            produce false detections. None to skip masking.
        n_dark_frames: how many frames were stacked to build this. Useful
            for diagnostics; the more frames the cleaner the master dark.
    """
    master_dark: Optional[np.ndarray] = None
    hot_pixel_mask: Optional[np.ndarray] = None
    n_dark_frames: int = 0

    def validate_shape(self, shape: tuple) -> None:
        """Raise ValueError if calibration shapes don't match a science frame."""
        if self.master_dark is not None and self.master_dark.shape != shape:
            raise ValueError(
                f"master_dark shape {self.master_dark.shape} does not match "
                f"image shape {shape}"
            )
        if self.hot_pixel_mask is not None and self.hot_pixel_mask.shape != shape:
            raise ValueError(
                f"hot_pixel_mask shape {self.hot_pixel_mask.shape} does not "
                f"match image shape {shape}"
            )

    def save(self, path: str) -> None:
        """Save calibration to a single .npz file."""
        np.savez_compressed(
            path,
            master_dark=self.master_dark
                if self.master_dark is not None else np.zeros(0),
            hot_pixel_mask=self.hot_pixel_mask
                if self.hot_pixel_mask is not None else np.zeros(0, dtype=bool),
            has_dark=self.master_dark is not None,
            has_mask=self.hot_pixel_mask is not None,
            n_dark_frames=self.n_dark_frames,
        )

    @classmethod
    def load(cls, path: str) -> "Calibration":
        d = np.load(path, allow_pickle=False)
        return cls(
            master_dark=d["master_dark"] if bool(d["has_dark"]) else None,
            hot_pixel_mask=d["hot_pixel_mask"] if bool(d["has_mask"]) else None,
            n_dark_frames=int(d["n_dark_frames"]),
        )


# ---------------------------------------------------------------------------
# Image loading (mirrors core._load_grayscale but kept local to avoid cycle)
# ---------------------------------------------------------------------------

def _load_grayscale_float(image: ImageLike) -> np.ndarray:
    """Load as float32 (so a stack mean/median is exact)."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3:
            r = arr[..., 0].astype(np.float32)
            g = arr[..., 1].astype(np.float32)
            b = arr[..., 2].astype(np.float32)
            arr = 0.299 * r + 0.587 * g + 0.114 * b
        return arr.astype(np.float32, copy=False)

    if not _HAS_PIL:
        raise RuntimeError("Pillow is required to load images from path/bytes")

    if isinstance(image, (bytes, bytearray)):
        img = _PILImage.open(io.BytesIO(image))
    else:
        img = _PILImage.open(image)

    img = img.convert("L")
    return np.asarray(img, dtype=np.float32)


# ---------------------------------------------------------------------------
# Master dark frame
# ---------------------------------------------------------------------------

def build_master_dark(
    images: Iterable[ImageLike],
    *,
    method: str = "median",
) -> np.ndarray:
    """Build a master dark frame from a stack of lens-cap-on exposures.

    Args:
        images: iterable of image paths, bytes, or numpy arrays. They MUST
            all have the same shape and ideally be taken back-to-back at
            the same exposure time and temperature as the science frames.
            More frames = cleaner master dark; 10-30 is a good range.
        method: "median" (robust against cosmic ray hits) or "mean"
            (slightly lower noise but more sensitive to outliers).

    Returns:
        2D float32 array - the per-pixel dark level to subtract.

    Raises:
        ValueError if no images are given or shapes mismatch.
    """
    if method not in ("median", "mean"):
        raise ValueError(f"method must be 'median' or 'mean', got {method!r}")

    stack: List[np.ndarray] = []
    expected_shape: Optional[tuple] = None
    for img in images:
        arr = _load_grayscale_float(img)
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            raise ValueError(
                f"dark frames have inconsistent shapes: "
                f"{expected_shape} vs {arr.shape}"
            )
        stack.append(arr)

    if not stack:
        raise ValueError("at least one dark frame is required")

    arr_stack = np.stack(stack, axis=0)
    if method == "median":
        master = np.median(arr_stack, axis=0).astype(np.float32)
    else:
        master = arr_stack.mean(axis=0).astype(np.float32)

    return master


# ---------------------------------------------------------------------------
# Hot pixel mask
# ---------------------------------------------------------------------------

def build_hot_pixel_mask(
    images: Iterable[ImageLike],
    *,
    sigma: float = 6.0,
    absolute_threshold: Optional[float] = None,
    require_persistent: bool = True,
    persistence_fraction: float = 0.5,
) -> np.ndarray:
    """Build a boolean hot-pixel mask from a stack of lens-cap-on exposures.

    A pixel is flagged as hot if it sits well above the dark-frame
    background. With the lens cap on, the only sources of pixel signal are
    dark current, read noise, and stuck-on hot pixels. Real hot pixels
    show up consistently across frames; cosmic ray hits do not.

    Args:
        images: iterable of lens-cap-on exposures (same exposure time as
            science frames). At least 5 frames recommended. More is better.
        sigma: a pixel is hot if its mean value exceeds
            (global_median + sigma * robust_std). Lower = more aggressive
            masking. 6.0 catches obvious stuck pixels without trimming
            normal noise.
        absolute_threshold: alternative absolute cutoff (raw pixel value).
            If given, OR-combined with the sigma rule. Useful when you
            know your sensor's bias level and want any pixel above e.g.
            value 50 flagged regardless of stack statistics.
        require_persistent: if True, additionally require the pixel to be
            bright in at least `persistence_fraction` of the frames. This
            rejects cosmic ray hits which appear in only one frame.
        persistence_fraction: fraction of frames in which the pixel must
            be bright (only used if require_persistent=True).

    Returns:
        2D bool array, True = hot pixel.
    """
    stack: List[np.ndarray] = []
    expected_shape: Optional[tuple] = None
    for img in images:
        arr = _load_grayscale_float(img)
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            raise ValueError(
                f"frames have inconsistent shapes: "
                f"{expected_shape} vs {arr.shape}"
            )
        stack.append(arr)

    if not stack:
        raise ValueError("at least one frame is required")

    arr_stack = np.stack(stack, axis=0)

    # Per-pixel mean across the stack. Real hot pixels have high mean;
    # cosmic rays get diluted.
    pixel_mean = arr_stack.mean(axis=0)

    # Robust global background level.
    global_median = float(np.median(pixel_mean))
    mad = float(np.median(np.abs(pixel_mean - global_median)))
    robust_std = max(1.4826 * mad, 0.5)  # floor avoids zero-std on flat data

    sigma_threshold = global_median + sigma * robust_std
    mask = pixel_mean > sigma_threshold

    if absolute_threshold is not None:
        mask |= pixel_mean > absolute_threshold

    if require_persistent and len(stack) >= 3:
        # A pixel must be bright in at least persistence_fraction of frames.
        # "Bright" = above the same sigma threshold in that individual frame.
        bright_per_frame = arr_stack > sigma_threshold
        persistence = bright_per_frame.mean(axis=0)
        mask &= persistence >= persistence_fraction

    return mask


# ---------------------------------------------------------------------------
# Convenience: build both at once
# ---------------------------------------------------------------------------

def build_calibration(
    images: Iterable[ImageLike],
    *,
    dark_method: str = "median",
    hot_pixel_sigma: float = 6.0,
    require_persistent: bool = True,
) -> Calibration:
    """Build both master dark and hot-pixel mask from one stack of frames.

    This is the typical workflow: take 10-30 lens-cap-on exposures at the
    same settings as your science frames, then call this once.

    Returns a Calibration object that can be passed directly to
    detect_stars(calibration=...).
    """
    # Materialize once so we don't re-read files twice.
    materialized = [_load_grayscale_float(img) for img in images]
    if not materialized:
        raise ValueError("at least one frame is required")

    master_dark = build_master_dark(materialized, method=dark_method)
    hot_mask = build_hot_pixel_mask(
        materialized,
        sigma=hot_pixel_sigma,
        require_persistent=require_persistent,
    )

    return Calibration(
        master_dark=master_dark,
        hot_pixel_mask=hot_mask,
        n_dark_frames=len(materialized),
    )
