"""
Core star detection.

Pipeline:
    1. Load image (PIL) -> grayscale uint8 ndarray.
    2. Reject "no-sky" frames early using global statistics (handles thick
       clouds, full moon glare, daylight). Returns sky_state for the caller.
    3. Estimate background with a large median filter, subtract it.
       This handles the gradient typical of twilight (bright horizon, dark
       zenith) and uneven cloud illumination.
    4. Find local maxima with scipy.ndimage.maximum_filter.
    5. Sweep an adaptive intensity threshold (same idea as RMS
       extractStarsAuto) so cloudy / twilight frames don't return zero just
       because the contrast is low.
    6. Reject hot pixels and elongated artifacts using region size and
       eccentricity computed from image moments (no Gaussian fit needed).

Dependencies: numpy, scipy.ndimage, Pillow. No OpenCV. No matplotlib.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple, Union
import io
import os

import numpy as np
from scipy import ndimage

from .calibration import Calibration

# Pillow is only needed when the caller passes a path or bytes. If they pass
# an ndarray directly, we never touch it - keeps the import optional in
# headless / minimal environments.
try:
    from PIL import Image as _PILImage
    _HAS_PIL = True
except ImportError:  # pragma: no cover
    _HAS_PIL = False


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

class SkyState(str, Enum):
    """Coarse description of what the image looks like."""
    CLEAR = "clear"            # plenty of stars, normal night sky
    TWILIGHT = "twilight"      # bright background gradient, fewer stars
    CLOUDY = "cloudy"          # low contrast, partial sky
    OVERCAST = "overcast"      # essentially no stars detectable
    SATURATED = "saturated"    # daylight / full moon / lights - too bright
    UNDEREXPOSED = "underexposed"  # black frame, lens cap, etc.


@dataclass
class Star:
    """A single detected star.

    Note: this can be a single point source OR a single peak inside a long
    star trail (e.g. from a 60s exposure on a fixed mount). The library
    counts each trail as one star regardless of its length.
    """
    x: float                # subpixel column
    y: float                # subpixel row
    intensity: float        # peak intensity above local background
    fwhm: float             # rough full-width-half-max of the central PSF


@dataclass
class StarResult:
    """Full result of detect_stars()."""
    count: int
    stars: List[Star] = field(default_factory=list)
    sky_state: SkyState = SkyState.CLEAR
    threshold_used: float = 0.0      # final intensity threshold that was used
    background_median: float = 0.0   # global background level after subtraction
    background_std: float = 0.0      # noise estimate
    image_shape: Tuple[int, int] = (0, 0)
    n_strobe_trails_removed: int = 0  # plane/satellite strobes filtered out
    calibration_applied: bool = False


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

ImageLike = Union[str, bytes, "os.PathLike", np.ndarray]


def _load_grayscale(image: ImageLike) -> np.ndarray:
    """Return uint8 2D array regardless of input form."""
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3:
            # RGB(A) -> luminance. Rec. 601 weights, fine for star detection.
            r = arr[..., 0].astype(np.float32)
            g = arr[..., 1].astype(np.float32)
            b = arr[..., 2].astype(np.float32)
            arr = (0.299 * r + 0.587 * g + 0.114 * b)
        if arr.dtype != np.uint8:
            # Scale anything else (uint16, float) into 8-bit space.
            arr = arr.astype(np.float32)
            mx = float(arr.max()) if arr.size else 1.0
            if mx > 255.0:
                arr = arr * (255.0 / mx)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    if not _HAS_PIL:
        raise RuntimeError(
            "Pillow is required to load images from a path or bytes. "
            "Install with: pip install Pillow"
        )

    if isinstance(image, (bytes, bytearray)):
        img = _PILImage.open(io.BytesIO(image))
    else:
        img = _PILImage.open(image)

    # 'L' = 8-bit grayscale. Pillow handles JPG, PNG, BMP, TIFF, WebP, etc.
    img = img.convert("L")
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Sky-state classification (cheap global checks)
# ---------------------------------------------------------------------------

def _classify_sky(img: np.ndarray) -> Tuple[SkyState, float, float]:
    """Look at global stats and decide if star detection is even worth running.

    Returns (state, median, std). std is computed via MAD for robustness.

    Stars are sparse, so we cannot use MAD alone to decide "no stars" - on a
    clean dark sky most pixels sit at the background level and MAD is tiny
    even though stars are clearly present. We pair MAD with a high-percentile
    measurement to detect actual peaks above background.
    """
    median = float(np.median(img))
    # Median absolute deviation -> robust std estimate. ~1.4826 * MAD = sigma.
    mad = float(np.median(np.abs(img.astype(np.int16) - median)))
    std = 1.4826 * mad

    # Peak excess above background. Even a handful of stars in an otherwise
    # dark frame will push img.max() well above the median; a uniform
    # overcast frame won't. Using max not percentile because stars are
    # sparse - a 99% percentile of a star field is still mostly background.
    peak_val = float(img.max())
    bright_excess = peak_val - median

    # Daylight / full moon / streetlight glare: image is just very bright.
    if median > 180:
        return SkyState.SATURATED, median, std

    # Lens cap, very black frame: no signal at all anywhere.
    if median < 2 and peak_val < 5:
        return SkyState.UNDEREXPOSED, median, std

    # Overcast: no bright peaks at all (no stars cutting through).
    # Use bright_excess instead of std so we don't get fooled by sparse stars
    # on a smooth background.
    if bright_excess < 15:
        return SkyState.OVERCAST, median, std

    # Twilight: still bright sky background.
    if median > 60:
        return SkyState.TWILIGHT, median, std

    # Partly cloudy: moderate background.
    if median > 25:
        return SkyState.CLOUDY, median, std

    return SkyState.CLEAR, median, std


# ---------------------------------------------------------------------------
# Background subtraction
# ---------------------------------------------------------------------------

def _subtract_background(img: np.ndarray, scale: int) -> np.ndarray:
    """Subtract a smooth background to flatten gradients (twilight, glow, partial clouds).

    A median filter at `scale` size is too slow on a Pi for large images, so
    we approximate it by downsampling, applying a smaller median, then
    upsampling. This is the classic "sky-flat" trick from astrometry.
    """
    h, w = img.shape
    # Downsample factor sized so the smoothing kernel is ~scale pixels in
    # the original image. Bigger images -> bigger downsample.
    step = max(1, scale // 8)
    small = img[::step, ::step]
    # Median filter on the small image. Kernel ~8 px in small space.
    small_bg = ndimage.median_filter(small, size=8, mode="reflect")
    # Upsample (nearest is cheapest and good enough since the background is
    # by definition low-frequency).
    bg = np.kron(small_bg, np.ones((step, step), dtype=small_bg.dtype))[:h, :w]

    # Subtract, clamp at 0.
    out = img.astype(np.int16) - bg.astype(np.int16)
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


# ---------------------------------------------------------------------------
# Hot-pixel / elongation rejection
#
# Local-maximum detection produces single-pixel seeds (one pixel per
# neighborhood). To classify each seed as star vs hot-pixel vs trail we
# inspect a small window around it and measure:
#   - whether it has plausible neighbour brightness (a real star bleeds
#     into adjacent pixels; a hot pixel does not)
#   - eccentricity from second moments (rejects trails)
# This avoids any iterative Gaussian fit while still doing the job.
# ---------------------------------------------------------------------------

def _classify_peaks(
    peak_ys: np.ndarray,
    peak_xs: np.ndarray,
    smoothed: np.ndarray,
    background_floor: float,
    window: int = 3,
    max_axis_ratio: float = 12.0,
    min_neighbour_ratio: float = 0.25,
    min_sigma: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each peak coordinate, return (keep_mask, sub_x, sub_y, fwhm, axis_ratio, angle).

    sub_x/sub_y are subpixel-refined centroids.

    `max_axis_ratio` is intentionally permissive (default 12) so that long-
    exposure star trails (up to ~minute-long sidereal drift on a fixed
    mount) survive the per-peak shape check. Strobe trails from rolling-
    shutter aircraft/satellites are rejected later by a global collinearity
    pass, not here, because each individual strobe DOT looks star-like in
    isolation.
    """
    h, w = smoothed.shape
    n = peak_ys.size
    keep = np.zeros(n, dtype=bool)
    sub_x = peak_xs.astype(np.float64)
    sub_y = peak_ys.astype(np.float64)
    fwhms = np.zeros(n, dtype=np.float64)
    ratios = np.ones(n, dtype=np.float64)
    angles = np.zeros(n, dtype=np.float64)

    if n == 0:
        return keep, sub_x, sub_y, fwhms, ratios, angles

    img_f = smoothed.astype(np.float32)

    # Window must be larger than the typical trail half-length so we capture
    # enough of the trail to measure orientation. We grow it adaptively
    # based on the request: callers passing window=3 keep old behavior;
    # detect_stars passes a larger window when long exposures are expected.
    for i in range(n):
        y, x = int(peak_ys[i]), int(peak_xs[i])
        y0, y1 = max(0, y - window), min(h, y + window + 1)
        x0, x1 = max(0, x - window), min(w, x + window + 1)
        patch = img_f[y0:y1, x0:x1]

        peak_val = patch.max()
        if peak_val <= background_floor:
            continue

        # Hot-pixel test: at least one of the 4-connected neighbours must
        # be reasonably bright relative to the peak. Real stars bleed.
        cy = y - y0
        cx = x - x0
        neigh = []
        if cy > 0:
            neigh.append(patch[cy - 1, cx])
        if cy < patch.shape[0] - 1:
            neigh.append(patch[cy + 1, cx])
        if cx > 0:
            neigh.append(patch[cy, cx - 1])
        if cx < patch.shape[1] - 1:
            neigh.append(patch[cy, cx + 1])
        if not neigh:
            continue
        if max(neigh) / peak_val < min_neighbour_ratio:
            # Looks like a single-pixel hot pixel - drop it.
            continue

        # Background-subtracted patch for moment computation.
        patch_bg = np.maximum(patch - background_floor, 0.0)
        s = patch_bg.sum()
        if s <= 0:
            continue

        ys_p, xs_p = np.mgrid[0:patch.shape[0], 0:patch.shape[1]]
        mx = (patch_bg * xs_p).sum() / s
        my = (patch_bg * ys_p).sum() / s
        dx = xs_p - mx
        dy = ys_p - my
        sxx = (patch_bg * dx * dx).sum() / s
        syy = (patch_bg * dy * dy).sum() / s
        sxy = (patch_bg * dx * dy).sum() / s

        trace = sxx + syy
        det = sxx * syy - sxy * sxy
        disc = max(trace * trace / 4 - det, 0.0)
        sq = disc ** 0.5
        lam_max = trace / 2 + sq
        lam_min = trace / 2 - sq

        if lam_min < 0.05:
            # Truly degenerate - one pixel wide line. Reject; real trailed
            # stars are at least ~1 px wide due to optics + atmosphere.
            continue

        ratio = lam_max / max(lam_min, 1e-6)
        if ratio > max_axis_ratio:
            # Too elongated even for a 60s sidereal trail - discard.
            continue

        # FWHM from average sigma. Use lam_min for the "width" so trailed
        # stars don't get a fake huge FWHM.
        sigma_minor = max(lam_min, 1e-6) ** 0.5
        if sigma_minor < min_sigma:
            # Cross-trail width below the smoothing kernel -> single-pixel
            # hot pixel that picked up width only from the kernel itself.
            continue

        # Orientation of major axis (radians). Used by the strobe filter.
        angle = 0.5 * np.arctan2(2 * sxy, sxx - syy)

        keep[i] = True
        sub_x[i] = x0 + mx
        sub_y[i] = y0 + my
        fwhms[i] = 2.355 * ((lam_max + lam_min) / 2.0) ** 0.5
        ratios[i] = ratio
        angles[i] = float(angle)

    return keep, sub_x, sub_y, fwhms, ratios, angles


# ---------------------------------------------------------------------------
# Strobe-trail (rolling shutter) rejection
#
# Rolling-shutter cameras capture rows top-to-bottom (or bottom-to-top) over
# the exposure window. A blinking light source moving across the sky during
# the exposure - typical for aircraft navigation lights and some satellites -
# leaves a series of bright dots roughly aligned along the object's motion
# direction. Each dot individually looks star-like (it's a brief, point-
# source flash) but the GROUP is collinear and roughly evenly spaced.
#
# Real stars on a fixed mount also share a direction (sidereal drift), but
# they:
#   - leave continuous trails not dots, so each detection is single, not
#     a chain of separate detections
#   - sit at fixed positions in the sky pattern, NOT spaced along a line
#     coming from one source
#
# Detection algorithm (per image):
#   1. For every triple of candidate stars, check if they are collinear
#     within a small distance tolerance.
#   2. Try to extend the line to a 4th, 5th, ... candidate.
#   3. If a chain has >= MIN_DOTS dots AND the spacings are similar, mark
#     all members as a strobe trail.
#   4. Remove flagged candidates.
# 
# The triple loop is O(N^3) in the worst case, but candidates are usually
# < 200 after the per-peak filter, and we exit each triple early if not
# collinear. On a Pi 4 this is sub-100ms even for dense fields.
# ---------------------------------------------------------------------------

_MIN_STROBE_DOTS = 5              # need at least 5 collinear dots to call it
_STROBE_PERP_TOL = 1.2            # perpendicular distance tolerance, pixels
_STROBE_SPACING_CV = 0.20         # coefficient of variation of spacings
_STROBE_MIN_SPACING = 8.0         # minimum mean spacing - rejects clumps


def _find_strobe_trails(
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Identify collinear, evenly-spaced groups of detections.

    Returns a boolean array, True at indices that are part of a strobe trail
    (and should be removed from the star list).

    The function is greedy: it grows lines from each unvisited triple,
    keeps the line if it has >= MIN_STROBE_DOTS members with consistent
    spacing, marks members as visited, moves on.
    """
    n = xs.size
    flagged = np.zeros(n, dtype=bool)
    if n < _MIN_STROBE_DOTS:
        return flagged

    pts = np.stack([xs, ys], axis=1)  # (n, 2)
    # We use a "perpendicular distance to a candidate line" test, then an
    # along-line spacing-uniformity test.

    used = np.zeros(n, dtype=bool)

    # Sort by x then y for a deterministic seed order.
    order = np.lexsort((pts[:, 1], pts[:, 0]))

    for ii in range(len(order)):
        i = order[ii]
        if used[i]:
            continue
        for jj in range(ii + 1, len(order)):
            j = order[jj]
            if used[j]:
                continue

            # Direction vector i -> j, normalized.
            dx, dy = pts[j] - pts[i]
            length = (dx * dx + dy * dy) ** 0.5
            if length < 4.0:
                # Too close together to define a reliable direction.
                continue

            ux = dx / length
            uy = dy / length

            # Find all OTHER points lying near the infinite line through i,j.
            rel = pts - pts[i]
            # Perpendicular distance: cross product magnitude.
            perp = np.abs(rel[:, 0] * uy - rel[:, 1] * ux)
            # Along-line projection.
            along = rel[:, 0] * ux + rel[:, 1] * uy

            on_line = (perp <= _STROBE_PERP_TOL) & (~used)
            if on_line.sum() < _MIN_STROBE_DOTS:
                continue

            # Restrict to the segment between min and max along-projection.
            line_idx = np.nonzero(on_line)[0]
            sorted_along = np.sort(along[line_idx])
            spacings = np.diff(sorted_along)
            if spacings.size < _MIN_STROBE_DOTS - 1:
                continue

            # Reject if the points just happen to fall on the line at
            # arbitrary positions (real-star false positive). Strobe dots
            # have characteristically uniform spacing.
            mean_sp = spacings.mean()
            if mean_sp < _STROBE_MIN_SPACING:
                continue
            cv = spacings.std() / mean_sp
            if cv > _STROBE_SPACING_CV:
                continue

            # Looks like a strobe trail.
            flagged[line_idx] = True
            used[line_idx] = True
            break  # move to next seed i

    return flagged


# ---------------------------------------------------------------------------
# Main detection
# ---------------------------------------------------------------------------

# RMS uses [70, 50, 40, 30, 20, 10, 5]. We extend slightly downward for very
# thin clouds / strong twilight where peaks are barely above noise.
_THRESHOLD_LADDER = (40.0, 25.0, 15.0, 10.0, 6.0, 4.0)


def detect_stars(
    image: ImageLike,
    *,
    calibration: Optional[Calibration] = None,
    min_stars: int = 20,
    max_stars: int = 1000,
    border: int = 8,
    neighborhood: int = 10,
    max_candidates: int = 5000,
    max_trail_length: int = 20,
    reject_strobe_trails: bool = True,
) -> StarResult:
    """Detect stars in an image.

    Args:
        image: file path, raw bytes (jpg/png/...), or numpy array.
        calibration: optional Calibration with a master dark and/or hot-
            pixel mask. The dark is subtracted before processing; hot
            pixels are zeroed so they cannot be detected. Use
            build_calibration() to construct one from a stack of lens-cap
            exposures.
        min_stars: stop lowering the threshold once we have at least this many.
        max_stars: hard cap to avoid pathological frames.
        border: ignore detections within this many pixels of the edge.
        neighborhood: local-maximum search radius. Larger = fewer, brighter
            stars only. ~10 works for typical wide-field cameras; reduce for
            very long focal lengths.
        max_candidates: skip a threshold level if it produces more candidate
            blobs than this (cloudy noise can explode the count).
        max_trail_length: longest expected star trail in pixels at full
            resolution. Currently used only for documentation and possible
            future tuning - the detector copes with up to ~minute-long
            trails on a fixed mount automatically because each continuous
            trail produces exactly one local-maximum peak. Long-trail
            handling does NOT require enlarging the local-maximum search,
            because that would merge adjacent rolling-shutter strobe dots
            into single detections and defeat the strobe filter.
        reject_strobe_trails: if True, run the global collinearity filter
            that removes dotted strobe trails from rolling-shutter
            captures of aircraft and satellites.

    Returns:
        StarResult with count, list of stars, sky state, and diagnostics.
    """
    img = _load_grayscale(image)
    h, w = img.shape

    # Apply calibration on the raw image BEFORE downsampling, so the
    # dark frame and hot-pixel mask align pixel-perfectly with the input.
    cal_applied = False
    if calibration is not None:
        calibration.validate_shape(img.shape)
        img_f = img.astype(np.float32)
        if calibration.master_dark is not None:
            img_f = img_f - calibration.master_dark
            np.clip(img_f, 0, 255, out=img_f)
        if calibration.hot_pixel_mask is not None:
            # Replace each hot pixel with the median of its 8 neighbours.
            # Setting to 0 would create a dark hole; the median fill keeps
            # the local-max test from latching onto adjacent noise.
            mask = calibration.hot_pixel_mask
            if mask.any():
                # Median filter is expensive at full resolution; only apply
                # at the masked positions.
                med = ndimage.median_filter(img_f, size=3, mode="reflect")
                img_f = np.where(mask, med, img_f)
        img = img_f.astype(np.uint8)
        cal_applied = True

    # Down-scale very large images. Phone photos can be 4000x3000+ - we
    # don't need full resolution for *counting* and the Pi 4 will thank us.
    scale_factor = 1
    if max(h, w) > 2000:
        scale_factor = max(h, w) // 1500
        img_proc = img[::scale_factor, ::scale_factor]
    else:
        img_proc = img

    sky_state, median, std = _classify_sky(img_proc)

    result = StarResult(
        count=0,
        sky_state=sky_state,
        background_median=median,
        background_std=std,
        image_shape=(h, w),
        calibration_applied=cal_applied,
    )

    # Fast exits: no point running detection on a clearly useless frame.
    if sky_state in (SkyState.SATURATED, SkyState.UNDEREXPOSED, SkyState.OVERCAST):
        return result

    # Background flattening - critical for twilight + clouds, harmless for
    # clear sky. Scale based on image size so kernel covers ~5% of width.
    bg_scale = max(32, min(h, w) // 20)
    flat = _subtract_background(img_proc, bg_scale)

    # Pre-smooth lightly to suppress single-pixel noise. We use a small
    # Gaussian (sigma ~0.7) instead of a 2x2 box: the box smearing creates
    # 4 tied "peaks" in 2x2 neighbourhoods of a hot pixel, defeating the
    # neighbour-ratio rejection. Gaussian preserves a single peak.
    smoothed = ndimage.gaussian_filter(flat.astype(np.float32), sigma=0.7)

    # Local-maximum mask, computed once. The neighborhood here governs how
    # close two distinct point sources can be and still each get detected.
    # We deliberately do NOT enlarge this for long-exposure star trails:
    # a single continuous trail produces one local-max peak (its brightest
    # pixel) regardless of its length, but enlarging the neighborhood here
    # would merge adjacent strobe dots from rolling-shutter aircraft into
    # a single detection - defeating the strobe filter that runs later.
    local_max = ndimage.maximum_filter(smoothed, size=neighborhood)
    local_min = ndimage.minimum_filter(smoothed, size=neighborhood)
    is_max = (smoothed == local_max)

    # Border mask.
    bmask = np.zeros_like(is_max, dtype=bool)
    bmask[border:-border, border:-border] = True
    is_max &= bmask

    # Sweep thresholds. RMS-style: try strict first, relax until enough stars.
    # We run the strobe-trail filter INSIDE the loop because bright strobe
    # dots can otherwise satisfy `min_stars` at the highest threshold,
    # stopping the ladder before fainter real stars are reached.
    best: Optional[Tuple[List, float, int]] = None
    contrast = local_max - local_min  # constant across thresholds

    # Background floor for shape analysis (use the smoothed median).
    bg_floor = float(np.median(smoothed))

    # Window for per-peak shape analysis. We deliberately keep this SMALL
    # (~3 pixels) regardless of expected trail length, for two reasons:
    #   1. A long continuous star trail still produces only ONE local-
    #      maximum peak (its brightest pixel), so we don't need to measure
    #      its full length here - the central PSF cross-section is enough
    #      to distinguish a real point source from a single-pixel hot
    #      pixel.
    #   2. Strobe dots from rolling-shutter aircraft strobes are spaced
    #      ~10-50 px apart. A larger analysis window would pull adjacent
    #      dots into each detection's moment computation, making a chain
    #      of dots look like one elongated blob and breaking the
    #      collinearity detection that runs later.
    classify_window = 3

    for thresh in _THRESHOLD_LADDER:
        candidates = is_max & (contrast > thresh)
        peak_ys, peak_xs = np.nonzero(candidates)
        num = peak_ys.size

        if num == 0:
            continue
        if num > max_candidates:
            # Threshold too low - too much noise. Skip and keep best so far.
            continue

        keep_mask, sub_x, sub_y, fwhms, ratios, angles = _classify_peaks(
            peak_ys, peak_xs, smoothed,
            background_floor=bg_floor,
            window=classify_window,
            max_axis_ratio=12.0,
            min_neighbour_ratio=0.25,
        )

        if not keep_mask.any():
            continue

        kept_idx = np.nonzero(keep_mask)[0]
        peaks_intensity = contrast[peak_ys[kept_idx], peak_xs[kept_idx]]

        # Build per-detection arrays in full-image coordinates.
        det_x = sub_x[kept_idx] * scale_factor
        det_y = sub_y[kept_idx] * scale_factor
        det_fwhm = fwhms[kept_idx] * scale_factor

        # Strobe-trail rejection happens HERE, per-threshold, so strobe
        # dots don't artificially satisfy min_stars at the bright end.
        n_removed = 0
        if reject_strobe_trails and len(kept_idx) >= _MIN_STROBE_DOTS:
            xs_arr = np.asarray(det_x, dtype=np.float64)
            ys_arr = np.asarray(det_y, dtype=np.float64)
            flagged = _find_strobe_trails(xs_arr, ys_arr)
            n_removed = int(flagged.sum())
            if n_removed > 0:
                keep = ~flagged
                det_x = det_x[keep]
                det_y = det_y[keep]
                det_fwhm = det_fwhm[keep]
                peaks_intensity = peaks_intensity[keep]

        n_stars = len(det_x)
        if n_stars > max_stars:
            continue

        detections = list(zip(det_x, det_y, peaks_intensity, det_fwhm))
        best = (detections, thresh, n_removed)

        if n_stars >= min_stars:
            break

    if best is None:
        # Nothing survived any threshold.
        return result

    detections, thresh_used, n_removed = best

    stars = [
        Star(x=float(x), y=float(y), intensity=float(intens), fwhm=float(fw))
        for x, y, intens, fw in detections
    ]

    result.count = len(stars)
    result.stars = stars
    result.threshold_used = thresh_used
    result.n_strobe_trails_removed = n_removed
    return result


def count_stars(image: ImageLike, **kwargs) -> int:
    """Convenience wrapper - returns just the count."""
    return detect_stars(image, **kwargs).count
