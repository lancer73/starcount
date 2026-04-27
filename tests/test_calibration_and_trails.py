"""
Tests for calibration (master dark, hot-pixel mask) and long-exposure /
rolling-shutter handling.
"""
import os
import tempfile

import numpy as np
import pytest

from starcount import (
    detect_stars,
    count_stars,
    build_master_dark,
    build_hot_pixel_mask,
    build_calibration,
    Calibration,
    SkyState,
)
from tests.test_starcount import make_star_field


# ---------------------------------------------------------------------------
# Synthetic helpers for the new scenarios
# ---------------------------------------------------------------------------

def make_dark_frame(h=480, w=640, base=8, read_noise=2, hot_pixels=None, seed=0):
    """Lens-cap-on frame: just dark current + read noise + hot pixels."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), base, dtype=np.float32)
    img += rng.normal(0, read_noise, size=(h, w))
    if hot_pixels:
        for (y, x, val) in hot_pixels:
            img[y, x] = val
    return np.clip(img, 0, 255).astype(np.uint8)


def make_dark_stack(n=15, hot_pixels=None, **kwargs):
    """Build a stack of dark frames with the same hot pixels in each."""
    return [
        make_dark_frame(hot_pixels=hot_pixels, seed=i, **kwargs)
        for i in range(n)
    ]


def make_trailed_star_field(
    h=480, w=640, n_stars=40, background=10, noise=2,
    trail_length=12, trail_angle_rad=0.3, seed=0,
):
    """Star field where each star is a short streak in the same direction.

    Simulates a 60s exposure on a fixed mount: all stars share Earth's
    rotation direction so all trails are parallel and same length.
    """
    rng = np.random.default_rng(seed)
    img = np.full((h, w), background, dtype=np.float32)
    img += rng.normal(0, noise, size=(h, w)).astype(np.float32)

    dx = trail_length * np.cos(trail_angle_rad)
    dy = trail_length * np.sin(trail_angle_rad)

    for _ in range(n_stars):
        x_start = rng.uniform(20, w - 20 - abs(dx))
        y_start = rng.uniform(20, h - 20 - abs(dy))
        amplitude = rng.uniform(50, 200)
        sigma = rng.uniform(0.9, 1.4)

        # Render trail by stepping along the direction at sub-pixel intervals.
        steps = max(int(trail_length * 3), 6)
        for s in np.linspace(0, 1, steps):
            x = x_start + dx * s
            y = y_start + dy * s
            x0, y0 = int(round(x)), int(round(y))
            size = 5
            ys_p, xs_p = np.mgrid[
                max(0, y0 - size):min(h, y0 + size + 1),
                max(0, x0 - size):min(w, x0 + size + 1),
            ]
            patch = (amplitude / steps) * np.exp(
                -(((xs_p - x) ** 2 + (ys_p - y) ** 2) / (2 * sigma * sigma))
            )
            img[ys_p[:, 0].min():ys_p[:, 0].max() + 1,
                xs_p[0, :].min():xs_p[0, :].max() + 1] += patch

    return np.clip(img, 0, 255).astype(np.uint8)


def add_strobe_trail(
    img, x0, y0, dx_per_dot, dy_per_dot, n_dots=8,
    amplitude=180, sigma=1.2,
):
    """Draw `n_dots` evenly-spaced star-like dots along a line.

    Simulates a rolling-shutter capture of a navigation-light strobe on
    an aircraft or satellite passing through the field.
    """
    h, w = img.shape
    out = img.astype(np.float32).copy()
    for k in range(n_dots):
        x = x0 + k * dx_per_dot
        y = y0 + k * dy_per_dot
        if not (5 <= x < w - 5 and 5 <= y < h - 5):
            continue
        x_i, y_i = int(round(x)), int(round(y))
        size = 5
        ys_p, xs_p = np.mgrid[y_i - size:y_i + size + 1,
                               x_i - size:x_i + size + 1]
        patch = amplitude * np.exp(
            -(((xs_p - x) ** 2 + (ys_p - y) ** 2) / (2 * sigma * sigma))
        )
        out[y_i - size:y_i + size + 1, x_i - size:x_i + size + 1] += patch
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# build_master_dark
# ---------------------------------------------------------------------------

def test_master_dark_shape_and_dtype():
    stack = make_dark_stack(n=10, h=200, w=300)
    dark = build_master_dark(stack)
    assert dark.shape == (200, 300)
    assert dark.dtype == np.float32


def test_master_dark_averages_noise():
    stack = make_dark_stack(n=20, base=10, read_noise=3)
    dark = build_master_dark(stack)
    # Median of 20 frames with mean=10 should be very close to 10.
    assert 9.0 <= dark.mean() <= 11.0
    # And stack std should be much lower than per-frame std.
    assert dark.std() < 1.5


def test_master_dark_preserves_hot_pixel_signal():
    """A persistent hot pixel must show up in the master dark."""
    hp = [(100, 200, 220)]
    stack = make_dark_stack(n=15, hot_pixels=hp)
    dark = build_master_dark(stack)
    # The hot pixel position should be much brighter than average.
    assert dark[100, 200] > 200
    # Other positions should be near the dark base level.
    assert dark[50, 50] < 20


def test_master_dark_rejects_inconsistent_shapes():
    a = make_dark_frame(h=100, w=100)
    b = make_dark_frame(h=100, w=200)
    with pytest.raises(ValueError):
        build_master_dark([a, b])


def test_master_dark_rejects_empty():
    with pytest.raises(ValueError):
        build_master_dark([])


def test_master_dark_method_mean_vs_median():
    # With one outlier frame (cosmic ray hit) the mean and median should
    # differ - median should be more robust.
    stack = make_dark_stack(n=10, base=10, read_noise=1)
    # Inject a bright outlier in just one frame.
    stack[5][50, 50] = 250
    median_dark = build_master_dark(stack, method="median")
    mean_dark = build_master_dark(stack, method="mean")
    assert median_dark[50, 50] < 30, median_dark[50, 50]
    assert mean_dark[50, 50] > 30, mean_dark[50, 50]


# ---------------------------------------------------------------------------
# build_hot_pixel_mask
# ---------------------------------------------------------------------------

def test_hot_pixel_mask_finds_persistent_hot_pixels():
    hp = [(100, 200, 220), (300, 400, 180), (50, 50, 200)]
    stack = make_dark_stack(n=15, h=480, w=640, hot_pixels=hp)
    mask = build_hot_pixel_mask(stack)
    assert mask.dtype == bool
    for (y, x, _) in hp:
        assert mask[y, x], f"missed hot pixel at ({y},{x})"
    # Should not flag normal pixels.
    assert not mask[10, 10]
    assert not mask[470, 630]
    # Total number of flagged pixels should be small.
    assert mask.sum() < 20, f"too many false positives: {mask.sum()}"


def test_hot_pixel_mask_rejects_one_frame_glitches():
    """A bright pixel appearing in only ONE frame (cosmic ray) must NOT be
    flagged as a permanent hot pixel."""
    stack = make_dark_stack(n=15, h=200, w=200)
    # Inject a glitch in just one frame.
    stack[7][80, 90] = 250
    mask = build_hot_pixel_mask(stack)
    assert not mask[80, 90]


def test_hot_pixel_mask_absolute_threshold():
    stack = make_dark_stack(n=10, base=10, hot_pixels=[(50, 50, 100)])
    # Sigma threshold alone might miss a pixel at value 100 if it's not
    # extreme enough. Adding an absolute threshold catches it.
    mask = build_hot_pixel_mask(stack, sigma=20.0, absolute_threshold=80)
    assert mask[50, 50]


# ---------------------------------------------------------------------------
# Calibration container
# ---------------------------------------------------------------------------

def test_build_calibration_returns_both():
    hp = [(20, 30, 200), (100, 150, 220)]
    stack = make_dark_stack(n=10, hot_pixels=hp)
    cal = build_calibration(stack)
    assert cal.master_dark is not None
    assert cal.hot_pixel_mask is not None
    assert cal.n_dark_frames == 10
    assert cal.master_dark.shape == cal.hot_pixel_mask.shape


def test_calibration_save_and_load():
    stack = make_dark_stack(n=8, hot_pixels=[(40, 50, 200)])
    cal = build_calibration(stack)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cal.npz")
        cal.save(path)
        loaded = Calibration.load(path)
        assert np.allclose(loaded.master_dark, cal.master_dark)
        assert np.array_equal(loaded.hot_pixel_mask, cal.hot_pixel_mask)
        assert loaded.n_dark_frames == cal.n_dark_frames


def test_calibration_validates_shape():
    cal = Calibration(
        master_dark=np.zeros((100, 100), dtype=np.float32),
        hot_pixel_mask=np.zeros((100, 100), dtype=bool),
    )
    with pytest.raises(ValueError):
        cal.validate_shape((200, 200))


# ---------------------------------------------------------------------------
# Calibration applied during detection
# ---------------------------------------------------------------------------

def test_hot_pixels_not_detected_when_mask_applied():
    """Without calibration, hot pixels could leak through. With the mask,
    they should never appear in the detection output."""
    h, w = 480, 640
    hp_positions = [(100, 200, 250), (250, 400, 230), (400, 100, 240)]

    # Build calibration from a dark stack containing those hot pixels.
    dark_stack = make_dark_stack(n=12, h=h, w=w, hot_pixels=hp_positions)
    cal = build_calibration(dark_stack)

    # Make a science frame with stars AND the same hot pixels.
    sci, _ = make_star_field(h=h, w=w, n_stars=30, background=10, seed=1)
    for (y, x, val) in hp_positions:
        sci[y, x] = val

    # With calibration: detected stars should not include the hot-pixel sites.
    result = detect_stars(sci, calibration=cal)
    assert result.calibration_applied
    for s in result.stars:
        for (y, x, _) in hp_positions:
            distance = ((s.x - x) ** 2 + (s.y - y) ** 2) ** 0.5
            assert distance > 5, (
                f"detection at ({s.x:.1f},{s.y:.1f}) coincides with hot pixel"
            )


def test_dark_subtraction_removes_dark_current_pattern():
    """A frame where one whole region has elevated dark current should not
    over-detect there once the dark frame is subtracted."""
    h, w = 200, 300
    # Pattern: right half has +30 dark current.
    pattern = np.zeros((h, w), dtype=np.float32)
    pattern[:, 150:] = 30

    # Dark stack reflects this pattern.
    rng = np.random.default_rng(0)
    dark_stack = []
    for _ in range(10):
        d = (10 + pattern + rng.normal(0, 1.5, (h, w))).astype(np.uint8)
        dark_stack.append(d)
    cal = build_calibration(dark_stack)

    # Science frame: 20 stars + same pattern.
    sci_clean, _ = make_star_field(h=h, w=w, n_stars=20, background=10, noise=1.5, seed=2)
    sci = (sci_clean.astype(np.float32) + pattern).astype(np.uint8)

    # Calibration should remove the gradient so star count matches what we
    # get from the pattern-free frame.
    n_with_cal = detect_stars(sci, calibration=cal).count
    n_clean = detect_stars(sci_clean).count
    # Allow a small difference due to threshold ladder discretization.
    assert abs(n_with_cal - n_clean) <= 4, (n_with_cal, n_clean)


def test_calibration_shape_mismatch_raises():
    cal = Calibration(master_dark=np.zeros((100, 100), dtype=np.float32))
    sci, _ = make_star_field(h=200, w=200, seed=0)
    with pytest.raises(ValueError):
        detect_stars(sci, calibration=cal)


# ---------------------------------------------------------------------------
# Long-exposure star trails
# ---------------------------------------------------------------------------

def test_trailed_stars_are_detected():
    """Stars in a 60s exposure form short streaks; they must still be
    counted as stars (one count per trail)."""
    img = make_trailed_star_field(n_stars=40, trail_length=12, seed=1)
    result = detect_stars(img)
    # We won't get all 40 (short trails near the edges or overlapping with
    # neighbours can be lost), but we should get a substantial fraction.
    assert result.count >= 20, result.count


def test_trailed_stars_count_one_per_trail():
    """Each continuous star trail must count as exactly one star, not
    multiple detections along its length."""
    img = make_trailed_star_field(n_stars=20, trail_length=15, seed=2)
    result = detect_stars(img)
    # Real count is 20; we should not over-count due to multiple peaks
    # along each trail.
    assert result.count <= 25, f"over-counted: {result.count} for 20 stars"


def test_round_stars_still_detected_with_long_exposure_settings():
    """Long-exposure settings shouldn't break detection of round stars
    (e.g. on a tracking mount, or short exposures)."""
    img, _ = make_star_field(n_stars=40, seed=1)
    result = detect_stars(img, max_trail_length=20)
    assert result.count >= 30


# ---------------------------------------------------------------------------
# Strobe / rolling-shutter trail rejection
# ---------------------------------------------------------------------------

def test_strobe_dots_rejected_as_group():
    """A line of evenly-spaced dots from a plane strobe must be removed."""
    img, _ = make_star_field(n_stars=30, seed=42)
    img_with_strobe = add_strobe_trail(
        img, x0=100, y0=100,
        dx_per_dot=15, dy_per_dot=8,
        n_dots=8, amplitude=180,
    )
    n_clean = detect_stars(img).count
    result = detect_stars(img_with_strobe)
    # Should remove ~all 8 dots, leaving roughly the same star count as
    # without the trail.
    assert abs(result.count - n_clean) <= 2, (result.count, n_clean)
    assert result.n_strobe_trails_removed >= 5


def test_two_strobe_trails_in_one_frame():
    """Multiple aircraft passing during the exposure - both must be removed."""
    img, _ = make_star_field(n_stars=30, seed=43)
    img2 = add_strobe_trail(
        img, x0=100, y0=100, dx_per_dot=12, dy_per_dot=5,
        n_dots=6, amplitude=160,
    )
    img2 = add_strobe_trail(
        img2, x0=400, y0=300, dx_per_dot=-8, dy_per_dot=14,
        n_dots=6, amplitude=170,
    )
    n_clean = detect_stars(img).count
    result = detect_stars(img2)
    assert abs(result.count - n_clean) <= 3, (result.count, n_clean)
    assert result.n_strobe_trails_removed >= 8


def test_strobe_filter_can_be_disabled():
    img, _ = make_star_field(n_stars=20, seed=44)
    img = add_strobe_trail(
        img, x0=100, y0=100, dx_per_dot=15, dy_per_dot=5,
        n_dots=8, amplitude=180,
    )
    on = detect_stars(img, reject_strobe_trails=True).count
    off = detect_stars(img, reject_strobe_trails=False).count
    # With filter off, the strobe dots should be counted alongside stars.
    # With filter on, they're removed. The difference is at least a few
    # dots (some may have been below threshold or near edges).
    assert off > on, (on, off)
    assert off >= on + 3, (on, off)


def test_strobe_filter_does_not_remove_real_stars():
    """Three real stars happening to be roughly aligned by chance should
    NOT be flagged as a strobe trail (spacing is uneven)."""
    img, _ = make_star_field(n_stars=80, seed=45)
    result = detect_stars(img)
    result_no_filter = detect_stars(img, reject_strobe_trails=False)
    # The strobe filter should remove very few or none of them.
    diff = result_no_filter.count - result.count
    assert diff <= 4, f"strobe filter removed {diff} real stars"


# ---------------------------------------------------------------------------
# End-to-end: long-exposure + strobe + calibration
# ---------------------------------------------------------------------------

def test_full_pipeline_long_exposure_with_strobe_and_calibration():
    """Realistic 60s frame: trailed stars, hot pixels, an aircraft strobe,
    calibrated with a master dark + hot pixel mask. Should give a clean
    star count without the hot pixels or strobe dots."""
    h, w = 480, 640
    hp = [(100, 200, 220), (300, 400, 200)]

    # 1. Build calibration from lens-cap stack.
    dark_stack = make_dark_stack(n=15, h=h, w=w, hot_pixels=hp)
    cal = build_calibration(dark_stack)

    # 2. Build science frame: trailed stars + same hot pixels + strobe.
    sci = make_trailed_star_field(
        h=h, w=w, n_stars=40, trail_length=10, seed=7,
    )
    for (y, x, val) in hp:
        sci[y, x] = val
    sci = add_strobe_trail(
        sci, x0=80, y0=300, dx_per_dot=14, dy_per_dot=-6,
        n_dots=7, amplitude=190,
    )

    result = detect_stars(sci, calibration=cal)
    assert result.calibration_applied
    assert result.n_strobe_trails_removed >= 4
    assert result.count >= 15
    # No detection should sit on a hot pixel.
    for s in result.stars:
        for (y, x, _) in hp:
            distance = ((s.x - x) ** 2 + (s.y - y) ** 2) ** 0.5
            assert distance > 5
