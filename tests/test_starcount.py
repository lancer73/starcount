"""
Tests using synthetic images. We generate sky images with known star
positions and check that the detector finds the right ballpark count.
Real test images would be ideal but synthetic gives reproducible CI.
"""
import io

import numpy as np
import pytest
from PIL import Image

from starcount import count_stars, detect_stars, SkyState


# ---------------------------------------------------------------------------
# Synthetic image generators
# ---------------------------------------------------------------------------

def make_star_field(
    h=480, w=640, n_stars=50, background=10, noise=2,
    gradient=0, seed=0,
):
    """Generate a synthetic sky with Gaussian PSF stars.

    gradient: peak brightness added as a horizontal gradient (simulates
              twilight or moon glare on one side).
    """
    rng = np.random.default_rng(seed)
    img = np.full((h, w), background, dtype=np.float32)

    if gradient > 0:
        ramp = np.linspace(0, gradient, w, dtype=np.float32)
        img += ramp[None, :]

    img += rng.normal(0, noise, size=(h, w)).astype(np.float32)

    # Place stars on a small grid of subpixel offsets.
    positions = []
    for _ in range(n_stars):
        x = rng.uniform(20, w - 20)
        y = rng.uniform(20, h - 20)
        amplitude = rng.uniform(40, 200)
        sigma = rng.uniform(0.9, 1.6)
        positions.append((x, y))
        # Render Gaussian on a small patch.
        size = 7
        x0, y0 = int(round(x)), int(round(y))
        ys, xs = np.mgrid[y0 - size:y0 + size + 1, x0 - size:x0 + size + 1]
        patch = amplitude * np.exp(
            -(((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma * sigma))
        )
        img[y0 - size:y0 + size + 1, x0 - size:x0 + size + 1] += patch

    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, positions


def to_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def to_jpg_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_clear_sky_finds_most_stars():
    img, pos = make_star_field(n_stars=50, background=8, noise=2, seed=1)
    result = detect_stars(img)
    # We don't expect 100% recall (PSF + threshold can miss faint ones),
    # but we should be in the right ballpark.
    assert 35 <= result.count <= 60, result.count
    assert result.sky_state == SkyState.CLEAR


def test_twilight_with_gradient():
    # Bright background gradient on one side, fewer visible stars.
    img, _ = make_star_field(
        n_stars=30, background=70, noise=4, gradient=80, seed=2,
    )
    result = detect_stars(img)
    # Twilight: should still find a meaningful fraction. Background
    # subtraction is the key here.
    assert result.count >= 15, (result.count, result.sky_state)
    assert result.sky_state in (SkyState.TWILIGHT, SkyState.CLEAR)


def test_thin_cloud_low_contrast():
    # Lots of background haze, low star amplitudes.
    img, _ = make_star_field(
        n_stars=25, background=40, noise=3, seed=3,
    )
    result = detect_stars(img)
    assert result.count >= 10, result.count


def test_overcast_returns_zero_with_state():
    # Uniform gray, no stars.
    rng = np.random.default_rng(0)
    img = (np.full((480, 640), 60) + rng.normal(0, 0.5, (480, 640)))
    img = np.clip(img, 0, 255).astype(np.uint8)
    result = detect_stars(img)
    assert result.count == 0
    assert result.sky_state == SkyState.OVERCAST


def test_lens_cap_underexposed():
    img = np.zeros((480, 640), dtype=np.uint8)
    result = detect_stars(img)
    assert result.count == 0
    assert result.sky_state == SkyState.UNDEREXPOSED


def test_daylight_saturated():
    img = np.full((480, 640), 220, dtype=np.uint8)
    result = detect_stars(img)
    assert result.count == 0
    assert result.sky_state == SkyState.SATURATED


def test_jpg_input_via_bytes():
    img, _ = make_star_field(n_stars=30, seed=4)
    data = to_jpg_bytes(img)
    n = count_stars(data)
    assert n > 10


def test_png_input_via_bytes():
    img, _ = make_star_field(n_stars=30, seed=5)
    data = to_png_bytes(img)
    n = count_stars(data)
    assert n > 10


def test_rgb_input_array():
    img, _ = make_star_field(n_stars=30, seed=6)
    rgb = np.stack([img, img, img], axis=-1)
    n = count_stars(rgb)
    assert n > 10


def test_large_image_downsampled():
    # Test the downsampling code path for big images.
    img, _ = make_star_field(h=2400, w=3200, n_stars=80, seed=7)
    result = detect_stars(img)
    assert result.image_shape == (2400, 3200)
    assert result.count > 30


def test_small_image():
    # Tiny image - make sure we don't crash on edge cases.
    img, _ = make_star_field(h=200, w=200, n_stars=10, seed=8)
    result = detect_stars(img)
    assert result.count >= 5


def test_hot_pixel_rejection():
    # Plain dark frame with one bright pixel - should NOT be counted as a star.
    img = np.full((480, 640), 8, dtype=np.uint8)
    img[240, 320] = 255  # single hot pixel
    result = detect_stars(img)
    # Either rejected by overcast state or by shape filter.
    assert result.count == 0


def test_result_fields_present():
    img, _ = make_star_field(n_stars=30, seed=9)
    result = detect_stars(img)
    assert result.count == len(result.stars)
    assert result.image_shape == img.shape
    assert isinstance(result.sky_state, SkyState)
    if result.count > 0:
        s = result.stars[0]
        assert 0 <= s.x < img.shape[1]
        assert 0 <= s.y < img.shape[0]
        assert s.intensity > 0


def test_satellite_trail_not_counted_as_many_stars():
    """A linear streak should not produce a row of false detections."""
    img, _ = make_star_field(n_stars=20, seed=10)
    # Draw a bright horizontal streak across 100 pixels.
    img[240, 200:300] = 200
    img[241, 200:300] = 180
    img[239, 200:300] = 180
    n_with_trail = detect_stars(img).count
    n_without = detect_stars(make_star_field(n_stars=20, seed=10)[0]).count
    # The trail should not produce one detection per local-max segment.
    # A 100-pixel streak with neighborhood=10 could in theory yield ~10
    # peaks; the eccentricity filter keeps it well below that.
    assert n_with_trail <= n_without + 8, (n_with_trail, n_without)
