# starcount

Lightweight Python library for counting stars in JPG / PNG images. Built to run on a Raspberry Pi 4. Algorithm is a stripped-down adaptation of the [RMS](https://github.com/CroatianMeteorNetwork/RMS) (Croatian Meteor Network) star extractor, with extra handling for long exposures and rolling-shutter strobe trails.

## Why another library

RMS is excellent but heavy: OpenCV, matplotlib, astropy, ephem, Cython modules, gstreamer bindings. For just *counting* stars on a Pi, that's overkill. This library uses **only numpy, scipy, and Pillow**. The expensive 2D Gaussian PSF fit is replaced with a moments-based shape filter plus a global collinearity test, keeping the dependency graph tiny.

## Install

On Raspberry Pi 4 (Raspberry Pi OS, Bookworm or later):

```bash
sudo apt install libopenblas0-pthread libgfortran5  # for scipy wheel
pip install numpy scipy Pillow
pip install .
```

All three dependencies have pre-built ARM wheels on piwheels (32-bit) and PyPI (64-bit), so installation is fast — no compilation required.

## Quickstart

```python
from starcount import count_stars, detect_stars

n = count_stars("sky.jpg")
result = detect_stars("sky.jpg")
print(result.count, result.sky_state, result.threshold_used)
```

## Calibration (lens-cap-on workflow)

For long exposures or any sensor with hot pixels, take a stack of **lens-cap-on** frames at the same exposure time as your science frames. Then build a `Calibration` once and pass it to every `detect_stars()` call.

```python
from starcount import build_calibration, detect_stars

# 1. Take ~15 lens-cap-on exposures at the same exposure time as your
#    science frames. Save as JPG/PNG, or pass numpy arrays directly.
dark_paths = ["dark_001.jpg", "dark_002.jpg", ...]

# 2. Build calibration data: master dark frame + hot-pixel mask.
cal = build_calibration(dark_paths)

# 3. (Optional) save it so you don't rebuild every session.
cal.save("calibration.npz")

# 4. Use it on every science frame.
result = detect_stars("sky.jpg", calibration=cal)
print(f"{result.count} stars, {result.n_strobe_trails_removed} plane strobes removed")
```

To load a saved calibration on next startup:

```python
from starcount import Calibration
cal = Calibration.load("calibration.npz")
```

### Master dark frame

`build_master_dark(images)` returns a 2D float32 array — the per-pixel dark level (thermal + electronic) at the configured exposure time. This gets subtracted from each science frame before star detection, removing fixed-pattern noise.

You can call this directly if you only want the dark frame:

```python
from starcount import build_master_dark
dark = build_master_dark(dark_paths)              # float32 array
dark = build_master_dark(dark_paths, method="mean")  # alternative method
```

### Hot pixel mask

`build_hot_pixel_mask(images)` returns a boolean array, `True` at known-bad pixel positions. These pixels are zeroed out before peak finding so they cannot produce false detections.

```python
from starcount import build_hot_pixel_mask
mask = build_hot_pixel_mask(dark_paths)
mask = build_hot_pixel_mask(
    dark_paths,
    sigma=6.0,                # how many sigma above background = hot
    absolute_threshold=80,    # OR-combined absolute cutoff
    require_persistent=True,  # filters out one-frame cosmic ray hits
)
```

The persistence check rejects single-frame cosmic ray hits: a real hot pixel is bright in *every* dark, a cosmic ray hits one pixel in one frame only.

### Important note on terminology

A **flat field** in astronomy requires a *uniformly illuminated* scene (twilight sky, electroluminescent panel, evenly-lit white wall). It captures pixel-to-pixel sensitivity variations and lens vignetting. With the lens cap on, you cannot make a flat field — you can only make a **dark frame**. The functions in this library produce dark frames and hot pixel masks, both of which are correctly built from lens-cap-on exposures. If you want a true flat field, point the camera at the twilight sky (uniformly grey) or a defocused white surface; that's a separate pipeline and not part of this library.

## Long exposures (up to 60 seconds)

The detector handles long exposures automatically. On a fixed mount, stars trail in the direction of Earth's rotation; at typical wide-field pixel scales (~1 arcmin/pixel) a 60-second exposure produces ~15-pixel star streaks. The detector treats each continuous trail as a single star (one count per trail), because the local-maximum search produces exactly one peak per connected bright region regardless of its length.

You can hint at expected trail length, though it's not strictly required:

```python
detect_stars(image, calibration=cal, max_trail_length=20)
```

## Rolling-shutter strobe rejection

Aircraft and many satellites carry **strobe lights** that blink at fixed intervals. On a rolling-shutter sensor (most CMOS cameras, including Pi cameras), each row is captured at a slightly different time during the exposure. A blinking moving source therefore appears as a **series of evenly-spaced bright dots** along the object's track, instead of a continuous streak. Each dot individually looks star-like.

The detector handles this with a global collinearity check: after collecting candidate stars, it looks for groups of 5 or more candidates that are:

- collinear within ~1.2 pixel of perpendicular distance, *and*
- spaced uniformly along the line (coefficient of variation under 0.20)

Such groups are flagged as strobe trails and removed from the star list. Random alignments of real stars almost never satisfy the uniformity test, so false positives are rare.

```python
result = detect_stars("sky.jpg", calibration=cal)
print(result.n_strobe_trails_removed)  # how many strobe dots were dropped

# Disable if you specifically want to count strobes too
detect_stars("sky.jpg", reject_strobe_trails=False)
```

## How it handles twilight and clouds

Three components, in order:

1. **Sky-state classifier.** Frames that are saturated (daylight, full-moon glare), uniformly overcast, or lens-capped return early with a state flag instead of bogus counts.
2. **Background subtraction.** A downsample → median-filter → upsample sequence builds a smooth background model and subtracts it. This flattens the gradient typical of twilight (bright horizon, dark zenith) and uneven cloud illumination.
3. **Adaptive threshold sweep.** Strict first (contrast > 40), then progressively loosens to contrast > 4. Stops once `min_stars` are found, or runs to the bottom of the ladder if not.

## Sky states

Returned in `result.sky_state`:

| State | Meaning |
|---|---|
| `CLEAR` | Normal night sky, plenty of stars expected |
| `TWILIGHT` | Bright sky background, few stars |
| `CLOUDY` | Moderate background, likely partial clouds |
| `OVERCAST` | Almost no contrast, no detection attempted |
| `SATURATED` | Daylight, full moon glare, or street lights |
| `UNDEREXPOSED` | Black frame (lens cap, broken sensor) |

## Performance

Targeted at Pi 4. Typical numbers measured on x86 reference (Pi 4 will be 3-4× slower):

| Scenario | x86 time |
|---|---|
| `build_calibration` from 15 × 1080p frames | ~1.3 s |
| `detect_stars` on 720p, no calibration | ~200 ms |
| `detect_stars` on 1080p with calibration, strobe-filter active | ~700 ms |
| Full 4K input (auto-downsampled to ~1500 px wide) | ~250 ms |

Expect roughly 1-2.5 seconds per frame on a Pi 4 — well within "lightweight" for periodic monitoring.

## Result fields

```python
@dataclass
class StarResult:
    count: int
    stars: List[Star]                # x, y, intensity, fwhm
    sky_state: SkyState
    threshold_used: float            # final contrast threshold
    background_median: float
    background_std: float
    image_shape: Tuple[int, int]
    n_strobe_trails_removed: int     # plane/satellite strobes filtered
    calibration_applied: bool
```

## Tunable parameters

```python
detect_stars(
    image,
    calibration=None,
    min_stars=20,            # stop loosening threshold once this is reached
    max_stars=1000,          # hard cap; above this we assume noise
    border=8,                # ignore detections this close to the image edge
    neighborhood=10,         # local-max search radius (pixels)
    max_candidates=5000,     # skip threshold levels that explode this badly
    max_trail_length=20,     # documentation hint for expected trail length
    reject_strobe_trails=True,  # toggle the rolling-shutter strobe filter
)
```

## Limitations and honest caveats

- **Counts, not identifies.** Returns *how many* point sources look like stars. No astrometric matching; can't tell Sirius from a hot pixel that survived the filter.
- **Calibration assumes stable conditions.** Master dark frames change with temperature and exposure time. If you change either substantially (e.g. summer vs winter, or 30 s vs 60 s exposures), rebuild the calibration.
- **Strobe filter requires ≥ 5 dots.** A short strobe trail with only 3-4 dots within the frame may not be flagged. In practice strobes that intersect a sky-camera frame produce many dots, so this is rarely an issue.
- **Continuous (non-strobed) satellite trails** appear as one long bright streak and produce a single detection — they get counted as one "star". If that matters for your application, add a post-filter on `Star.fwhm` (long streaks have unusually large fwhm).
- **Hot pixel mask covers ONLY persistent hot pixels.** Random sensor glitches in any single frame won't be in the mask, but they almost always fail the per-frame shape filter.
- **No deep learning.** A learned detector would handle clouds better, but breaks the "lightweight" goal.

## Privacy

No network calls, no telemetry, no cloud dependencies. Everything runs locally on your Pi.

## License

MIT. The algorithm is inspired by the GPL-3.0 RMS, but no RMS source code is reused or copied here — this is an independent implementation of the published approach (local maxima + adaptive thresholding + shape filtering, as described in Vida et al. 2021, *MNRAS* 506).
