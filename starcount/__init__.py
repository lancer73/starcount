"""
starcount - lightweight star counting for Raspberry Pi.

Public API:
    count_stars(image, calibration=None)   -> int
    detect_stars(image, calibration=None)  -> StarResult
    StarResult, Star, SkyState             -> result types

    build_master_dark(images)              -> ndarray
    build_hot_pixel_mask(images)           -> ndarray (bool)
    build_calibration(images)              -> Calibration
    Calibration                            -> bundle for detect_stars()

Algorithm is a stripped-down adaptation of the RMS (Croatian Meteor Network)
ExtractStars approach: local-maxima detection with adaptive thresholding plus
geometric hot-pixel rejection. The expensive 2D-Gaussian PSF fit from RMS is
replaced with a moments-based shape filter, which keeps dependencies to
numpy + scipy.ndimage + Pillow only.

For long-exposure cameras (up to 1 minute exposures), the detector also
accepts elongated star trails and uses a global collinearity test to reject
dotted strobe trails caused by aircraft / satellites on rolling-shutter
sensors.
"""

from .core import (
    count_stars,
    detect_stars,
    StarResult,
    Star,
    SkyState,
)

from .calibration import (
    Calibration,
    build_master_dark,
    build_hot_pixel_mask,
    build_calibration,
)

__all__ = [
    "count_stars",
    "detect_stars",
    "StarResult",
    "Star",
    "SkyState",
    "Calibration",
    "build_master_dark",
    "build_hot_pixel_mask",
    "build_calibration",
]
__version__ = "0.2.0"
