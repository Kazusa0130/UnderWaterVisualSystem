"""Light-spot detector for underwater LED markers (migrated from lateral_docking).

``detect(frame)`` returns the centres of the LED light spots in one frame.

What the data looks like
------------------------
* LED cores are saturated white plateaus a few pixels wide.  Their green
  colour only survives in the unsaturated rim around the core.
* Bright halos carry diffraction spikes and bumps, which create extra local
  maxima next to every LED.
* Pool lights appear as white or orange/blue streaks and fragments.
* At close range, neighbouring LEDs merge into one saturated plateau.  In
  brighter recordings the green bloom joins LEDs whose white emitters are
  still clearly apart, and single cores grow past 3000 px.

Pipeline
--------
1. Brightness ``V = max(B, G, R)``, smoothed with a 3x3 Gaussian.
2. Seeds: local maxima with ``V >= seed_min``, visited brightest first.
3. Core (flood fill): the 4-connected region ``>= core_ratio * peak``.  Its
   pixels are claimed, so other seeds on the same plateau are skipped.
4. Significance (flood fill): from an unsaturated peak, fill down to
   ``peak - max(dyn_abs, dyn_rel * peak)``.  Reaching a brighter pixel means
   the peak is a bump on the halo of a brighter spot.
5. Gates: core area and elongation, rim colour (hue, greenness, share of
   green-dominant pixels) and, for unsaturated spots, a dark background ring.
6. Touching LEDs: a large core is split at distance-transform necks between
   lobes of similar radius, or, for a saturated core, into its separate white
   (all channels saturated) emitters, whichever finds more LEDs.
7. Centre: for a saturated core, the centroid of its white emitter; else the
   intensity-weighted centroid of the core.  Split cores give the lobe or
   emitter centres.

Example::

    from detect import detect
    centers = detect(frame)  # (N, 2) array of (x, y), brightest spot first

``python src/detect.py <video|image|camera index>`` shows the detections.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np

# Mask-only fixed-range flood fill that writes 255 into the mask.
_FLOOD_FLAGS = cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
_K3 = np.ones((3, 3), np.uint8)
# The rim is sampled within 4 px of the core, so core crops keep a 6 px margin.
_RIM_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
# Detached white emitters sit inside a 1-2 px green-saturated halo, so sample
# slightly wider (6 px radius) to reach the unsaturated green rim cleanly.
_WHITE_RIM_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
_MARGIN = 6
_RIM_RANGE = (0.15, 0.85)  # rim brightness as a fraction of the peak
_RIM_MIN_PIXELS = 4
_SPLIT_UPSAMPLE = 4
_IMAGE_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class SpotParams:
    """Tuning parameters of :func:`detect`.

    Brightness values refer to the 3x3-smoothed max-channel image (0-255).

    Attributes:
        seed_min: Minimum peak brightness of a spot.
        sat_level: Peaks at or above this value count as saturated LED cores
            and skip the significance and background checks.
        dyn_abs, dyn_rel: An unsaturated peak must be separated from every
            brighter pixel by a dip of ``max(dyn_abs, dyn_rel * peak)``.
        core_ratio: The core is the 4-connected region around the peak that
            is at least ``core_ratio * peak``.
        min_area, max_area: Allowed core area in pixels.
        max_elong: Maximum elongation (major/minor axis ratio from the second
            moments) of a core that is not split.
        hue_range: Allowed median rim hue (OpenCV scale 0-180, green is 60).
        min_green: Minimum rim greenness ``(G - (B + R) / 2) / G``.
        min_green_share: Minimum share of rim pixels whose largest channel is G.
        bg_inner, bg_outer: Radii in pixels of the background ring checked
            around unsaturated peaks.
        max_bg_ratio: Maximum 25th-percentile brightness of that ring, as a
            fraction of the peak.
        split_min_area: Cores at least this large are checked for touching
            LEDs.
        split_neck: Two lobes are separate LEDs if the distance transform at
            the neck between them is below ``split_neck`` times the radius of
            the smaller lobe.
        split_min_radius: Minimum lobe radius in pixels.
        split_min_lobe_ratio: Lobes narrower than this fraction of the widest
            lobe are rim bumps and are ignored.
        split_max_elong: Maximum core elongation eligible for splitting.
            Prevents long linear specular reflections on metal struts from
            bypassing ``max_elong`` through distance-transform width ripples.
            ``0`` disables the cap.
        split_lobe_min_ch: Minimum local ``min(B, G, R) / peak`` (within a
            3x3 window around a lobe centre) required to keep a lobe from
            :func:`_split_lobes` on colour frames.  Drops pure-green bloom
            lobes next to a single white LED and green ripple lobes along
            reflections.  ``0`` disables the check.
        min_core_ch_ratio: Minimum mean ``min(B, G, R) / max(B, G, R)`` inside
            a core that lacks a saturated white emitter.  Rejects pure-green
            reflections, lens-dome glares and detached bloom patches on colour
            frames.  ``0`` disables the check.
        min_white_share: Minimum fraction of core pixels reaching
            ``white_level`` (alongside ``white_min_area``) for a core to count
            as white-cored.
        mid_ratio, max_mid_elong: Cores without a white emitter are also
            flood-filled down to ``mid_ratio * peak`` (8-connected) and
            rejected when that region's elongation exceeds ``max_mid_elong``.
            Rejects linear edge glints on acrylic plates and metal struts whose
            90% core is a small hotspot.  ``max_mid_elong = 0`` disables it.
        min_unsat_area_ratio, unsat_ref_min_area: When the frame contains a
            saturated white LED whose core area is at least
            ``unsat_ref_min_area``, unsaturated spots smaller than
            ``min_unsat_area_ratio`` times the largest such area are rejected
            as dim specular reflections (e.g. from a rear acrylic plate).
            ``min_unsat_area_ratio = 0`` disables the check.
        white_level, white_dip: An LED's emitter saturates all three
            channels, while the bloom that joins neighbouring LEDs is
            saturated in green only.  A saturated core is split into one spot
            per emitter when its smallest channel reaches ``white_level`` in
            two or more places that stay apart down to
            ``white_level - white_dip``.  ``white_level = 0`` disables the
            check.
        white_min_area, white_min_ratio: A white region counts if it has at
            least ``white_min_area`` pixels and ``white_min_ratio`` times the
            pixels of the largest white region of the core.
        white_centre: Place an unsplit saturated core at the centroid of its
            white pixels (weights ramping up from ``white_level - white_dip``)
            instead of the core's centroid, which bloom and spikes pull aside.
    """

    seed_min: int = 150
    sat_level: int = 250
    dyn_abs: int = 20
    dyn_rel: float = 0.25
    core_ratio: float = 0.9
    min_area: int = 3
    max_area: int = 6000
    max_elong: float = 3.0
    hue_range: tuple[int, int] = (50, 90)
    min_green: float = 0.05
    min_green_share: float = 0.9
    bg_inner: int = 9
    bg_outer: int = 15
    max_bg_ratio: float = 0.08
    split_min_area: int = 30
    split_neck: float = 0.9
    split_min_radius: float = 1.5
    split_min_lobe_ratio: float = 0.6
    split_max_elong: float = 5.5
    split_lobe_min_ch: float = 0.20
    min_core_ch_ratio: float = 0.16
    min_white_share: float = 0.03
    mid_ratio: float = 0.65
    max_mid_elong: float = 3.5
    min_unsat_area_ratio: float = 0.03
    unsat_ref_min_area: float = 120.0
    white_level: int = 230
    white_dip: int = 30
    white_min_area: int = 3
    white_min_ratio: float = 0.15
    white_centre: bool = True


DEFAULT_PARAMS = SpotParams()


def _flood(
    img: np.ndarray, mask: np.ndarray, x: int, y: int, lo_diff: float, connectivity: int
) -> tuple[int, int, np.ndarray]:
    """Flood-fill from ``(x, y)`` over pixels in ``[img[y, x] - lo_diff, 255]``.

    ``mask`` is the shared (H+2, W+2) work buffer; the filled region is
    copied out and cleared again so the buffer stays all zero.

    Returns:
        ``(x0, y0, region)``: the region as a boolean array whose top-left
        corner is at ``(x0, y0)`` in image coordinates.
    """
    _, _, _, (rx, ry, rw, rh) = cv2.floodFill(
        img, mask, (x, y), 0, lo_diff, 255, connectivity | _FLOOD_FLAGS
    )
    window = mask[ry + 1:ry + 1 + rh, rx + 1:rx + 1 + rw]
    region = window > 0
    window[:] = 0
    return rx, ry, region


def _elongation(mask: np.ndarray) -> float:
    """Major/minor axis ratio of a binary region from its second moments."""
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        return 1.0
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    half_diff = math.hypot((mu20 - mu02) / 2.0, mu11)
    mean = (mu20 + mu02) / 2.0
    return math.sqrt((mean + half_diff) / max(mean - half_diff, 1e-6))


def _split_lobes(core: np.ndarray, p: SpotParams) -> list[tuple[float, float, float]]:
    """Find the lobes of touching LEDs in a binary core.

    The core is upsampled and its distance transform searched for maxima that
    are separated from every wider maximum by a neck narrower than
    ``split_neck`` times their own radius (dynamics on the distance
    transform, computed with descending flood fills).

    Returns:
        ``(x, y, radius)`` per lobe in core-local pixel coordinates, widest
        first.  One entry means the core is a single LED.
    """
    up = _SPLIT_UPSAMPLE
    big = cv2.resize(core.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    big = np.pad((big >= 0.5).astype(np.uint8), up)
    dist = cv2.distanceTransform(big, cv2.DIST_L2, 5)
    peaks = (dist >= cv2.dilate(dist, _K3)) & (dist >= p.split_min_radius * up)
    ys, xs = np.nonzero(peaks)
    order = np.argsort(-dist[ys, xs], kind="stable")
    mask = np.zeros((dist.shape[0] + 2, dist.shape[1] + 2), np.uint8)
    claimed = np.zeros(dist.shape, bool)
    lobes: list[tuple[float, float, float]] = []
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        if claimed[y, x]:
            continue
        radius = float(dist[y, x])
        _, _, _, (rx, ry, rw, rh) = cv2.floodFill(
            dist, mask, (x, y), 0, (1.0 - p.split_neck) * radius, 1e9, 8 | _FLOOD_FLAGS
        )
        window = mask[ry + 1:ry + 1 + rh, rx + 1:rx + 1 + rw]
        region = window > 0
        window[:] = 0
        claimed_window = claimed[ry:ry + rh, rx:rx + rw]
        separate = (
            dist[ry:ry + rh, rx:rx + rw][region].max() <= radius + 1e-3
            and not (claimed_window & region).any()
        )
        claimed_window |= region
        if separate:
            # Upsampled pixel index -> source pixel coordinate.
            lobes.append((x / up - 1.5 + 0.5 / up, y / up - 1.5 + 0.5 / up, radius / up))
    if lobes:
        widest = lobes[0][2]
        lobes = [lobe for lobe in lobes if lobe[2] >= p.split_min_lobe_ratio * widest]
    return lobes


def _filter_green_lobes(
    bgr: np.ndarray, lobes: list[tuple[float, float, float]], min_low: float
) -> list[tuple[float, float, float]]:
    """Drop distance-transform lobes that sit on pure-green bloom or streaks."""
    low = bgr.min(axis=2)
    h, w = low.shape
    kept: list[tuple[float, float, float]] = []
    for lx, ly, radius in lobes:
        ix, iy = int(round(lx)), int(round(ly))
        patch = low[max(0, iy - 1):min(h, iy + 2), max(0, ix - 1):min(w, ix + 2)]
        if patch.size and float(patch.max()) >= min_low:
            kept.append((lx, ly, radius))
    return kept


def _white_regions(
    bgr: np.ndarray, core: np.ndarray, p: SpotParams
) -> list[tuple[float, float, int]]:
    """Separate white (all channels saturated) emitters inside a core.

    The core is cut into the connected regions where the smallest channel is
    at least ``white_level - white_dip``; a region holds an emitter if some of
    its pixels reach ``white_level``.  The dip keeps compression noise inside
    one emitter (values hovering around ``white_level``) from splitting it.

    Args:
        bgr: BGR crop around the core.
        core: Binary (0/1) core mask of the crop.
        p: Tuning parameters.

    Returns:
        ``(x, y, white_pixels)`` per emitter in crop coordinates (centroid of
        its white pixels), largest first.  Emitters below ``white_min_area``
        or ``white_min_ratio`` of the largest are dropped.
    """
    low = bgr.min(axis=2)
    inside = core > 0
    ys, xs = np.nonzero((low >= p.white_level) & inside)
    if len(ys) == 0:
        return []
    n, labels = cv2.connectedComponents(
        ((low >= p.white_level - p.white_dip) & inside).astype(np.uint8), connectivity=8
    )
    lab = labels[ys, xs]  # every white pixel lies in one of these regions
    count = np.bincount(lab, minlength=n)
    if np.count_nonzero(count) < 2:
        return []
    sx = np.bincount(lab, weights=xs, minlength=n)
    sy = np.bincount(lab, weights=ys, minlength=n)
    regions = sorted(
        ((sx[k] / count[k], sy[k] / count[k], int(count[k])) for k in np.nonzero(count)[0]),
        key=lambda r: -r[2],
    )
    floor = max(p.white_min_area, p.white_min_ratio * regions[0][2])
    return [r for r in regions if r[2] >= floor]


def _rim_is_green(
    bgr: np.ndarray,
    bright: np.ndarray,
    core: np.ndarray,
    peak: int,
    p: SpotParams,
    *,
    allow_backlit_arc: bool = False,
    require_rim: bool = False,
    rim_kernel: np.ndarray = _RIM_KERNEL,
) -> bool:
    """Check the colour of the unsaturated rim around a core.

    Args:
        bgr: BGR crop around the core.
        bright: Unsmoothed brightness of the same crop.
        core: Binary (0/1) core mask of the crop.
        peak: Peak brightness of the core.
        p: Tuning parameters.
        allow_backlit_arc: When True (for compact saturated white-cored LEDs),
            allow an LED sitting directly against a bright cyan pool window to
            pass if its unobstructed arc exhibits a strong pure-green halo.
        require_rim: When True, return False if fewer than ``_RIM_MIN_PIXELS``
            unsaturated rim pixels exist (rejects white highlights completely
            embedded inside a bright cyan window).
        rim_kernel: Structuring element defining the rim sampling radius.

    Returns:
        True if the rim is LED green, or (unless ``require_rim`` is True) if
        it has too few unsaturated pixels to judge.
    """
    lo, hi = _RIM_RANGE
    rim = (
        (cv2.dilate(core, rim_kernel) > 0)
        & (core == 0)
        & (bright >= max(15.0, lo * peak))  # stay above sensor noise
        & (bright <= hi * peak)
    )
    n_rim = int(np.count_nonzero(rim))
    if n_rim < _RIM_MIN_PIXELS:
        return not require_rim
    pixels = bgr[rim].astype(np.float32)
    b, g, r = pixels[:, 0].mean(), pixels[:, 1].mean(), pixels[:, 2].mean()
    greenness = (g - 0.5 * (b + r)) / max(float(g), 1.0)
    green_share = float(np.mean(pixels[:, 1] >= pixels.max(axis=1)))
    hsv_rim = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[rim]
    hue = float(np.median(hsv_rim[:, 0]))
    if (
        p.hue_range[0] <= hue <= p.hue_range[1]
        and greenness >= p.min_green
        and green_share >= p.min_green_share
    ):
        return True
    if not allow_backlit_arc:
        return False

    # Backlit window-adjacent LED rescue: one side of the rim may lie on a
    # bright cyan pool window (B >= G), pulling the 360-deg median hue/share,
    # while the unobstructed water side keeps an unambiguous emerald-green halo.
    # Pure cyan windows, blue ceiling lamps and orange/white pool lights have
    # near-zero (G - B >= 15 & G - R >= 15) pixels and fail every gate below.
    if greenness < max(p.min_green, 0.12) or green_share < 0.35:
        return False
    gb = pixels[:, 1] - pixels[:, 0]
    gr = pixels[:, 1] - pixels[:, 2]
    strong_green = int(np.count_nonzero((gb >= 15.0) & (gr >= 15.0)))
    if strong_green < max(10, int(0.15 * n_rim)):
        return False
    g_score = np.minimum(gb, gr)
    top_k = max(6, int(round(0.35 * n_rim)))
    top_idx = np.argpartition(g_score, -top_k)[-top_k:]
    top_pix = pixels[top_idx]
    top_hue = float(np.median(hsv_rim[top_idx, 0]))
    top_g = float(top_pix[:, 1].mean())
    top_greenness = (
        top_g - 0.5 * (float(top_pix[:, 0].mean()) + float(top_pix[:, 2].mean()))
    ) / max(top_g, 1.0)
    top_g_share = float(np.mean(top_pix[:, 1] >= top_pix.max(axis=1)))
    return (
        p.hue_range[0] <= top_hue <= min(float(p.hue_range[1]), 85.0)
        and top_greenness >= max(p.min_green, 0.20)
        and top_g_share >= 0.90
        and float(np.median(gb[top_idx])) >= 12.0
        and float(np.median(gr[top_idx])) >= 15.0
    )


def _rescue_backlit_white_emitters(
    bgr_crop: np.ndarray,
    bright_crop: np.ndarray,
    core_crop: np.ndarray,
    core_area: int,
    peak: int,
    p: SpotParams,
) -> list[tuple[float, float, float]]:
    """Detach compact white-cored LEDs fused into a bright cyan pool window.

    In ``bright = max(B, G, R)``, a saturated LED touching a bright cyan window
    (high B and G, lower R) merges into one large blob whose rim is dominated
    by the cyan window.  In ``min(B, G, R)`` the circular white LED emitter
    cleanly detaches from the cyan background and exposes its own green halo.
    """
    if p.white_level <= 0:
        return []
    low = bgr_crop.min(axis=2)
    inside = core_crop > 0
    white_seed = (low >= p.white_level) & inside
    if int(np.count_nonzero(white_seed)) < p.white_min_area:
        return []
    white_mask = ((low >= p.white_level - p.white_dip) & inside).astype(np.uint8)
    n_comp, labels = cv2.connectedComponents(white_mask, connectivity=8)
    if n_comp <= 1:
        return []

    rescued: list[tuple[float, float, float]] = []
    h, w = low.shape
    low_f = low.astype(np.float32)
    floor_val = float(p.white_level - p.white_dip)
    for k in range(1, n_comp):
        comp = labels == k
        w_area = int(np.count_nonzero(comp))
        if not (p.min_area <= w_area <= p.max_area):
            continue
        if int(np.count_nonzero(white_seed & comp)) < p.white_min_area:
            continue
        wmask = comp.astype(np.uint8)
        if _elongation(wmask) > p.max_elong:
            continue
        if not _rim_is_green(
            bgr_crop,
            bright_crop,
            wmask,
            peak,
            p,
            allow_backlit_arc=True,
            require_rim=True,
            rim_kernel=_WHITE_RIM_KERNEL,
        ):
            continue
        weight = np.clip(low_f - floor_val, 0.0, None) * wmask
        total = float(weight.sum())
        if total <= 0.0:
            ys, xs = np.nonzero(comp)
            cx_l, cy_l = float(xs.mean()), float(ys.mean())
        else:
            gy, gx = np.mgrid[0:h, 0:w]
            cx_l = float((weight * gx).sum()) / total
            cy_l = float((weight * gy).sum()) / total
        rescued.append((cx_l, cy_l, float(w_area)))
    return rescued


def _ring_offsets(r_inner: int, r_outer: int) -> tuple[np.ndarray, np.ndarray]:
    """(dy, dx) offsets of the pixels in an annulus around the origin."""
    dy, dx = np.mgrid[-r_outer:r_outer + 1, -r_outer:r_outer + 1]
    d2 = dy * dy + dx * dx
    keep = (d2 >= r_inner * r_inner) & (d2 <= r_outer * r_outer)
    return dy[keep], dx[keep]


def detect(image: np.ndarray, params: SpotParams = DEFAULT_PARAMS) -> np.ndarray:
    """Detect the LED light spots in one frame.

    Args:
        image: BGR ``(H, W, 3)`` or grayscale ``(H, W)`` uint8 frame.  The
            rim colour check is skipped for grayscale input.
        params: Tuning parameters.

    Returns:
        ``(N, 2)`` float array of spot centres ``(x, y)`` in pixels, with
        pixel centres at integer coordinates (the OpenCV convention used by
        ``cv2.solvePnP``).  Spots are ordered by decreasing peak brightness;
        the array is empty when no spot is found.

    Raises:
        TypeError: If ``image`` is not uint8.
        ValueError: If ``image`` is neither ``(H, W)`` nor ``(H, W, 3)``.
    """
    return detect_with_areas(image, params)[0]


def detect_with_areas(
    image: np.ndarray, params: SpotParams = DEFAULT_PARAMS
) -> tuple[np.ndarray, np.ndarray]:
    """Like :func:`detect`, but also returns the core area of every spot.

    The area is the pixel count of the spot's core (the region at least
    ``core_ratio`` times its peak; for a saturated LED, the saturated
    plateau).  The lobes of a split core share its area equally.

    Returns:
        ``(centers, areas)``: the ``(N, 2)`` array of :func:`detect` and an
        ``(N,)`` float array of core areas in pixels, in the same order.
    """
    empty = (np.zeros((0, 2)), np.zeros(0))
    if image is None or image.size == 0:
        return empty
    if image.dtype != np.uint8:
        raise TypeError(f"expected a uint8 image, got {image.dtype}")
    if image.ndim == 3 and image.shape[2] == 3:
        b, g, r = cv2.split(image)
        bright = cv2.max(cv2.max(b, g), r)
        bgr = image
    elif image.ndim == 2:
        bright, bgr = image, None
    else:
        raise ValueError(f"expected an (H, W) or (H, W, 3) image, got shape {image.shape}")

    p = params
    smooth = cv2.GaussianBlur(bright, (3, 3), 0)
    h, w = smooth.shape
    ys, xs = np.nonzero((smooth >= cv2.dilate(smooth, _K3)) & (smooth >= p.seed_min))
    if len(ys) == 0:
        return empty
    peaks = smooth[ys, xs].astype(np.int32)
    ring_dy, ring_dx = _ring_offsets(p.bg_inner, p.bg_outer)
    claimed = np.zeros((h, w), bool)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    centers: list[tuple[float, float]] = []
    areas: list[float] = []
    max_white_area = 0.0

    for i in np.argsort(-peaks, kind="stable"):
        x, y, peak = int(xs[i]), int(ys[i]), int(peaks[i])
        if claimed[y, x]:
            continue
        # Core: claim it so the other maxima on the same plateau are skipped.
        level = math.ceil(p.core_ratio * peak)
        cx, cy, core = _flood(smooth, mask, x, y, peak - level, 4)
        claimed[cy:cy + core.shape[0], cx:cx + core.shape[1]] |= core
        saturated = peak >= p.sat_level
        if not saturated:
            # A bump on the halo of a brighter spot reaches that spot before
            # the brightness has dropped by the required dip.
            floor = max(0, math.floor(peak - max(p.dyn_abs, p.dyn_rel * peak)))
            rx, ry, region = _flood(smooth, mask, x, y, peak - floor, 8)
            if smooth[ry:ry + region.shape[0], rx:rx + region.shape[1]][region].max() > peak:
                continue
        area = int(np.count_nonzero(core))
        if area < p.min_area:
            continue
        if area > p.max_area:
            # A saturated LED fused into a giant bright cyan pool window can
            # exceed max_area in max(B, G, R); detach its compact white emitter.
            if saturated and bgr is not None and p.white_level > 0:
                x0, y0 = max(0, cx - _MARGIN), max(0, cy - _MARGIN)
                x1, y1 = min(w, cx + core.shape[1] + _MARGIN), min(h, cy + core.shape[0] + _MARGIN)
                core_crop = np.zeros((y1 - y0, x1 - x0), np.uint8)
                core_crop[cy - y0:cy - y0 + core.shape[0], cx - x0:cx - x0 + core.shape[1]] = core
                for rx_l, ry_l, r_area in _rescue_backlit_white_emitters(
                    bgr[y0:y1, x0:x1], bright[y0:y1, x0:x1], core_crop, area, peak, p
                ):
                    centers.append((x0 + rx_l, y0 + ry_l))
                    areas.append(r_area)
                    if r_area > max_white_area:
                        max_white_area = r_area
            continue
        if (
            not saturated
            and p.min_unsat_area_ratio > 0.0
            and max_white_area >= p.unsat_ref_min_area
            and area < p.min_unsat_area_ratio * max_white_area
        ):
            continue

        # Crop with a margin for the rim, the background ring and the split.
        x0, y0 = max(0, cx - _MARGIN), max(0, cy - _MARGIN)
        x1, y1 = min(w, cx + core.shape[1] + _MARGIN), min(h, cy + core.shape[0] + _MARGIN)
        core_crop = np.zeros((y1 - y0, x1 - x0), np.uint8)
        core_crop[cy - y0:cy - y0 + core.shape[0], cx - x0:cx - x0 + core.shape[1]] = core
        bgr_crop = bgr[y0:y1, x0:x1] if bgr is not None else None
        bright_crop = bright[y0:y1, x0:x1]

        white_pixels = 0
        has_white = False
        core_low = None
        if bgr is not None:
            core_low = bgr[cy:cy + core.shape[0], cx:cx + core.shape[1]][core].min(axis=1)
            if p.white_level > 0:
                white_pixels = int(np.count_nonzero(core_low >= p.white_level))
                has_white = (
                    white_pixels >= p.white_min_area
                    and white_pixels >= p.min_white_share * area
                )

        if bgr_crop is not None and not _rim_is_green(
            bgr_crop,
            bright_crop,
            core_crop,
            peak,
            p,
            allow_backlit_arc=False,
        ):
            if saturated and white_pixels >= p.white_min_area:
                for rx_l, ry_l, r_area in _rescue_backlit_white_emitters(
                    bgr_crop, bright_crop, core_crop, area, peak, p
                ):
                    centers.append((x0 + rx_l, y0 + ry_l))
                    areas.append(r_area)
                    if r_area > max_white_area:
                        max_white_area = r_area
            continue
        if not saturated:
            # Unsaturated LEDs are small and far away, on a dark background.
            ry_, rx_ = y + ring_dy, x + ring_dx
            inside = (ry_ >= 0) & (ry_ < h) & (rx_ >= 0) & (rx_ < w)
            ring = bright[ry_[inside], rx_[inside]]
            if ring.size and np.percentile(ring, 25) > p.max_bg_ratio * peak:
                continue

        if bgr is not None and not has_white and p.min_core_ch_ratio > 0.0:
            core_bright = float(
                bright[cy:cy + core.shape[0], cx:cx + core.shape[1]][core].mean()
            )
            if float(core_low.mean()) / max(core_bright, 1.0) < p.min_core_ch_ratio:
                continue

        if not has_white and p.max_mid_elong > 0.0:
            # Linear reflections along acrylic/metal edges can look compact at
            # core_ratio while stretching into a narrow line at mid_ratio.
            mid_level = max(15, math.ceil(p.mid_ratio * peak))
            _, _, mid_region = _flood(smooth, mask, x, y, peak - mid_level, 8)
            if _elongation(mid_region.astype(np.uint8)) > p.max_mid_elong:
                continue

        elong = _elongation(core_crop)
        if area >= p.split_min_area and (p.split_max_elong <= 0.0 or elong <= p.split_max_elong):
            # Touching LEDs, found two ways: necks in the core's shape (lobes)
            # and separate white emitters.  Whichever finds more LEDs wins;
            # on a tie the emitters win, since their centroids are not pulled
            # by the bloom.
            lobes = _split_lobes(core_crop, p)
            if len(lobes) >= 2 and bgr_crop is not None and p.split_lobe_min_ch > 0.0:
                lobes = _filter_green_lobes(bgr_crop, lobes, p.split_lobe_min_ch * peak)
            whites = []
            if saturated and bgr_crop is not None and p.white_level > 0 and has_white:
                whites = _white_regions(bgr_crop, core_crop, p)
            if len(whites) >= 2 and len(whites) >= len(lobes):
                total = float(sum(r[2] for r in whites))
                for wx, wy, wc in whites:
                    spot_area = area * wc / total
                    centers.append((x0 + wx, y0 + wy))
                    areas.append(spot_area)
                    if spot_area > max_white_area:
                        max_white_area = spot_area
                continue
            if len(lobes) >= 2:
                spot_area = area / len(lobes)
                centers.extend((x0 + lx, y0 + ly) for lx, ly, _ in lobes)
                areas.extend([spot_area] * len(lobes))
                if saturated and has_white and spot_area > max_white_area:
                    max_white_area = spot_area
                continue
        if elong > p.max_elong:
            # A saturated LED touching a thin bright cyan window sill can pass
            # rim greenness while stretching beyond max_elong; detach its
            # compact circular white emitter before rejecting.
            if saturated and bgr_crop is not None and white_pixels >= p.white_min_area:
                for rx_l, ry_l, r_area in _rescue_backlit_white_emitters(
                    bgr_crop, bright_crop, core_crop, area, peak, p
                ):
                    centers.append((x0 + rx_l, y0 + ry_l))
                    areas.append(r_area)
                    if r_area > max_white_area:
                        max_white_area = r_area
            continue
        if saturated and bgr_crop is not None and p.white_centre and white_pixels >= p.white_min_area:
            # The white emitter's centroid is not pulled by bloom and spikes.
            # Weights ramp up from white_level - white_dip, so the rim of the
            # emitter gives sub-pixel precision.
            low = bgr_crop.min(axis=2).astype(np.float32) * core_crop
            weight = np.clip(low - (p.white_level - p.white_dip), 0.0, None)
            gy, gx = np.mgrid[y0:y1, x0:x1]
            total = float(weight.sum())
            centers.append((float((weight * gx).sum()) / total, float((weight * gy).sum()) / total))
            areas.append(float(area))
            if has_white and area > max_white_area:
                max_white_area = float(area)
            continue
        weight = (smooth[y0:y1, x0:x1].astype(np.float32) - (level - 1)) * core_crop
        gy, gx = np.mgrid[y0:y1, x0:x1]
        total = float(weight.sum())
        centers.append((float((weight * gx).sum()) / total, float((weight * gy).sum()) / total))
        areas.append(float(area))
        if saturated and has_white and area > max_white_area:
            max_white_area = float(area)

    return (
        np.asarray(centers, dtype=np.float64).reshape(-1, 2),
        np.asarray(areas, dtype=np.float64),
    )


def detect_in_rois(
    image: np.ndarray,
    rois,
    params: SpotParams = DEFAULT_PARAMS,
    dedup_radius: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Run :func:`detect_with_areas` only inside each large ROI box.

    Only pixels inside the proposed ROI crops are processed by CPU flood-fill,
    greatly reducing CPU usage on Jetson Orin NX and isolating separate
    multi-cluster targets.

    Args:
        image: BGR ``(H, W, 3)`` or grayscale ``(H, W)`` uint8 frame.
        rois: Sequence of ``ROIBox`` objects or ``(x1, y1, x2, y2)`` tuples.
        params: Tuning parameters passed to :func:`detect_with_areas`.
        dedup_radius: Spots detected within this pixel distance in overlapping
            ROI margins are merged (keeping the larger core area).

    Returns:
        ``(centers, areas, per_roi_indices)`` where ``centers`` is ``(N, 2)``
        in full-frame pixel coordinates, ``areas`` is ``(N,)`` core pixel
        counts, and ``per_roi_indices[k]`` gives the indices into ``centers``
        belonging to ``rois[k]``.
    """
    empty_pts = np.zeros((0, 2), dtype=np.float64)
    empty_areas = np.zeros(0, dtype=np.float64)
    if image is None or image.size == 0 or not rois:
        return empty_pts, empty_areas, []

    h, w = image.shape[:2]
    all_centers: list[tuple[float, float]] = []
    all_areas: list[float] = []
    per_roi_indices: list[list[int]] = []
    r2 = float(dedup_radius) ** 2

    for roi in rois:
        if hasattr(roi, "as_tuple"):
            x1, y1, x2, y2 = roi.as_tuple()
        else:
            x1, y1, x2, y2 = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            per_roi_indices.append([])
            continue

        crop = image[y1:y2, x1:x2]
        pts, areas = detect_with_areas(crop, params=params)
        roi_idx: list[int] = []
        for (lx, ly), area in zip(pts, areas):
            gx, gy = float(lx + x1), float(ly + y1)
            matched = -1
            if r2 > 0.0:
                for prev_i, (px, py) in enumerate(all_centers):
                    if (gx - px) ** 2 + (gy - py) ** 2 <= r2:
                        matched = prev_i
                        break
            if matched >= 0:
                if float(area) > all_areas[matched]:
                    all_centers[matched] = (gx, gy)
                    all_areas[matched] = float(area)
                if matched not in roi_idx:
                    roi_idx.append(matched)
            else:
                new_i = len(all_centers)
                all_centers.append((gx, gy))
                all_areas.append(float(area))
                roi_idx.append(new_i)
        per_roi_indices.append(roi_idx)

    return (
        np.asarray(all_centers, dtype=np.float64).reshape(-1, 2),
        np.asarray(all_areas, dtype=np.float64),
        [np.asarray(idxs, dtype=int) for idxs in per_roi_indices],
    )


def draw_rois(image: np.ndarray, rois) -> np.ndarray:
    """Return a BGR copy of ``image`` with large ROI boxes drawn."""
    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for idx, roi in enumerate(rois):
        if hasattr(roi, "as_tuple"):
            x1, y1, x2, y2 = roi.as_tuple()
            label = f"ROI{idx}"
        else:
            x1, y1, x2, y2 = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            label = f"ROI{idx}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(
            vis, label, (x1 + 3, max(14, y1 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1, cv2.LINE_AA,
        )
    return vis


def draw_spots(image: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Return a BGR copy of ``image`` with the spot centres and indices drawn."""
    vis = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for i, (x, y) in enumerate(centers):
        c = (int(round(x)), int(round(y)))
        cv2.drawMarker(vis, c, (0, 0, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        cv2.putText(vis, str(i), (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"spots: {len(centers)}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the LED light spots found by detect().")
    parser.add_argument("source", help="video file, image file or camera index")
    parser.add_argument("--save", help="write the annotated image or video to this path")
    parser.add_argument("--no-show", action="store_true", help="do not open a window")
    args = parser.parse_args()

    if os.path.splitext(args.source)[1].lower() in _IMAGE_EXTS:
        image = cv2.imread(args.source)
        if image is None:
            raise SystemExit(f"cannot read {args.source}")
        centers = detect(image)
        for x, y in centers:
            print(f"{x:.2f} {y:.2f}")
        vis = draw_spots(image, centers)
        if args.save:
            cv2.imwrite(args.save, vis)
        if not args.no_show:
            cv2.imshow("spots", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    writer = None
    times_ms: list[float] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            centers = detect(frame)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            vis = draw_spots(frame, centers)
            if args.save:
                if writer is None:
                    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"XVID"), fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if not args.no_show:
                cv2.imshow("spots", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()
    if times_ms:
        print(f"{len(times_ms)} frames, detect(): median {np.median(times_ms):.1f} ms, "
              f"p95 {np.percentile(times_ms, 95):.1f} ms")


if __name__ == "__main__":
    main()
