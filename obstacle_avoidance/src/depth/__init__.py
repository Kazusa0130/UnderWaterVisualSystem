"""Stereo depth estimation package: LiteAnyStereo V2-M (primary) with FoundationStereo reference comparison."""

from depth.comparison import (
    DEFAULT_FOUNDATION_STEREO_REPO,
    FOUNDATION_STEREO_VARIANTS,
    FoundationStereoReconstructor,
)
from depth.estimator import (
    COMPARISON_MATCHER_TYPE,
    COMPARISON_MATCHER_TYPES,
    FOUNDATION_STEREO_MATCHER_TYPE,
    PRIMARY_MATCHER_TYPE,
    SUPPORTED_MATCHER_TYPES,
    DisparityMatcher,
    StereoDepth,
    StereoDepthEstimator,
    build_comparison_matcher,
    build_matcher,
    build_primary_matcher,
    resolve_matcher_settings,
)
from depth.geometry import (
    StereoGeometry,
    build_stereo_geometry,
    shift_right_view_for_signed_disparity,
    split_stereo_frame,
)
from depth.liteanystereo import (
    DEFAULT_LITEANYSTEREO_REPO,
    DEFAULT_LITEANYSTEREO_SIZE,
    DEFAULT_LITEANYSTEREO_VERSION,
    LITEANYSTEREO_LAS2_FILES,
    LiteAnyStereoMatcher,
)

__all__ = [
    "COMPARISON_MATCHER_TYPE",
    "COMPARISON_MATCHER_TYPES",
    "DEFAULT_FOUNDATION_STEREO_REPO",
    "DEFAULT_LITEANYSTEREO_REPO",
    "DEFAULT_LITEANYSTEREO_SIZE",
    "DEFAULT_LITEANYSTEREO_VERSION",
    "DisparityMatcher",
    "FOUNDATION_STEREO_MATCHER_TYPE",
    "FOUNDATION_STEREO_VARIANTS",
    "FoundationStereoReconstructor",
    "LITEANYSTEREO_LAS2_FILES",
    "LiteAnyStereoMatcher",
    "PRIMARY_MATCHER_TYPE",
    "SUPPORTED_MATCHER_TYPES",
    "StereoDepth",
    "StereoDepthEstimator",
    "StereoGeometry",
    "build_comparison_matcher",
    "build_matcher",
    "build_primary_matcher",
    "build_stereo_geometry",
    "resolve_matcher_settings",
    "shift_right_view_for_signed_disparity",
    "split_stereo_frame",
]
