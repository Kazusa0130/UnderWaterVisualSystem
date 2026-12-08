"""Pick the real target's light spots out of an unlabelled spot set.

Underwater, the LED array is mirrored by the water surface (and by walls), so
``detect.detect()`` usually returns two copies of the target: the real one and
its reflection.  The reflection appears above the real target, i.e. at smaller
image ``y``.  The original ``sort_points_`` rule (git ``e742068``) kept the
bottom-most 4 or 5 points by ``y``; here the same rule is applied to whole
groups of spots instead of single points, so a missing LED in the real group
cannot pull a reflected point in.

Steps of :func:`select_target_points`:

1. :func:`cluster_spots` groups the spots by single-linkage.  Edges of the
   minimum spanning tree longer than ``max(min_edge, edge_factor * median edge)``
   are cut, so the threshold follows the apparent size of the target.
2. Groups with fewer than ``min_group`` spots are ignored (stray spots).
3. The group with the largest mean ``y`` is the real target; the others are
   mirror points.
4. If the real group has more than ``max_points`` spots, only the bottom-most
   ``max_points`` are kept.

The module only needs numpy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Selection:
    """Result of :func:`select_target_points`.

    Attributes:
        kept: Indices (into the input array) of the candidate target points,
            ordered top to bottom.  Empty if no group has enough spots.
        mirror: Indices of every other spot (mirror group, stray spots and
            spots dropped by the ``max_points`` cap).
        n_groups: Number of spot groups found.
    """

    kept: np.ndarray
    mirror: np.ndarray
    n_groups: int


def _mst_edges(points: np.ndarray) -> list[tuple[float, int, int]]:
    """Prim's minimum spanning tree as a list of ``(length, i, j)``."""
    n = len(points)
    if n < 2:
        return []
    dist = np.linalg.norm(points[:, None] - points[None], axis=2)
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    best, parent = dist[0].copy(), np.zeros(n, int)
    edges = []
    for _ in range(n - 1):
        j = int(np.argmin(np.where(in_tree, np.inf, best)))
        edges.append((float(best[j]), int(parent[j]), j))
        in_tree[j] = True
        closer = (dist[j] < best) & ~in_tree
        best = np.where(closer, dist[j], best)
        parent = np.where(closer, j, parent)
    return edges


def cluster_spots(
    points: np.ndarray, edge_factor: float = 2.5, min_edge: float = 15.0
) -> list[np.ndarray]:
    """Group spots whose minimum-spanning-tree links are short.

    Args:
        points: ``(N, 2)`` array of ``(x, y)`` spot centres.
        edge_factor: A link longer than ``edge_factor`` times the median link
            separates two groups.  The median is dominated by the spacing
            inside a target, so the threshold scales with the target's size.
        min_edge: Lower bound of the cut threshold in pixels, so that jitter
            inside a tiny, distant target never splits it.

    Returns:
        List of index arrays, one per group.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(points)
    if n == 0:
        return []
    edges = _mst_edges(points)
    if not edges:
        return [np.arange(n)]
    cut = max(min_edge, edge_factor * float(np.median([e[0] for e in edges])))
    root = list(range(n))

    def find(a: int) -> int:
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for length, i, j in edges:
        if length <= cut:
            root[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(k)
    return [np.asarray(g) for g in groups.values()]


def select_target_points(
    points: np.ndarray,
    remove_mirror: bool = True,
    min_group: int = 4,
    max_points: int = 6,
    edge_factor: float = 2.5,
    min_edge: float = 15.0,
    areas: np.ndarray | None = None,
    min_spot_area_ratio: float = 0.1,
    min_group_area_ratio: float = 0.25,
) -> Selection:
    """Choose the candidate points of the real target.

    Args:
        points: ``(N, 2)`` array of ``(x, y)`` spot centres.
        remove_mirror: If False the groups are not examined and the
            bottom-most ``max_points`` spots are kept.
        min_group: Smallest group that can be a target (4 corners).
        max_points: Cap on the number of kept points; the extra spots are the
            top-most of the real group.
        edge_factor, min_edge: See :func:`cluster_spots`.
        areas: Optional ``(N,)`` core areas in pixels matching ``points``.
            When provided, obviously dim ghost groups are ignored before
            picking the lowest group, and tiny reflection speckles are dropped
            before the top-most real LEDs when applying ``max_points``.
        min_spot_area_ratio: When ``len(pool) > max_points`` and ``areas`` is
            given, spots smaller than this fraction of the median area of the
            largest five spots in ``pool`` are evicted before full-size spots.
        min_group_area_ratio: Candidate groups whose median spot area is below
            this fraction of the strongest group's median are discarded.

    Returns:
        A :class:`Selection`.  ``kept`` is empty if no group has at least
        ``min_group`` spots.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(points)
    if n == 0:
        return Selection(np.zeros(0, int), np.zeros(0, int), 0)
    area_arr: np.ndarray | None = None
    if areas is not None:
        area_arr = np.asarray(areas, dtype=float).reshape(-1)
        if len(area_arr) != n:
            raise ValueError(f"areas length ({len(area_arr)}) must match points ({n})")

    if remove_mirror:
        groups = cluster_spots(points, edge_factor, min_edge)
        candidates = [g for g in groups if len(g) >= min_group]
        if not candidates:
            return Selection(np.zeros(0, int), np.arange(n), len(groups))
        if area_arr is not None and len(candidates) > 1 and min_group_area_ratio > 0.0:
            medians = [float(np.median(area_arr[g])) for g in candidates]
            best_median = max(medians)
            if best_median > 0.0:
                strong_groups = [
                    g for g, m in zip(candidates, medians)
                    if m >= min_group_area_ratio * best_median
                ]
                if strong_groups:
                    candidates = strong_groups
        # The reflection sits above the real target: keep the lowest group.
        pool = max(candidates, key=lambda g: points[g, 1].mean())
        n_groups = len(groups)
    else:
        pool, n_groups = np.arange(n), 1

    if area_arr is not None and len(pool) > max_points and min_spot_area_ratio > 0.0:
        pool_areas = area_arr[pool]
        ref_area = float(np.median(np.sort(pool_areas)[-min(5, len(pool_areas)):]))
        if ref_area > 0.0:
            strong = pool[pool_areas >= min_spot_area_ratio * ref_area]
            if len(strong) >= max_points:
                pool = strong
            elif len(strong) > 0:
                weak = pool[pool_areas < min_spot_area_ratio * ref_area]
                weak_order = np.lexsort((points[weak, 1], area_arr[weak]))
                keep_weak = weak[weak_order[-(max_points - len(strong)):]]
                pool = np.concatenate([strong, keep_weak])

    order = pool[np.argsort(points[pool, 1], kind="stable")]  # top to bottom
    kept = order[-max_points:] if len(order) > max_points else order
    mirror = np.setdiff1d(np.arange(n), kept)
    return Selection(kept, mirror, n_groups)
