"""Exact and near-duplicate episode detection.

Community uploads sometimes contain byte-identical episodes (a push re-run that
appended data instead of overwriting it) or near-identical ones (an operator repeats
the same demonstration back-to-back). Either wastes training compute and biases a
policy toward whatever got duplicated, so these are grouped for `demoqc dedupe` and
the `duplicates` section of `demoqc score` to flag.

Exact duplicates are found by hashing each episode's raw ``action``/``observation.state``
arrays. Near-duplicates resample each episode's trimmed, dataset-scaled action
trajectory to a fixed length and compare pairwise L2 distance against the dataset's own
nearest-neighbour distance distribution, so the threshold adapts to how similar episodes
of the same task normally are instead of using an absolute cutoff.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from demoqc.checks import ERROR, WARN, Config, DatasetContext, EpisodeResult, Flag
from demoqc.dataset import Dataset, Episode


@dataclass
class DuplicateGroup:
    episodes: list[int]
    kind: str  # "exact" or "near"
    max_distance: float  # largest pairwise normalized L2 distance within the group; 0 for exact


def _content_hash(ep: Episode) -> str:
    h = hashlib.sha1()
    for arr in (ep.action, ep.state):
        if arr is not None:
            h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _trimmed_action(ep: Episode, result: EpisodeResult) -> np.ndarray | None:
    if ep.action is None:
        return None
    start, end = result.trim if result.trim else (0, ep.length)
    seg = ep.action[start:end]
    if len(seg) < 2 or not np.isfinite(seg).all():
        # a corrupted (NaN/Inf) episode is already flagged by check_integrity; comparing
        # its trajectory would propagate NaN into np.interp (see _resample) and corrupt
        # that one row of the pairwise distance matrix rather than just excluding it
        return None
    return seg


def _unwrap_angular(seg: np.ndarray, angular: np.ndarray | None) -> np.ndarray:
    """Phase-unwrap a wrapped-angle action dim's raw values before they're scaled and
    resampled for near-duplicate comparison.

    A wrapped angle (e.g. ``eef_rot_euler_z_rad``, see ``checks._angular_action_dims``)
    jumps by ~2*pi on an ordinary frame that crosses the wrap boundary during otherwise
    continuous rotation. ``check_smoothness`` already corrects for this with a circular
    (shortest-path) frame-to-frame diff, but near-duplicate detection never diffs the
    trajectory -- it resamples raw *values* with linear interpolation (``_resample``) and
    then compares them directly with L2 distance -- so a wrap crossing still reads as a
    huge, real divergence there: two otherwise near-identical demos whose motion happens to
    cross the wrap boundary a few frames apart (ordinary timing jitter between takes of the
    same task) can differ by up to 2*pi at every resampled point near that crossing, which
    is large enough on its own to push a genuine near-duplicate pair's distance above the
    dataset's own threshold -- a false negative, not merely a noisier distance. Unwrapping
    first removes exactly that artifact (each episode independently, since only the
    trajectory's own shape matters for comparison) and is a no-op for every other dim and
    for an episode whose wrapped dim never actually crosses the boundary.
    """
    if angular is None or not angular.any():
        return seg
    seg = seg.copy()
    seg[:, angular] = np.unwrap(seg[:, angular], axis=0)
    return seg


def _resample(traj: np.ndarray, n: int) -> np.ndarray:
    """Linearly resample a (T, D) trajectory to n points along its normalized time axis."""
    x_old = np.linspace(0.0, 1.0, len(traj))
    x_new = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(x_new, x_old, traj[:, d]) for d in range(traj.shape[1])], axis=1)


def _pairwise_mean_sq_l2(mat: np.ndarray) -> np.ndarray:
    """Pairwise ``sqrt(mean squared difference))`` between rows of ``mat`` (n, D).

    Mathematically ``np.sqrt(np.mean((mat[:, None] - mat[None, :]) ** 2, axis=2))``, but
    never materializes that (n, n, D) intermediate: it is D times larger than the (n, n)
    result this function actually returns, and D (resample length times active action
    dims) is typically in the hundreds, so it is what actually limits how many episodes
    this check can handle in memory -- not the (n, n) distance matrix itself. Uses
    ``||a-b||^2 = ||a||^2 + ||b||^2 - 2*a.b``, computed with one BLAS matrix multiply, so
    peak memory is O(n^2 + n*D) instead of O(n^2*D).

    Only used on a single duplicate group's rows (always small): the full-dataset search
    in ``find_duplicates`` uses the row-blocked helpers below instead, which never hold the
    whole (n, n) matrix either.
    """
    sq_norms = np.sum(mat * mat, axis=1)
    gram = mat @ mat.T
    sq_dist = sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram
    np.maximum(sq_dist, 0.0, out=sq_dist)  # clip tiny negative values from float error
    return np.sqrt(sq_dist / mat.shape[1])


# Each row block computes a (block_rows, n) distance slab; capping its element count bounds
# peak memory to a small constant instead of growing with n^2. 2_000_000 float64 elements is
# 16 MB, negligible next to everything else `score`/`dedupe` already holds in memory.
_DEDUPE_MAX_BLOCK_ELEMS = 2_000_000


def _block_rows_for(n: int, max_block_elems: int) -> int:
    return max(1, min(n, max_block_elems // max(n, 1)))


def _row_block_distances(mat: np.ndarray, sq_norms: np.ndarray, start: int, end: int) -> np.ndarray:
    """Distances from rows ``[start, end)`` of ``mat`` to every row of ``mat``, via the same
    Gram-matrix identity ``_pairwise_mean_sq_l2`` uses, without ever forming the full (n, n)
    matrix -- only this (end - start, n) slab."""
    gram = mat[start:end] @ mat.T
    sq_dist = sq_norms[start:end, None] + sq_norms[None, :] - 2.0 * gram
    np.maximum(sq_dist, 0.0, out=sq_dist)
    return np.sqrt(sq_dist / mat.shape[1])


def _nearest_neighbor_distances(
    mat: np.ndarray, max_block_elems: int = _DEDUPE_MAX_BLOCK_ELEMS
) -> np.ndarray:
    """Per-row nearest-neighbour distance (excluding self), one row block at a time so peak
    memory is O(block_rows * n) instead of ``_pairwise_mean_sq_l2``'s O(n^2) -- the dedupe
    check's own follow-up: at a dataset size large enough for this tool's ``--episodes``
    support to matter, even the (n, n) *result* (not just the O(n^2*D) intermediate the
    2026-10-25 fix removed) no longer fits in memory."""
    n = len(mat)
    sq_norms = np.sum(mat * mat, axis=1)
    block_rows = _block_rows_for(n, max_block_elems)
    nn = np.empty(n)
    for start in range(0, n, block_rows):
        end = min(start + block_rows, n)
        dist = _row_block_distances(mat, sq_norms, start, end)
        local = np.arange(end - start)
        dist[local, start + local] = np.inf  # exclude self
        nn[start:end] = dist.min(axis=1)
    return nn


def _pairs_within(
    mat: np.ndarray, threshold: float, max_block_elems: int = _DEDUPE_MAX_BLOCK_ELEMS
) -> list[tuple[int, int]]:
    """``(i, j)`` row-index pairs with ``i < j`` and distance ``<= threshold``, same memory
    bound as ``_nearest_neighbor_distances``. Duplicate pairs are rare, so this is a small
    list even for a huge ``mat``."""
    n = len(mat)
    sq_norms = np.sum(mat * mat, axis=1)
    block_rows = _block_rows_for(n, max_block_elems)
    pairs: list[tuple[int, int]] = []
    for start in range(0, n, block_rows):
        end = min(start + block_rows, n)
        dist = _row_block_distances(mat, sq_norms, start, end)
        for local_i, i in enumerate(range(start, end)):
            hits = np.flatnonzero(dist[local_i, i + 1 :] <= threshold)
            pairs.extend((i, int(j) + i + 1) for j in hits)
    return pairs


class _UnionFind:
    def __init__(self, items: list[int]) -> None:
        self._parent = {i: i for i in items}

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self._parent[ra] = rb

    def groups(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i in self._parent:
            out.setdefault(self.find(i), []).append(i)
        return out


def find_duplicates(
    ds: Dataset, results: list[EpisodeResult], ctx: DatasetContext, cfg: Config
) -> list[DuplicateGroup]:
    by_hash: dict[str, list[int]] = {}
    for ep in ds.episodes:
        if ep.action is None and ep.state is None:
            # nothing was loaded for this episode (e.g. a dataset whose action/state live
            # under structured per-key names like "action.continuous"/"observation.state.vehicle"
            # instead of a single flat "action"/"observation.state" array demoqc reads) --
            # every such episode hashes identically to every other, which is an artifact of
            # having no data to compare, not evidence they're duplicates.
            continue
        by_hash.setdefault(_content_hash(ep), []).append(ep.index)
    exact_sets = {tuple(sorted(v)) for v in by_hash.values() if len(v) > 1}
    groups = [DuplicateGroup(list(members), "exact", 0.0) for members in exact_sets]
    already_exact = {idx for members in exact_sets for idx in members}

    if ctx.action_scale is None:
        return groups

    # Dims check_smoothness has already ruled out as carrying no usable motion signal
    # (``ctx.step_p99`` is NaN for a dim that's a gripper/velocity-command/unused-side dim,
    # a noise- or scale-dominated outlier, or one that simply never moves beyond its own
    # scale's noise floor) must be excluded here too, not just ``np.isfinite(ctx.action_scale)``
    # -- the far narrower "never varies at all, dataset-wide" test. Every such dim still gets
    # divided by its own (real but tiny or noise-dominated) scale below, which can inflate its
    # contribution to the resampled L2 distance out of proportion to how much it actually
    # reflects the demonstration's shape -- found on a real Hub dataset
    # (``inaas/dual_needle_psm2_wrist``): two of its 9 action dims are near-constant position
    # axes that ``check_smoothness`` already excludes (their own step is within noise of 0
    # once normalized by their equally tiny scale), yet including them here roughly doubled
    # every pairwise nearest-neighbour distance in the dataset (9.3-18.75 vs. 4.2-6.1 with
    # them excluded) -- diluting the genuine relative-similarity signal the near-duplicate
    # threshold depends on with a near-uniform noise floor. The same mechanism already fixed
    # for check_smoothness's LDLJ trajectory (excluding a gripper's deliberate snap so a
    # second, deliberate re-grip doesn't read as "jerkier") applies just as directly here: a
    # re-grip timing difference between two otherwise-identical demos must not make them read
    # as less similar than they are. ``np.isfinite(ctx.action_scale)`` is kept in the mask (not
    # just ``isfinite(ctx.step_p99)``) as a defensive belt-and-braces: every dim with a finite
    # ``step_p99`` already has a finite ``action_scale`` by construction, but intersecting both
    # guarantees ``seg / ctx.action_scale`` below is never divided by a NaN instead of relying
    # on that invariant holding for every exclusion path.
    usable_dims = np.isfinite(ctx.action_scale) & np.isfinite(ctx.step_p99)

    result_by_idx = {r.episode_index: r for r in results}
    indices: list[int] = []
    vectors: list[np.ndarray] = []
    for ep in ds.episodes:
        if ep.index in already_exact:
            continue  # already reported as an exact group; keep the near-duplicate matrix smaller
        seg = _trimmed_action(ep, result_by_idx[ep.index])
        if seg is None:
            continue
        seg = _unwrap_angular(seg, ctx.angular_dims)
        scaled = (seg / ctx.action_scale)[:, usable_dims]
        if scaled.shape[1] == 0:
            continue
        indices.append(ep.index)
        vectors.append(_resample(scaled, cfg.dedupe_resample_len).ravel())

    if len(indices) < 5:
        return groups

    mat = np.stack(vectors)
    nn = _nearest_neighbor_distances(mat)
    median = float(np.median(nn))
    mad = float(np.median(np.abs(nn - median))) * 1.4826
    if mad < 1e-9:
        mad = max(median * 0.1, 1e-6)
    threshold = max(0.0, median - cfg.dedupe_z * mad)

    uf = _UnionFind(indices)
    for i, j in _pairs_within(mat, threshold):
        uf.union(indices[i], indices[j])

    pos = {idx: i for i, idx in enumerate(indices)}
    for members in uf.groups().values():
        if len(members) < 2:
            continue
        rows = [pos[m] for m in members]
        # a duplicate group is always small, so the O(n^2) _pairwise_mean_sq_l2 here is on
        # the group's own rows only, never on the full (potentially huge) `mat`.
        sub = _pairwise_mean_sq_l2(mat[rows])
        max_d = float(sub[np.triu_indices(len(rows), k=1)].max())
        groups.append(DuplicateGroup(sorted(members), "near", round(max_d, 4)))

    return groups


def flag_duplicates(results: list[EpisodeResult], groups: list[DuplicateGroup]) -> None:
    """Flag every episode in a duplicate group except the lowest-indexed (kept) one."""
    by_idx = {r.episode_index: r for r in results}
    for g in groups:
        keep = min(g.episodes)
        for idx in g.episodes:
            if idx == keep:
                continue
            r = by_idx[idx]
            if g.kind == "exact":
                r.flags.append(Flag("duplicate", ERROR, f"exact duplicate of episode {keep}", 50.0))
            else:
                r.flags.append(
                    Flag(
                        "duplicate",
                        WARN,
                        f"near-duplicate of episode {keep} (distance {g.max_distance:.3f})",
                        25.0,
                    )
                )


def format_duplicates(groups: list[DuplicateGroup]) -> str:
    if not groups:
        return "no duplicate episodes found"
    exact = [g for g in groups if g.kind == "exact"]
    near = [g for g in groups if g.kind == "near"]
    lines = []
    if exact:
        lines.append(f"exact duplicates: {len(exact)} group(s)")
        for g in sorted(exact, key=lambda g: g.episodes[0]):
            lines.append(f"  episodes {g.episodes}")
    if near:
        lines.append(f"near duplicates: {len(near)} group(s)")
        for g in sorted(near, key=lambda g: g.episodes[0]):
            lines.append(f"  episodes {g.episodes}  max distance {g.max_distance:.3f}")
    return "\n".join(lines)
