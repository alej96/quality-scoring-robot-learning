import tracemalloc
from pathlib import Path

import numpy as np

from demoqc.checks import Config, DatasetContext, evaluate
from demoqc.dataset import Dataset, Episode, load_dataset
from demoqc.dedupe import (
    _nearest_neighbor_distances,
    _pairs_within,
    _pairwise_mean_sq_l2,
    _unwrap_angular,
    find_duplicates,
    flag_duplicates,
)
from tests.conftest import FPS, EpisodeSpec, clean_specs


def _find(make_dataset, specs):
    ds = load_dataset(make_dataset(specs))
    cfg = Config()
    results = evaluate(ds, cfg)
    ctx = DatasetContext.build(ds, cfg)
    return results, find_duplicates(ds, results, ctx, cfg)


def test_clean_dataset_has_no_duplicates(make_dataset):
    _, groups = _find(make_dataset, clean_specs())
    assert groups == []


def test_episodes_with_no_action_or_state_are_not_exact_duplicates(make_dataset):
    # Found scoring a real Hub driving dataset whose action/state live under structured
    # per-key feature names demoqc doesn't read (see test_dataset.py's
    # test_structured_action_state_names_load_as_missing_with_a_warning): every episode's
    # ep.action and ep.state load as None, so _content_hash(ep) -- which only hashes the
    # arrays it finds -- produced the exact same (effectively empty) hash for every
    # episode, flagging nearly the whole dataset as "exact duplicates" of episode 0 despite
    # literally no content ever being compared. An episode with nothing to hash must never
    # be grouped with another just because both have nothing.
    ds = load_dataset(make_dataset(clean_specs(5), omit_action_state=True))
    cfg = Config()
    results = evaluate(ds, cfg)
    ctx = DatasetContext.build(ds, cfg)
    groups = find_duplicates(ds, results, ctx, cfg)

    assert groups == []


def test_exact_duplicate_detected(make_dataset):
    # a re-run upload appends a byte-identical copy of an existing episode
    specs = clean_specs()
    specs[9] = specs[2]
    _, groups = _find(make_dataset, specs)

    exact = [g for g in groups if g.kind == "exact"]
    assert len(exact) == 1
    assert set(exact[0].episodes) == {2, 9}
    assert exact[0].max_distance == 0.0


def test_near_duplicate_detected(make_dataset):
    # same demonstration (seed) repeated with a slightly different duration: same
    # trajectory shape, not byte-identical
    specs = clean_specs()
    specs[9] = EpisodeSpec(seed=2, seconds=specs[2].seconds + 0.1)
    _, groups = _find(make_dataset, specs)

    assert all(g.kind != "exact" for g in groups)
    near = [g for g in groups if g.kind == "near"]
    assert any(set(g.episodes) == {2, 9} for g in near)


def test_independent_episodes_are_not_near_duplicates(make_dataset):
    # distinct seeds (and so distinct trajectories) must never be grouped
    _, groups = _find(make_dataset, clean_specs(20))
    assert groups == []


def _angular_near_duplicate_dataset() -> Dataset:
    """A synthetic dataset with one action dim that's a radian angle wrapped to [-pi, pi]
    (like ``eef_rot_euler_z_rad``, see ``test_checks._angular_dataset``), plus a normal
    joint dim. Episodes 8 and 9 repeat the exact same demonstration -- identical joint
    motion, identical smooth reach-and-return angular sweep -- except episode 9's motion is
    shifted a few frames later in time than episode 8's, the kind of ordinary timing jitter
    between two takes of the same task: since the sweep crosses the +-pi wrap boundary once,
    that crossing now falls at a different frame too. Eight more episodes, each with their
    own distinct joint amplitude/frequency/phase (a genuinely different task motion) but the
    *same*, unshifted angular sweep, establish the dataset's own "how similar are unrelated
    episodes normally" baseline the near-duplicate threshold is relative to, without the
    angular dim itself contributing to their mutual distances at all.
    """
    n = 150  # 5s at FPS

    def ease(t: np.ndarray) -> np.ndarray:
        return (1 - np.cos(np.pi * t / (n - 1))) / 2  # 0 -> 1, monotonic, eased at both ends

    def angle_track(shift: int) -> np.ndarray:
        t = np.clip(np.arange(n) + shift, 0, n - 1)
        unwrapped = -2.0 + 6.3 * ease(t)  # a single smooth sweep that crosses +pi once
        return np.mod(unwrapped + np.pi, 2 * np.pi) - np.pi

    def episode(
        idx: int, angle_shift: int, joint_amp: float, joint_cycles: float, joint_phase: float
    ) -> Episode:
        t = np.arange(n)
        angle = angle_track(angle_shift)
        joint = joint_amp * ease(t) * np.sin(2 * np.pi * joint_cycles * t / n + joint_phase)
        action = np.stack([angle, joint], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    distractors = [
        episode(
            i,
            angle_shift=0,
            joint_amp=10.0 + 5.0 * i,
            joint_cycles=1.0 + 0.3 * i,
            joint_phase=0.5 * i,
        )
        for i in range(8)
    ]
    pair_a = episode(8, angle_shift=0, joint_amp=30.0, joint_cycles=1.0, joint_phase=0.0)
    pair_b = episode(9, angle_shift=4, joint_amp=30.0, joint_cycles=1.0, joint_phase=0.0)
    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*distractors, pair_a, pair_b],
    )


def test_near_duplicate_detected_despite_wrapped_angle_dim():
    # Found while auditing check_smoothness's wrap-crossing fix
    # (RoboCOIN/Agilex_Cobot_Magic_heat_burger, see ROADMAP.md's Log) for other checks that
    # read raw action values: find_duplicates resamples each episode's raw, unwrapped
    # trajectory with linear interpolation and compares the result with L2 distance, so a
    # wrapped-angle dim's ~2*pi crossing (ordinary, smooth wrist motion, not a real
    # difference) reads as a huge divergence whenever two demos of the same task happen to
    # cross the boundary a few frames apart -- large enough on its own to push a genuine
    # near-duplicate pair's distance above the dataset's own threshold.
    ds = _angular_near_duplicate_dataset()
    cfg = Config()
    results = evaluate(ds, cfg)
    ctx = DatasetContext.build(ds, cfg)
    assert ctx.angular_dims is not None and ctx.angular_dims[0]

    groups = find_duplicates(ds, results, ctx, cfg)

    near = [g for g in groups if g.kind == "near"]
    assert any(set(g.episodes) == {8, 9} for g in near), groups
    # the fix must not start flagging the dataset's genuinely unrelated episodes as a result
    assert all(set(g.episodes) == {8, 9} for g in groups), groups


def _gripper_near_duplicate_dataset() -> Dataset:
    """A synthetic dataset with one continuous joint dim plus a gripper dim: episodes 8
    and 9 share the *exact* same joint trajectory (the same demonstration) but differ in
    when/how often the gripper snaps -- a single grasp vs. a grasp, release and re-grasp,
    the kind of incidental retry that doesn't change the underlying motion at all. Eight
    distractor episodes, each with its own distinct joint amplitude/frequency/phase (a
    genuinely different task motion) plus a single, ordinary gripper snap, establish the
    dataset's own "how similar are unrelated episodes normally" baseline.
    """
    n = 150  # 5s at FPS

    def episode(idx: int, joint_amp: float, joint_freq: float, joint_phase: float, snaps):
        t = np.linspace(0, 1, n)
        joint = joint_amp * np.sin(2 * np.pi * joint_freq * t + joint_phase)
        gripper = np.zeros(n)
        state = 0.0
        for f in snaps:
            state = 1.0 - state
            gripper[f:] = state
        action = np.stack([joint, gripper], axis=1)
        frame_index = np.arange(n)
        return Episode(
            index=idx,
            timestamps=frame_index / FPS,
            frame_index=frame_index,
            action=action,
            state=action.copy(),
        )

    distractors = [episode(i, 10.0 + 1.0 * i, 3.0, 0.2 * i, [70 + i]) for i in range(8)]
    pair_a = episode(8, 5.0, 2.0, 0.0, [70])
    pair_b = episode(9, 5.0, 2.0, 0.0, [50, 90])  # same joint motion, different grasp timing
    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*distractors, pair_a, pair_b],
        action_names=["joint_0", "gripper"],
    )


def test_near_duplicate_detected_despite_gripper_regrip_timing():
    # A gripper's deliberate, near-instantaneous open/close snap is already excluded from
    # check_smoothness's jump/spike and LDLJ-jerk detection (see
    # test_smoothness_jerkier_than_peers_excludes_gripper_regrips in test_checks.py) because
    # its full-range swing dwarfs a continuous joint's own motion -- but find_duplicates
    # divided by the dataset's raw per-dim scale (ctx.action_scale) without reading that same
    # exclusion, so a gripper dim's contribution to the near-duplicate distance was never
    # suppressed. Here episodes 8 and 9 run the identical joint trajectory (the same demo)
    # and differ only in an incidental re-grip; without excluding the gripper dim, that
    # timing difference alone (distance 0.688) sits far above this dataset's own adaptive
    # near-duplicate threshold (0.035, from the tight, genuinely-unrelated distractor
    # cluster), so the pair goes undetected -- a false negative, not merely a noisier
    # distance. Fails without the fix (confirmed via `git stash` on just
    # `src/demoqc/dedupe.py`): `groups` comes back empty, missing the pair entirely.
    ds = _gripper_near_duplicate_dataset()
    cfg = Config()
    results = evaluate(ds, cfg)
    ctx = DatasetContext.build(ds, cfg)
    assert ctx.gripper_dims == [1]

    groups = find_duplicates(ds, results, ctx, cfg)

    near = [g for g in groups if g.kind == "near"]
    assert any(set(g.episodes) == {8, 9} for g in near), groups
    # the fix must not start flagging the dataset's genuinely unrelated episodes as a result
    assert all(set(g.episodes) == {8, 9} for g in groups), groups


def test_unwrap_angular_is_a_no_op_without_a_wrap_crossing():
    seg = np.array([[0.1, 5.0], [0.2, 5.1], [0.3, 4.9]])
    angular = np.array([True, False])
    np.testing.assert_allclose(_unwrap_angular(seg, angular), seg)
    np.testing.assert_allclose(_unwrap_angular(seg, None), seg)


def test_flag_duplicates_penalizes_all_but_the_kept_episode(make_dataset):
    specs = clean_specs()
    specs[9] = specs[2]
    results, groups = _find(make_dataset, specs)
    flag_duplicates(results, groups)

    by_idx = {r.episode_index: r for r in results}
    assert not any(f.check == "duplicate" for f in by_idx[2].flags)
    dup_flags = [f for f in by_idx[9].flags if f.check == "duplicate"]
    assert len(dup_flags) == 1
    assert dup_flags[0].severity == "error"
    assert by_idx[9].score < 60


def test_pairwise_mean_sq_l2_matches_brute_force():
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(8, 5))
    brute = np.sqrt(np.mean((mat[:, None, :] - mat[None, :, :]) ** 2, axis=2))
    np.testing.assert_allclose(_pairwise_mean_sq_l2(mat), brute, atol=1e-6)


def test_pairwise_mean_sq_l2_does_not_materialize_an_n_by_n_by_d_tensor():
    # The dataset's near-duplicate check resamples each episode to a few hundred values
    # (dedupe_resample_len * active action dims), so for a few hundred episodes the naive
    # broadcast `mat[:, None] - mat[None, :]` intermediate is tens to hundreds of MB larger
    # than the (n, n) distance matrix it computes -- and is what actually limited this
    # check's dataset size, not the (n, n) matrix itself. n=300, d=300 here makes that
    # intermediate ~206 MB; the Gram-matrix formulation should need only a few MB.
    rng = np.random.default_rng(0)
    mat = rng.normal(size=(300, 300))

    tracemalloc.start()
    try:
        _pairwise_mean_sq_l2(mat)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 20 * 1024 * 1024  # a naive broadcast would need ~206 MB here


def test_nearest_neighbor_distances_matches_full_matrix_min():
    # _nearest_neighbor_distances must agree with taking dist.min(axis=1) (self excluded)
    # on the full _pairwise_mean_sq_l2 matrix, whatever block size it's forced to use.
    rng = np.random.default_rng(1)
    mat = rng.normal(size=(37, 11))
    full = _pairwise_mean_sq_l2(mat)
    np.fill_diagonal(full, np.inf)
    expected = full.min(axis=1)

    for max_block_elems in (5, 50, 1_000_000):  # smaller than, around, and far above n*n
        got = _nearest_neighbor_distances(mat, max_block_elems=max_block_elems)
        np.testing.assert_allclose(got, expected, atol=1e-8)


def test_pairs_within_matches_full_matrix_threshold_scan():
    rng = np.random.default_rng(2)
    mat = rng.normal(size=(37, 11))
    full = _pairwise_mean_sq_l2(mat)
    threshold = float(np.median(full[np.triu_indices(len(mat), k=1)]))
    expected = {
        (i, j) for i in range(len(mat)) for j in range(i + 1, len(mat)) if full[i, j] <= threshold
    }

    for max_block_elems in (5, 50, 1_000_000):
        got = set(_pairs_within(mat, threshold, max_block_elems=max_block_elems))
        assert got == expected


def test_nearest_neighbor_distances_bounds_memory_below_full_n_by_n_matrix():
    # At n=2000 the full (n, n) distance matrix this replaced is 2000*2000*8 bytes = 32 MB;
    # a dataset large enough for this to matter (the scenario the roadmap's "chunked search
    # for datasets beyond what the (n, n) distance matrix itself can hold" follow-up is
    # about) makes that the actual memory ceiling, not the O(n*D) intermediate the
    # 2026-10-25 fix addressed. A tiny block cap here stands in for that scenario without
    # actually needing a huge n in the test.
    rng = np.random.default_rng(3)
    mat = rng.normal(size=(2000, 5))

    tracemalloc.start()
    try:
        _nearest_neighbor_distances(mat, max_block_elems=20_000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 4 * 1024 * 1024  # the full (n, n) matrix alone would be 32 MB
