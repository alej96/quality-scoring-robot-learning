import warnings
from pathlib import Path

import numpy as np
import pytest

from demoqc.checks import (
    Config,
    DatasetContext,
    _angular_action_dims,
    _angular_pair_axes,
    _half_quaternion_action_groups,
    _is_near_binary_numbered_joint_dim,
    _numbered_joint_last_dim_candidates,
    _quaternion_action_groups,
    evaluate,
)
from demoqc.dataset import Dataset, Episode, load_dataset
from tests.conftest import FPS, GRIPPER_DIM, EpisodeSpec, clean_specs


def _results(make_dataset, specs):
    return evaluate(load_dataset(make_dataset(specs)))


def _checks(result, min_penalty=0.0):
    return {f.check for f in result.flags if f.penalty > min_penalty}


def test_clean_dataset_scores_high(make_dataset):
    results = _results(make_dataset, clean_specs())
    for r in results:
        assert r.score >= 95, (r.episode_index, r.flags)
        assert not [f for f in r.flags if f.severity != "info"], r.flags


def test_idle_trim(make_dataset):
    specs = clean_specs()
    specs[3] = EpisodeSpec(seconds=10, lead_idle_s=2.0, trail_idle_s=1.5, seed=3)
    r = _results(make_dataset, specs)[3]

    assert "idle" in _checks(r)
    assert r.metrics["lead_idle_s"] == pytest.approx(2.0, abs=0.3)
    assert r.metrics["trail_idle_s"] == pytest.approx(1.5, abs=0.3)
    start, end = r.trim
    assert start == pytest.approx(int(1.75 * FPS), abs=10)
    assert end == pytest.approx(int((10 - 1.25) * FPS), abs=10)


def test_frozen_action_whole_dataset_flags_no_motion(make_dataset):
    # Found on a real Hub dataset (omkarmayekar555/robot-learning-tutorial-data): every
    # action dim was bit-identical for the whole episode (a broken teleop/recorder
    # session). DatasetContext.build's action_scale collapses to NaN for every dim when
    # nothing in the dataset ever varies, which made _speed() return NaN (a RuntimeWarning
    # on its own) for every frame; "NaN < idle_speed" is always False, so check_idle's
    # absolute "no motion detected" fallback silently never fired -- a completely dead
    # recording scored as if it were fully active, with no flag pointing at the real
    # defect (confirmed against the real dataset: mean score 90.0, only an unrelated weak
    # `sync` flag, nothing about the action never moving).
    # same seed for every episode: the dataset-wide action scale (DatasetContext.build)
    # is computed from *all* episodes' frames pooled together, so it only collapses to
    # NaN in every dim -- the exact real-dataset failure mode -- when nothing varies
    # across episodes either, not just within one.
    specs = [EpisodeSpec(seconds=5.0, frozen_action=True, seed=0) for _ in range(5)]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        results = _results(make_dataset, specs)
    for r in results:
        assert "idle" in _checks(r)
        assert any("no motion detected" in f.message for f in r.flags), r.flags


def test_very_short_frozen_episode_flags_no_motion(make_dataset):
    # Found on a real Hub dataset (lerobot/svla_so100_stacking): a 1-frame episode
    # (presumably an aborted recording cut off before any motion happened) scored 90.0
    # with only an unrelated "unusually short" `length` warning, while other episodes in
    # the same dataset with the exact same bit-identical (zero-motion) action but a few
    # more frames correctly scored 20.0 with `idle: no motion detected`. check_idle's old
    # unconditional `ep.length < 3: return` guard -- needed because the smoothed
    # lead/trail idle profile needs at least a couple of real transitions -- also skipped
    # its own absolute no-motion fallback, so the *shortest*, most obviously broken
    # episodes were the only ones it stayed silent on.
    specs = clean_specs()
    specs[1] = EpisodeSpec(seconds=1.5 / FPS, frozen_action=True, seed=1)  # 1 frame
    specs[3] = EpisodeSpec(seconds=2.5 / FPS, frozen_action=True, seed=3)  # 2 frames
    results = _results(make_dataset, specs)

    for i in (1, 3):
        assert "idle" in _checks(results[i]), (i, results[i].flags)
        assert any("no motion detected" in f.message for f in results[i].flags)
    assert all("idle" not in _checks(r) for i, r in enumerate(results) if i not in (1, 3))


def test_structured_action_state_feeds_real_checks(make_dataset):
    # Follow-up to the yaak-ai/L2D exact-duplicate fix (see ROADMAP.md's Log): that fix
    # only stopped the false "exact duplicate" flag by excluding action/state-less
    # episodes from hashing -- every other check still saw ep.action/ep.state as None for
    # any dataset whose meta/info.json has no literal action/observation.state feature,
    # since the real dataset stores it under structured per-key names instead. Now that
    # dataset.py reconstructs a flat action/state array from the numeric structured
    # sub-features (test_dataset.py), an ordinary check like `idle` should fire on a real
    # defect in a structured-feature dataset exactly as it would on a flat one.
    specs = clean_specs()
    specs[2] = EpisodeSpec(seconds=1.5 / FPS, frozen_action=True, seed=2)  # 1 frame, no motion
    ds = make_dataset(specs, structured_action_state=True)
    results = evaluate(load_dataset(ds))

    assert "idle" in _checks(results[2])
    assert any("no motion detected" in f.message for f in results[2].flags)
    assert all("idle" not in _checks(r) for i, r in enumerate(results) if i != 2)


def test_dropped_frames(make_dataset):
    specs = clean_specs()
    specs[5] = EpisodeSpec(drop_frames=list(range(100, 106)), seed=5)
    results = _results(make_dataset, specs)

    assert results[5].metrics["dropped_frames"] == 6
    assert "timing" in _checks(results[5])
    assert all("timing" not in _checks(r) for i, r in enumerate(results) if i != 5)


def test_single_frame_spike(make_dataset):
    specs = clean_specs()
    specs[2] = EpisodeSpec(spikes_at=[120], seed=2)
    results = _results(make_dataset, specs)

    assert results[2].metrics["spikes"] == 1
    assert "smoothness" in _checks(results[2])
    assert all(r.metrics["spikes"] == 0 for i, r in enumerate(results) if i != 2)


def _angular_dataset() -> Dataset:
    """A synthetic dataset with one action dim that's a radian angle wrapped to
    [-pi, pi] (like ``eef_rot_euler_z_rad``), plus a normal, unrelated joint dim.

    Built by hand (not via ``make_dataset``/``write_dataset``) because the shared
    ``make_episode`` fixture generates every dim at the same large, non-angular scale;
    testing the wrap fix needs one dim whose values are genuinely confined to [-pi, pi]
    across the whole dataset.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)

    def episode(idx: int, angle_step: float, jump_at: int | None = None) -> Episode:
        angle = np.mod(angle_step * t + np.pi, 2 * np.pi) - np.pi
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * idx
        action = np.stack([angle, joint], axis=1)
        if jump_at is not None:
            action[jump_at:, 1] += 40.0  # a real, unrelated abrupt jump, not wrapping
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    # bounded well short of +-pi: never wraps, same as any ordinary joint
    bounded = [episode(i, angle_step=0.02) for i in range(6)]
    wrap_ep = episode(6, angle_step=0.15)  # sweeps > 2 full turns -> several wrap crossings
    jump_ep = episode(7, angle_step=0.02, jump_at=45)  # a real defect, unrelated to wrapping
    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*bounded, wrap_ep, jump_ep],
    )


def test_smoothness_ignores_wrapped_angle_crossings():
    # Found on a real Hub dataset (RoboCOIN/Agilex_Cobot_Magic_heat_burger): its
    # eef_rot_euler_x/z_rad action dims are Euler angles wrapped to [-pi, pi], and every
    # episode's wrist rotation crosses that +-pi boundary at least once during otherwise
    # perfectly smooth motion. check_smoothness's plain np.diff saw each crossing as a
    # ~2*pi single-frame action -- tens of times the dataset's own step_p99 for that dim
    # -- so "abrupt action jump" fired on nearly every episode of a dataset with nothing
    # actually jerky in it (27/819 episodes in a sampled subset, mean score dragged down
    # to the 60s-70s on several of them).
    results = {r.episode_index: r for r in evaluate(_angular_dataset())}

    wrap_result = results[6]
    assert wrap_result.metrics["spikes"] == 0
    assert wrap_result.metrics["jumps"] == 0
    assert not [f for f in wrap_result.flags if f.check == "smoothness"], wrap_result.flags

    # the fix must not blind the check to a real, unrelated jump on a non-angular dim
    jump_result = results[7]
    assert jump_result.metrics["jumps"] > 0
    assert "smoothness" in _checks(jump_result)


def test_angular_action_dims_requires_reaching_both_wrap_boundaries():
    # dim 0 reaches close to both +pi and -pi (a real wrapped angle); dim 1 stays well
    # within the bound without ever approaching it (an ordinary joint that merely happens
    # to sit under pi); dim 2 exceeds the bound outright (clearly not a wrapped angle).
    allA = np.array(
        [
            [-3.14, 1.5, 4.0],
            [0.0, -1.5, -4.0],
            [3.14, 1.0, 0.0],
        ]
    )
    mask = _angular_action_dims(allA, Config())
    np.testing.assert_array_equal(mask, [True, False, False])


def _gimbal_lock_dataset() -> Dataset:
    """A synthetic dataset with two Euler-angle action dims (``..._x_rad``/``..._z_rad``,
    both wrapped to [-pi, pi]) that pair up under ``_angular_pair_axes``, plus a normal
    joint dim.

    Built by hand for the same reason as ``_angular_dataset``: it needs dims genuinely
    confined to [-pi, pi] and, here, a frame where both axes jump by the *same* amount
    (the gimbal-lock signature -- ``x - z`` barely moves even though each axis's own step
    is huge) versus a frame where only one axis jumps (a real, unrelated defect).
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    names = ["arm_rot_euler_x_rad", "arm_rot_euler_z_rad", "joint"]

    def episode(idx: int, x: np.ndarray, z: np.ndarray) -> Episode:
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * idx
        action = np.stack([x, z, joint], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    def wrap(angle_step: float, phase: float) -> np.ndarray:
        return np.mod(angle_step * t + phase + np.pi, 2 * np.pi) - np.pi

    # bounded well short of +-pi: ordinary slow motion, used to build a normal step_p99
    # baseline (x and z independent, not correlated)
    clean = [episode(i, wrap(0.02, 0.1 * i), wrap(0.017, -0.1 * i)) for i in range(6)]
    # each axis independently sweeps several full turns so the dataset-wide range reaches
    # both +pi and -pi for both dims (qualifying them as angular, like _angular_dataset)
    wrap_provider = episode(6, wrap(0.15, 0.0), wrap(0.13, 1.0))

    gimbal_x = np.full(n, 0.3)
    gimbal_z = np.full(n, -0.2)
    gimbal_x[45:] += 1.2  # both axes jump by the *same* amount at the same frame: a real
    gimbal_z[45:] += 1.2  # rotation would leave (x - z) almost unchanged, this doesn't
    gimbal_ep = episode(7, gimbal_x, gimbal_z)

    jump_x = np.full(n, 0.3)
    jump_z = np.full(n, -0.2)
    jump_x[45:] += 1.2  # only one axis jumps: a real, unrelated defect
    jump_ep = episode(8, jump_x, jump_z)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, wrap_provider, gimbal_ep, jump_ep],
        action_names=names,
    )


def test_smoothness_ignores_gimbal_lock_pair_cancellation():
    # Found on a real Hub dataset (RoboCOIN/Agilex_Cobot_Magic_place_towel_flat): its
    # eef_rot_euler_x/z_rad dims (already known to wrap, see the wrap-crossing fix above)
    # also swing by a large, precisely correlated amount whenever the episode's pitch axis
    # passes near its own gimbal-lock singularity, even though the end effector barely
    # moved -- check_smoothness's per-dim wrap-aware diff still saw each axis's own huge
    # swing as an "abrupt action jump", just as before the wrap fix, on nearly every
    # episode of two real datasets (RoboCOIN/Agilex_Cobot_Magic_heat_burger and
    # _place_towel_flat).
    results = {r.episode_index: r for r in evaluate(_gimbal_lock_dataset())}

    gimbal_result = results[7]
    assert gimbal_result.metrics["spikes"] == 0
    assert gimbal_result.metrics["jumps"] == 0
    assert not [f for f in gimbal_result.flags if f.check == "smoothness"], gimbal_result.flags

    # the fix must not blind the check to a real jump on just one of the paired dims
    jump_result = results[8]
    assert jump_result.metrics["jumps"] > 0
    assert "smoothness" in _checks(jump_result)


def test_angular_pair_axes_matches_roll_pitch_yaw_naming():
    # _AXIS_SUFFIX's "_x_rad"/"_z_rad" convention never matches a dotted roll/pitch/yaw
    # name, so a group named this way (the real dataset's own convention, see
    # _gimbal_lock_rpy_dataset below) must still pair up via the roll/pitch/yaw mapping.
    names = ["ee_pose.roll", "ee_pose.pitch", "ee_pose.yaw", "unrelated_yaw_only"]
    angular_dims = np.array([True, True, True, True])
    pairs = _angular_pair_axes(names, angular_dims)
    assert pairs == [(0, 2)]


def _gimbal_lock_rpy_dataset() -> Dataset:
    """Same shape as ``_gimbal_lock_dataset``, but named with the roll/pitch/yaw convention
    (``ee_pose.roll``/``ee_pose.yaw``) a real dataset beyond the existing validation set
    (``unitreerobotics/G1_WBT_Inspire_Plastic_Box_Parts``) actually uses, instead of
    ``_x_rad``/``_z_rad``.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    names = ["ee_pose.roll", "ee_pose.yaw", "joint"]

    def episode(idx: int, roll: np.ndarray, yaw: np.ndarray) -> Episode:
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * idx
        action = np.stack([roll, yaw, joint], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    def wrap(angle_step: float, phase: float) -> np.ndarray:
        return np.mod(angle_step * t + phase + np.pi, 2 * np.pi) - np.pi

    clean = [episode(i, wrap(0.02, 0.1 * i), wrap(0.017, -0.1 * i)) for i in range(6)]
    wrap_provider = episode(6, wrap(0.15, 0.0), wrap(0.13, 1.0))

    gimbal_roll = np.full(n, 0.3)
    gimbal_yaw = np.full(n, -0.2)
    gimbal_roll[45:] += 1.2  # pitch near its own +-pi/2 singularity: roll and yaw each swing
    gimbal_yaw[45:] += 1.2  # by the same amount, but roll - yaw barely moves -- no real motion
    gimbal_ep = episode(7, gimbal_roll, gimbal_yaw)

    jump_roll = np.full(n, 0.3)
    jump_yaw = np.full(n, -0.2)
    jump_roll[45:] += 1.2  # only one axis jumps: a real, unrelated defect
    jump_ep = episode(8, jump_roll, jump_yaw)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, wrap_provider, gimbal_ep, jump_ep],
        action_names=names,
    )


def test_smoothness_ignores_gimbal_lock_pair_cancellation_with_roll_pitch_yaw_names():
    # Found on a real Hub dataset beyond the existing validation set
    # (unitreerobotics/G1_WBT_Inspire_Plastic_Box_Parts, a Unitree G1 humanoid): its
    # right_ee_pose_gripper_torso.roll/.pitch/.yaw carries the exact gimbal-lock artifact
    # _angular_pair_axes already fixed for the "_x_rad"/"_z_rad" naming convention, just
    # under "roll"/"pitch"/"yaw" instead -- never matched by the old regex, so the
    # suppression never ran on these dims at all.
    results = {r.episode_index: r for r in evaluate(_gimbal_lock_rpy_dataset())}

    gimbal_result = results[7]
    assert gimbal_result.metrics["spikes"] == 0
    assert gimbal_result.metrics["jumps"] == 0
    assert not [f for f in gimbal_result.flags if f.check == "smoothness"], gimbal_result.flags

    # the fix must not blind the check to a real jump on just one of the paired dims
    jump_result = results[8]
    assert jump_result.metrics["jumps"] > 0
    assert "smoothness" in _checks(jump_result)


def _rotation_vector_dataset() -> Dataset:
    """A synthetic dataset with one action dim group that's an axis-angle rotation vector
    (``eef_rot_euler_x/y/z_rad``, misnamed like the real dataset this was found on) plus a
    normal, unrelated joint dim.

    Built by hand for the same reason as ``_gimbal_lock_dataset``: it needs a group whose
    combined norm genuinely reaches close to pi (so ``_rotation_vector_groups`` trusts it),
    with one episode where the vector's sign flips outright at that singularity -- the real
    dataset's failure mode -- without the underlying orientation actually changing.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    names = ["eef_rot_euler_x_rad", "eef_rot_euler_y_rad", "eef_rot_euler_z_rad", "joint"]
    axis = np.array([0.3, 0.6, 0.7])
    axis = axis / np.linalg.norm(axis)

    def episode(idx: int, v: np.ndarray, jump_at: int | None = None) -> Episode:
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * idx
        if jump_at is not None:
            joint = joint.copy()
            joint[jump_at:] += 40.0  # a real, unrelated abrupt jump, not a sign flip
        action = np.concatenate([v, joint[:, None]], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    # small, continuous rotation well short of the pi singularity: a normal step_p99
    # baseline, never itself near the ambiguity this fix guards against
    clean = [
        episode(i, axis * (0.4 * np.sin(2 * np.pi * t / n) + 0.01 * i)[:, None]) for i in range(6)
    ]

    # held just under +pi*axis, then flips to just under -pi*axis mid-episode: the exact
    # same orientation (rotation by ~pi about axis == rotation by ~pi about -axis),
    # represented discontinuously
    flip_v = np.tile(axis * (np.pi - 0.05), (n, 1))
    flip_v[45:] = -axis * (np.pi - 0.03)
    flip_ep = episode(6, flip_v)

    # a real, unrelated jump on the joint dim only, at the same frame -- must still flag
    jump_v = np.tile(axis * (np.pi - 0.05), (n, 1))
    jump_ep = episode(7, jump_v, jump_at=45)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, flip_ep, jump_ep],
        action_names=names,
    )


def test_smoothness_ignores_rotation_vector_sign_flip():
    # Found on a real Hub dataset (RoboCOIN/AI2_Alphabot_2_sort_garbage_bag_and_box): despite
    # being named "..._rot_euler_x/y/z_rad", these 3 action dims are actually an axis-angle
    # rotation vector, and 6/20 episodes carried a `smoothness` "abrupt action jump(s)" flag
    # whenever the vector's magnitude passed through pi and its sign flipped outright, even
    # though the robot's real orientation barely changed (confirmed directly: converting both
    # vectors to a rotation matrix agrees to within 0.013).
    results = {r.episode_index: r for r in evaluate(_rotation_vector_dataset())}

    flip_result = results[6]
    assert flip_result.metrics["spikes"] == 0
    assert flip_result.metrics["jumps"] == 0
    assert not [f for f in flip_result.flags if f.check == "smoothness"], flip_result.flags

    # the fix must not blind the check to a real jump on an unrelated dim
    jump_result = results[7]
    assert jump_result.metrics["jumps"] > 0
    assert "smoothness" in _checks(jump_result)


def _quaternion_dataset() -> Dataset:
    """A synthetic dataset with one action dim group that's a unit quaternion
    (``ee_rot.qw/qx/qy/qz``, a smoothly rotating end-effector orientation) plus a normal,
    unrelated joint dim.

    Built by hand for the same reason as ``_angular_dataset``: it needs dims that are
    genuinely a unit quaternion (sum-of-squares exactly 1 every frame), with one episode
    where the representation's sign flips outright between two frames (dot product -1,
    the real dataset's failure mode) without the underlying orientation actually changing.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    names = ["ee_rot.qw", "ee_rot.qx", "ee_rot.qy", "ee_rot.qz", "joint"]
    axis = np.array([0.3, 0.6, 0.7])
    axis = axis / np.linalg.norm(axis)

    def quat(theta: np.ndarray) -> np.ndarray:
        half = theta / 2
        return np.stack(
            [np.cos(half), *(a * np.sin(half) for a in axis)],
            axis=1,
        )

    def episode(idx: int, theta: np.ndarray, jump_at: int | None = None) -> Episode:
        q = quat(theta)
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * idx
        if jump_at is not None:
            joint = joint.copy()
            joint[jump_at:] += 40.0  # a real, unrelated abrupt jump, not a sign flip
        action = np.concatenate([q, joint[:, None]], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    # small, continuous rotation step every frame: a normal dataset-wide step_p99 baseline
    clean = [episode(i, 0.01 * (t + i)) for i in range(6)]

    # the same smooth rotation as a clean episode, but the sign is flipped outright
    # starting mid-episode -- the exact same orientation, represented differently
    flip_theta = 0.01 * t
    flip_q = quat(flip_theta)
    flip_q[45:] *= -1.0
    flip_joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * 6
    flip_action = np.concatenate([flip_q, flip_joint[:, None]], axis=1)
    flip_ep = Episode(
        index=6, timestamps=t / FPS, frame_index=t, action=flip_action, state=flip_action.copy()
    )

    jump_ep = episode(7, 0.01 * t, jump_at=45)  # a real defect, unrelated to the quaternion
    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, flip_ep, jump_ep],
        action_names=names,
    )


def test_smoothness_ignores_quaternion_sign_flip():
    # Found on a real Hub dataset (adityx23/icl-dataset, a bimanual arm teleoperated via
    # end-effector pose): two episodes had a frame where the right_ee.qw/qx/qy/qz action
    # dims all flipped sign at once (confirmed directly: the dot product of the two
    # frames' quaternions is exactly -1.0), which check_smoothness's plain per-dim diff
    # read as 4 dims all jumping by up to their full range in one frame -- a "smoothness"
    # flag with no real defect, since a unit quaternion and its negation represent the
    # exact same orientation.
    results = {r.episode_index: r for r in evaluate(_quaternion_dataset())}

    flip_result = results[6]
    assert flip_result.metrics["spikes"] == 0
    assert flip_result.metrics["jumps"] == 0
    assert not [f for f in flip_result.flags if f.check == "smoothness"], flip_result.flags

    # the fix must not blind the check to a real, unrelated jump on a non-quaternion dim
    jump_result = results[7]
    assert jump_result.metrics["jumps"] > 0
    assert "smoothness" in _checks(jump_result)


def test_quaternion_action_groups_requires_unit_norm():
    # 4 dims whose sum-of-squares is always 1 (a real quaternion) are detected; 4 more
    # dims that happen to be named the same way but whose sum-of-squares is nowhere near 1
    # are a naming coincidence, not a real quaternion, and must be rejected.
    theta = np.linspace(0, 2 * np.pi, 12)
    real = np.stack([np.cos(theta / 2), np.sin(theta / 2), np.zeros(12), np.zeros(12)], axis=1)
    fake = 2.0 * real  # sum-of-squares is always 4, not 1
    allA = np.concatenate([real, fake], axis=1)
    names = [
        "real.qw",
        "real.qx",
        "real.qy",
        "real.qz",
        "fake.qw",
        "fake.qx",
        "fake.qy",
        "fake.qz",
    ]
    groups = _quaternion_action_groups(names, allA, Config())
    assert groups == [(0, 1, 2, 3)]


def _half_quaternion_dataset() -> Dataset:
    """A synthetic dataset with a *half* unit quaternion action dim pair
    (``base_orient_quat_w``/``base_orient_quat_z``, a wheeled base's yaw) plus a normal,
    unrelated joint dim.

    Found on a real Hub dataset (``RoboCOIN/Galbot_G1_load_floor_trash_3``, a wheeled-base
    humanoid): ``w = cos(theta/2)`` barely moves for a modest turn (its derivative vanishes
    near ``theta=0``), so its own dataset-wide IQR-based scale is tiny; diffing ``w`` (and
    ``z``) directly and normalising by that tiny scale read an ordinary, smooth, modest base
    turn as an "abrupt action jump" on nearly half the dataset's episodes. Built by hand for
    the same reason as ``_quaternion_dataset``: it needs dims that are genuinely a (half)
    unit quaternion (``w**2 + z**2`` exactly 1 every frame), with many clean episodes
    establishing a baseline of only tiny jitter (the base mostly not turning, as in the real
    dataset) plus one episode with a modest, perfectly smooth turn and one with a real,
    abrupt discontinuity.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    n_clean = 60
    names = ["joint", "base_orient_quat_w", "base_orient_quat_z"]

    def quat_wz(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        half = theta / 2
        return np.cos(half), np.sin(half)

    def episode(idx: int, theta: np.ndarray) -> Episode:
        w, z = quat_wz(theta)
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * idx
        action = np.stack([joint, w, z], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    def smooth_bump(mag: float, start: int, width: int) -> np.ndarray:
        bump = np.zeros(n)
        ramp = mag * 0.5 * (1 - np.cos(np.pi * np.arange(width) / (width - 1)))
        bump[start : start + width] = ramp
        bump[start + width :] = mag
        return bump

    # tiny dataset-wide jitter: the base holds still (within a fraction of a degree) for
    # virtually every clean episode, same as the real dataset
    clean = [episode(i, 0.01 * np.sin(2 * np.pi * t / 30 + 0.1 * i)) for i in range(n_clean)]

    # one genuine, smooth, modest turn (~6 degrees) -- real motion, not a glitch, and far
    # smaller than the dataset's own observed max on the real robot
    turn_ep = episode(n_clean, smooth_bump(0.1, 25, 25))

    # one real, abrupt discontinuity (unrelated to the smooth-turn representation issue)
    jerky_theta = np.zeros(n)
    jerky_theta[45:] = 1.5
    jerky_ep = episode(n_clean + 1, jerky_theta)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, turn_ep, jerky_ep],
        action_names=names,
    )


def test_smoothness_ignores_ordinary_half_quaternion_turn():
    results = {r.episode_index: r for r in evaluate(_half_quaternion_dataset())}

    turn_result = results[60]
    assert turn_result.metrics["spikes"] == 0
    assert turn_result.metrics["jumps"] == 0
    assert not [f for f in turn_result.flags if f.check == "smoothness"], turn_result.flags

    # the fix must not blind the check to a real, unrelated abrupt discontinuity
    jerky_result = results[61]
    assert jerky_result.metrics["jumps"] > 0
    assert "smoothness" in _checks(jerky_result)

    # every clean episode (tiny jitter only) stays silent
    for i in range(60):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)


def test_half_quaternion_action_groups_requires_unit_norm():
    # a w/z pair whose sum-of-squares is always 1 (a real half-quaternion) is detected; a
    # same-named pair whose sum-of-squares is nowhere near 1 is a naming coincidence, not
    # a real one, and must be rejected. A 4-member group (a full quaternion) must not also
    # be picked up here -- that's _quaternion_action_groups' job.
    theta = np.linspace(0, 2 * np.pi, 12)
    real = np.stack([np.cos(theta / 2), np.sin(theta / 2)], axis=1)
    fake = 2.0 * real  # sum-of-squares is always 4, not 1
    full = np.stack([np.cos(theta / 2), np.sin(theta / 2), np.zeros(12), np.zeros(12)], axis=1)
    allA = np.concatenate([real, fake, full], axis=1)
    names = [
        "base.quat_w",
        "base.quat_z",
        "fake.quat_w",
        "fake.quat_z",
        "full.qw",
        "full.qx",
        "full.qy",
        "full.qz",
    ]
    groups = _half_quaternion_action_groups(names, allA, Config())
    assert groups == [(0, 1)]


def _sustained_ramp_dataset() -> Dataset:
    """A synthetic dataset with one action dim that sits nearly still almost the whole
    time (like a dexterous-hand finger joint that only moves to grasp) plus a normal,
    unrelated joint dim.

    Built by hand (not via ``make_dataset``/``write_dataset``) for the same reason as
    ``_angular_dataset``: it needs a dim whose dataset-wide step is tiny almost everywhere,
    with many clean episodes to dilute the handful of large steps below the 99th
    percentile used as the check's own baseline.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    n_clean = 120

    def episode(idx: int, still_dim: np.ndarray) -> Episode:
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * (idx % 10)
        action = np.stack([joint, still_dim], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    def baseline(idx: int) -> np.ndarray:
        return 0.2 + 0.01 * np.sin(2 * np.pi * t / 13 + idx)  # tiny dataset-wide jitter

    clean = [episode(i, baseline(i)) for i in range(n_clean)]

    # one smooth, monotonic, continuous ramp (a fast but perfectly smooth grasp closing),
    # held at its new position afterwards -- never reverses, never jumps again
    ramp = baseline(n_clean).copy()
    ramp[40:61] = np.linspace(ramp[40], 0.9, 21)
    ramp[61:] = 0.9
    ramp_ep = episode(n_clean, ramp)

    # two genuinely separate single-frame discontinuities, far apart in time
    two_jumps = baseline(n_clean + 1).copy()
    two_jumps[30:] += 0.5
    two_jumps[70:] += 0.5
    jump_ep = episode(n_clean + 1, two_jumps)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, ramp_ep, jump_ep],
    )


def test_smoothness_counts_a_sustained_ramp_as_one_jump():
    # Found on a real Hub dataset (zekaiwang/trex_dataset, a dual-arm dexterous-hand
    # dataset): its finger-joint targets sit still almost the whole episode, so
    # step_p99 for those dims is tiny; a single smooth, monotonic grasp-closing motion
    # spanning ~20 frames was reported as "20 abrupt action jump(s)" (big.any(axis=1).sum()
    # counts every frame the ramp spans), even though none of those per-frame steps is
    # actually discontinuous -- it's one continuous fast motion. 19/50 episodes carried
    # this inflated flag, each capped at the check's max 20-point penalty.
    results = {r.episode_index: r for r in evaluate(_sustained_ramp_dataset())}

    ramp_result = results[120]
    assert ramp_result.metrics["spikes"] == 0
    assert ramp_result.metrics["jumps"] == 1
    assert ramp_result.metrics["jumps"] < 20  # pre-fix: one flag per frame the ramp spans

    # the fix must not merge two genuinely separate discontinuities into one
    jump_result = results[121]
    assert jump_result.metrics["jumps"] == 2

    # every clean episode (dim at dataset-wide baseline jitter only) stays silent
    for i in range(120):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)


def _noisy_sustained_ramp_dataset() -> Dataset:
    """Like ``_sustained_ramp_dataset``'s ramp episode, but the ramp's per-frame step
    alternates between just-above and just-below the spike threshold instead of exceeding
    it on every single frame.

    Found on a real Hub dataset (``RoboCOIN/Galbot_G1_load_floor_trash_3``, a wheeled-base
    humanoid): its base orientation is logged as a quaternion z/w pair, and ``w`` sits
    within 0.045 of 1.0 for virtually the whole dataset (the robot rarely rotates its
    base), so its own step_p99 baseline is tiny. A genuine, continuous, smooth base
    rotation then produces a long run of frames whose step ratio exceeds
    ``spike_factor * step_p99`` -- but ordinary frame-to-frame measurement noise, not a
    perfectly uniform step size, drops some of those frames back under the threshold
    mid-turn, so the already-fixed sustained-ramp collapsing (only literally consecutive
    big frames merge into one run) still split one continuous rotation into 3-17 separate
    "jumps" per episode instead of the one real event it is.
    """
    n = 90
    t = np.arange(n)
    n_clean = 120

    def episode(idx: int, still_dim: np.ndarray) -> Episode:
        joint = 5.0 * np.sin(2 * np.pi * t / n) + 0.01 * (idx % 10)
        action = np.stack([joint, still_dim], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    def baseline(idx: int) -> np.ndarray:
        return 0.2 + 0.01 * np.sin(2 * np.pi * t / 13 + idx)

    clean = [episode(i, baseline(i)) for i in range(n_clean)]

    # one continuous, monotonic rotation whose per-frame step alternates big/small (net
    # +0.8 over 20 frames), held afterwards -- never reverses direction
    noisy_ramp = baseline(n_clean).copy()
    deltas = np.tile([0.08, 0.002], 10)
    noisy_ramp[40:60] = noisy_ramp[39] + np.cumsum(deltas)
    noisy_ramp[60:] = noisy_ramp[59]
    ramp_ep = episode(n_clean, noisy_ramp)

    # two genuinely separate single-frame discontinuities, far apart in time -- must stay
    # two jumps, not get bridged into one just because they're both "big"
    two_jumps = baseline(n_clean + 1).copy()
    two_jumps[30:] += 0.5
    two_jumps[70:] += 0.5
    jump_ep = episode(n_clean + 1, two_jumps)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, ramp_ep, jump_ep],
    )


def test_smoothness_bridges_short_gaps_in_a_sustained_ramp():
    results = {r.episode_index: r for r in evaluate(_noisy_sustained_ramp_dataset())}

    ramp_result = results[120]
    assert ramp_result.metrics["spikes"] == 0
    assert ramp_result.metrics["jumps"] == 1  # pre-fix: 10, one per contiguous sub-run

    # the fix must not merge two genuinely separate discontinuities into one
    jump_result = results[121]
    assert jump_result.metrics["jumps"] == 2

    # every clean episode (dim at dataset-wide baseline jitter only) stays silent
    for i in range(120):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)


def _scripted_start_transient_dataset() -> Dataset:
    """A synthetic dataset with two normal, actively-moving action dims where one of them
    also gets an identical, large excess step in its first two frames of literally every
    episode -- a scripted/simulated controller resetting to the same fixed pose before
    each recording and snapping to the task's actual start pose, not an individual demo's
    jerky start.

    Found on real Hub datasets (``lerobot/aloha_sim_insertion_scripted``,
    ``lerobot/aloha_sim_transfer_cube_scripted``): 15/15 episodes of each carried an
    identical "1 abrupt action jump(s)" `smoothness` flag (mean score 91.4 and 95.0),
    always at step-index 0-2 of the episode, on the bimanual arms' shoulder/wrist joints --
    confirmed directly that the flagged steps are nearly byte-identical across every
    episode (e.g. ``left_shoulder``'s first three steps: -0.362, -0.481/-0.482,
    -0.272..-0.275 on all 15 episodes). The matching "_human" (teleoperated) release of the
    same two tasks has no such pattern and scores cleanly, confirming this is specific to a
    scripted/replayed episode's deterministic reset, not an inherent property of the task.

    300 frames/episode (not the usual 90) keeps the jump's own 2 frames well under 1% of
    the dataset's total steps, so the dataset-wide 99th-percentile step used as the
    spike/jump threshold reflects only ordinary motion, not the jump itself (see
    ``_exclude_gripper_dims`` for the same concern on a sparser, name-matched case).
    """
    n = 300
    t = np.arange(n)
    n_clean = 20

    def active_dims(idx: int) -> np.ndarray:
        d0 = 5.0 * np.sin(2 * np.pi * t / n + 0.05 * idx)
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        return np.stack([d0, d1], axis=1)

    def with_start_jump(act: np.ndarray) -> np.ndarray:
        act = act.copy()
        act[0, 1] -= 4.0
        act[1, 1] -= 2.0
        return act

    def episode(idx: int, act: np.ndarray) -> Episode:
        return Episode(index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy())

    clean = [episode(i, with_start_jump(active_dims(i))) for i in range(n_clean)]

    # the same start transient, plus a genuine, unrelated jump well after the episode has
    # settled into its own task -- must still be caught
    extra = with_start_jump(active_dims(n_clean))
    extra[150:, 1] += 3.0
    extra_ep = episode(n_clean, extra)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, extra_ep],
    )


def test_smoothness_ignores_a_dataset_wide_scripted_start_transient():
    results = {r.episode_index: r for r in evaluate(_scripted_start_transient_dataset())}

    for i in range(20):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)

    # a genuine jump well after the episode has settled is still flagged
    extra_result = results[20]
    assert extra_result.metrics["jumps"] == 1


def _partial_start_transient_dataset() -> Dataset:
    """Same early jump as ``_scripted_start_transient_dataset``, but on only half the
    dataset's episodes -- well under ``start_transient_min_frac`` -- so it must not be
    treated as a dataset-wide scripted-reset transient. A real teleop dataset where a
    recording genuinely starts mid-motion on just some episodes must still flag those.
    """
    n = 300
    t = np.arange(n)
    n_total = 20

    def active_dims(idx: int) -> np.ndarray:
        d0 = 5.0 * np.sin(2 * np.pi * t / n + 0.05 * idx)
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        return np.stack([d0, d1], axis=1)

    def episode(idx: int, act: np.ndarray) -> Episode:
        return Episode(index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy())

    episodes = []
    for i in range(n_total):
        act = active_dims(i)
        if i % 2 == 0:
            act = act.copy()
            act[0, 1] -= 4.0
            act[1, 1] -= 2.0
        episodes.append(episode(i, act))

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=episodes,
    )


def test_smoothness_keeps_an_inconsistent_start_jump_flagged():
    results = {r.episode_index: r for r in evaluate(_partial_start_transient_dataset())}

    # only half the episodes have the early jump -- well under start_transient_min_frac --
    # so each one that has it must still be flagged
    for i in range(0, 20, 2):
        assert results[i].metrics["jumps"] == 1, (i, results[i].metrics)
    for i in range(1, 20, 2):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)


def _scripted_mid_episode_release_dataset() -> Dataset:
    """A synthetic dataset with a dim held at an identical, dataset-wide shared value for
    the first 50 frames of literally every episode, then released into ordinary motion --
    but with a *per-episode-varying* release magnitude, only some of which happens to be
    large enough to cross the dataset's own spike threshold.

    Found on a real Hub dataset (``lerobot/metaworld_mt50``, a MuJoCo MetaWorld benchmark
    recorded from a scripted multi-phase policy): scoring the first 20 episodes (all the
    same task) with ``--max-episodes 20`` carried a `smoothness` "1 abrupt action jump(s)"
    flag on 6/20 episodes (mean score 96.0) -- every one of the 20 episodes has a byte-
    identical action trajectory through step-index 46 (not just a frozen hold, the whole
    scripted reach), then jumps to the task's actual randomised target, but only 6/20
    episodes' jump happened to be large enough to exceed ``spike_factor * step_p99``. The
    existing ``_dataset_wide_start_transient_dims`` check requires ``min_frac`` of episodes
    to have a *big* step at that position, which this dataset falls well short of (30%),
    even though literally all 20 share the identical lead-in and release position.

    Mirrors ``_scripted_start_transient_dataset``'s normal, idx-phase-shifted sine for the
    second (unaffected) dim and for the affected dim's motion after the release, so the
    dataset's own ``step_p99`` reflects ordinary continuous motion, not the one-off release
    step; 300 frames/episode keeps that one step well under 1% of the dataset's total
    steps.
    """
    n = 300
    t = np.arange(n)
    n_clean = 20
    # 6/20 (30%) get a release large enough to cross the spike threshold on their own --
    # the exact fraction found on the real dataset -- the rest get a small one that never
    # would, even without this fix.
    big_release_idx = {0, 5, 12, 13, 16, 18}

    def active_dims(idx: int, release: float) -> np.ndarray:
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        d0 = np.zeros(n)
        tail = t >= 50
        d0[tail] = release + 3.0 * np.sin(2 * np.pi * 0.9 * (t[tail] - 50) / n + 0.05 * idx)
        return np.stack([d0, d1], axis=1)

    def episode(idx: int, act: np.ndarray) -> Episode:
        return Episode(index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy())

    clean = [
        episode(i, active_dims(i, 6.0 if i in big_release_idx else 0.05)) for i in range(n_clean)
    ]

    # the same shared lead-in and release position, plus a genuine, unrelated jump well
    # after the episode has settled into its own motion -- must still be caught
    extra = active_dims(n_clean, 6.0)
    extra[150:, 1] += 3.0
    extra_ep = episode(n_clean, extra)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, extra_ep],
    )


def test_smoothness_ignores_a_scripted_mid_episode_release_of_varying_magnitude():
    results = {r.episode_index: r for r in evaluate(_scripted_mid_episode_release_dataset())}

    for i in range(20):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)

    # a genuine jump well after the episode has settled is still flagged
    assert results[20].metrics["jumps"] == 1


def _redundant_pose_start_glitch_dataset() -> Dataset:
    """A synthetic dataset with several redundant "pose" dims (the same underlying motion
    reported more than once, e.g. a joint angle plus its forward-kinematics-derived
    end-effector/camera pose) where frame 0 of most episodes is a stale, not-yet-converged
    sample -- producing a huge frame-0-to-frame-1 step, but on a *different* one of the
    redundant dims each time, never the same dim twice in a row.

    Found on a real Hub dataset (``unitreerobotics/G1_WBT_Inspire_Sort_Fruit``, a bimanual
    whole-body-tracking humanoid whose 78-dim action space reports the same few physical
    joints again as derived end-effector/torso/camera poses in two reference frames): 10/15
    episodes carried a `smoothness` "1 abrupt action jump(s)" flag, always at step-index 0,
    but on an essentially random subset of the redundant pose dims each time (confirmed
    directly: dims 34/46/70 on one episode, dims 37/47/61/71 on another, no two episodes
    sharing the same flagged set). Frame 0's own raw value is an outlier relative to the
    rest of that same episode (e.g. one dim's frame-1 value clusters 0.13-0.21 across every
    episode, while its frame-0 value ranges -0.10 to 0.49) -- consistent with the state
    estimator/forward-kinematics pipeline behind these derived poses not having converged
    at the very first logged sample. Because *which* dim gets hit varies every episode, no
    single dim ever reaches ``_dataset_wide_start_transient_dims``'s own ``min_frac`` (0.9)
    on its own, even though virtually every episode shows this same single-frame glitch
    somewhere.
    """
    n = 300
    t = np.arange(n)
    n_total = 20
    rng = np.random.default_rng(0)

    def active_dims(idx: int) -> np.ndarray:
        d0 = 5.0 * np.sin(2 * np.pi * t / n + 0.05 * idx)
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        d2 = 3.0 * np.sin(2 * np.pi * 0.8 * t / n + 1.1 + 0.05 * idx)
        d3 = 3.5 * np.sin(2 * np.pi * 1.1 * t / n + 1.9 + 0.05 * idx)
        return np.stack([d0, d1, d2, d3], axis=1)

    def episode(idx: int, act: np.ndarray) -> Episode:
        return Episode(index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy())

    # 15/20 (75%) episodes get a start-frame glitch, rotating which of the 3 redundant
    # dims (1, 2, 3) it lands on -- each one individually hit on only 5/20 (25%) episodes,
    # well under the per-dim dataset-wide min_frac.
    glitch_idx = [i for i in range(n_total) if i % 4 != 0]
    glitch_dims = [1 + (i % 3) for i in range(n_total)]

    # a genuine jump well after the episode has settled -- must still be caught, whether
    # or not that episode also happens to have the start-frame glitch
    episodes = []
    for i in range(n_total):
        act = active_dims(i).copy()
        if i in glitch_idx:
            act[0, glitch_dims[i]] += rng.choice([-1, 1]) * 6.0
        if i == n_total - 1:
            act[150:, 1] += 3.0
        episodes.append(episode(i, act))

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=episodes,
    )


def test_smoothness_ignores_a_start_frame_glitch_that_lands_on_a_different_dim_each_time():
    results = {r.episode_index: r for r in evaluate(_redundant_pose_start_glitch_dataset())}

    for i in range(19):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)

    # a genuine jump well after the episode has settled is still flagged
    assert results[19].metrics["jumps"] == 1


def _start_frame_reversal_glitch_dataset() -> Dataset:
    """Same dataset-wide start-of-episode glitch as ``_redundant_pose_start_glitch_dataset``,
    but the corrupted sample lands on raw frame 1 (not frame 0) and reverts by raw frame 2 --
    a reversal spanning step-index 0 and step-index 1 on the same dim, rather than a one-
    sided jump at step-index 0 alone.

    Found on a real Hub dataset (``unitreerobotics/G1_WBT_Inspire_Push_Wheelchair``, a
    wheeled-base humanoid): ``base_command.vx`` sits in its ordinary <3 range for the whole
    episode except for exactly one frame near the very start (raw frame 1), where it spikes
    to -78 to -112 and then reverts to normal by raw frame 2 -- on 8/15 episodes. The
    existing ``_dataset_wide_start_frame_glitch`` suppression clears ``big[0, :]`` (step-
    index 0, the frame-0-to-1 transition) unconditionally once enough episodes show a big
    step there, which is exactly what this reversal's first half is -- but its second half
    (step-index 1, the frame-1-to-2 transition back to normal) is a separate, equally big,
    opposite-signed step that's left untouched, and with its reversal partner (step-index 0)
    now cleared, the reversal/spike detection below no longer sees it as a pair. It
    surfaces instead as a brand-new "abrupt action jump" on every episode carrying this
    artifact (confirmed via ``git stash`` on just ``src/demoqc/checks.py``: 8/15 real
    episodes flagged, mean score 94.1 -> 96.7 once fixed). As in the frame-0 case, the
    glitch rotates across a different one of three redundant dims each time, so no single
    dim's own recurrence reaches a per-dim threshold on its own.
    """
    n = 300
    t = np.arange(n)
    n_total = 20
    rng = np.random.default_rng(0)

    def active_dims(idx: int) -> np.ndarray:
        d0 = 5.0 * np.sin(2 * np.pi * t / n + 0.05 * idx)
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        d2 = 3.0 * np.sin(2 * np.pi * 0.8 * t / n + 1.1 + 0.05 * idx)
        d3 = 3.5 * np.sin(2 * np.pi * 1.1 * t / n + 1.9 + 0.05 * idx)
        return np.stack([d0, d1, d2, d3], axis=1)

    def episode(idx: int, act: np.ndarray) -> Episode:
        return Episode(index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy())

    # 15/20 (75%) episodes get the reverting start-frame glitch, rotating which of the 3
    # redundant dims (1, 2, 3) it lands on.
    glitch_idx = [i for i in range(n_total) if i % 4 != 0]
    glitch_dims = [1 + (i % 3) for i in range(n_total)]

    # a genuine jump well after the episode has settled -- must still be caught, whether
    # or not that episode also happens to have the start-frame glitch
    episodes = []
    for i in range(n_total):
        act = active_dims(i).copy()
        if i in glitch_idx:
            sign = rng.choice([-1, 1])
            # spikes for exactly one frame, then reverts on its own since the surrounding
            # frames are untouched
            act[1, glitch_dims[i]] += sign * 6.0
        if i == n_total - 1:
            act[150:, 1] += 3.0
        episodes.append(episode(i, act))

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=episodes,
    )


def test_smoothness_ignores_a_start_frame_glitch_that_reverts_by_frame_2():
    results = {r.episode_index: r for r in evaluate(_start_frame_reversal_glitch_dataset())}

    for i in range(19):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)

    # a genuine jump well after the episode has settled is still flagged
    assert results[19].metrics["jumps"] == 1


def _redundant_pose_end_glitch_dataset() -> Dataset:
    """A synthetic dataset with four normal, actively-moving action dims, three of which
    are redundant restatements of the same underlying motion (like a forward-kinematics-
    derived end-effector/camera pose), where a big, excess step lands about 2s before
    literally every episode's own last frame -- but on a *different* one of the three
    redundant dims each time, never the same dim twice in a row.

    Found on a real Hub dataset (``etince11e/bi_arx5_quest_webxr_test``, a bimanual arm
    teleoperated via a VR/WebXR headset, 6D continuous-rotation ``*_tcp.r1``..``r6`` action
    dims): 15/15 episodes carried an "abrupt action jump(s)" `smoothness` flag (mean score
    88.4), always within ~0.6-3.1s of the episode's own last frame -- the end-effector pose
    snapping back toward a near-upright orientation the instant the VR controller is
    released -- but confirmed directly to land on a different, inconsistent subset of the
    rotation dims each time (e.g. ``right_tcp.r2``/``r4``/``r6`` on one episode,
    ``left_tcp.r4``/``r5`` on another), so no individual dim's own recurrence ever reaches
    a per-dim threshold even though virtually every episode shows this same tail-window
    glitch somewhere.

    Episode lengths vary here (300..395 frames) so the glitch lands at a different absolute
    frame index each time, but always the same ~2s before that episode's own last frame --
    confirming the suppression (``_dataset_wide_end_frame_glitch``) is anchored by time, not
    frame count, unlike the start-of-episode glitch's fixed step-index 0.
    """
    n_clean = 20
    base_n = 300
    rng = np.random.default_rng(0)

    def active_dims(idx: int, n: int) -> np.ndarray:
        t = np.arange(n)
        d0 = 5.0 * np.sin(2 * np.pi * t / n + 0.05 * idx)
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        d2 = 3.0 * np.sin(2 * np.pi * 0.8 * t / n + 1.1 + 0.05 * idx)
        d3 = 3.5 * np.sin(2 * np.pi * 1.1 * t / n + 1.9 + 0.05 * idx)
        return np.stack([d0, d1, d2, d3], axis=1)

    def episode(idx: int, act: np.ndarray) -> Episode:
        n = len(act)
        t = np.arange(n)
        return Episode(index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy())

    # every clean episode gets the end-of-recording glitch, rotating which of the 3
    # redundant dims (1, 2, 3) it lands on -- each one individually hit on only ~1/3 of
    # episodes, well under a per-dim dataset-wide threshold, even though *some* dim is hit
    # on all of them. The excess is a 2-frame ramp (not a single-frame impulse) so it reads
    # as one continuous jump rather than a spike immediately reversed back to baseline --
    # the same shape ``_scripted_start_transient_dataset`` uses for its own start jump.
    clean = []
    for i in range(n_clean):
        n = base_n + 5 * i
        act = active_dims(i, n)
        k = n - 60  # ~2s before this episode's own last frame, whatever its length
        d = 1 + (i % 3)
        sign = rng.choice([-1, 1])
        act[k, d] += sign * 4.0
        act[k + 1, d] += sign * 2.0
        clean.append(episode(i, act))

    # the same end-of-recording glitch, plus a genuine, unrelated jump well before the
    # episode's own tail window -- must still be caught
    extra_n = base_n + 5 * n_clean
    extra = active_dims(n_clean, extra_n)
    k = extra_n - 60
    extra[k, 1] += 4.0
    extra[k + 1, 1] += 2.0
    extra[150:, 2] += 3.0
    extra_ep = episode(n_clean, extra)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, extra_ep],
    )


def test_smoothness_ignores_an_end_frame_glitch_that_lands_on_a_different_dim_each_time():
    results = {r.episode_index: r for r in evaluate(_redundant_pose_end_glitch_dataset())}

    for i in range(20):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)

    # a genuine jump well before the episode's own tail window is still flagged
    assert results[20].metrics["jumps"] == 1


def _partial_end_frame_glitch_dataset() -> Dataset:
    """Same end-of-episode glitch as ``_redundant_pose_end_glitch_dataset``, but on only
    20% of the dataset's episodes -- well under ``end_frame_glitch_min_frac`` -- so it must
    not be treated as a dataset-wide controller-release glitch. A real teleop dataset where
    a recording genuinely ends mid-motion on just some episodes must still flag those.
    """
    n = 300
    t = np.arange(n)
    n_total = 20

    def active_dims(idx: int) -> np.ndarray:
        d0 = 5.0 * np.sin(2 * np.pi * t / n + 0.05 * idx)
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        return np.stack([d0, d1], axis=1)

    def episode(idx: int, act: np.ndarray) -> Episode:
        return Episode(index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy())

    episodes = []
    for i in range(n_total):
        act = active_dims(i)
        if i % 5 == 0:
            act = act.copy()
            act[-60, 1] += 4.0
            act[-59, 1] += 2.0
        episodes.append(episode(i, act))

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=episodes,
    )


def test_smoothness_keeps_an_inconsistent_end_jump_flagged():
    results = {r.episode_index: r for r in evaluate(_partial_end_frame_glitch_dataset())}

    # only 20% of the episodes have the end jump -- well under end_frame_glitch_min_frac --
    # so each one that has it must still be flagged
    for i in range(0, 20, 5):
        assert results[i].metrics["jumps"] == 1, (i, results[i].metrics)
    for i in range(20):
        if i % 5 != 0:
            assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)


def test_shared_value_prefix_is_scoped_per_task():
    """The shared-prefix detector must compare episodes within the same task, not across
    the whole dataset -- found while fixing the real ``metaworld_mt50`` dataset (50
    distinct tasks, each with its own scripted trajectory): comparing dataset-wide instead
    never finds a value shared across *all* episodes once more than one task's episodes
    are loaded together, so a per-task-aware comparison is required for the fix to help at
    anything beyond a single-task subset. Two task groups here share a dim held at two
    *different* positions/durations -- if grouping leaked across tasks, neither group's
    episodes would end up with a matching-enough shared value and both would stay flagged.
    """
    n = 300
    t = np.arange(n)
    n_per_task = 8

    def task_a_episode(idx: int) -> Episode:
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        d0 = np.zeros(n)
        tail = t >= 20
        d0[tail] = 6.0 + 3.0 * np.sin(2 * np.pi * 0.9 * (t[tail] - 20) / n + 0.05 * idx)
        act = np.stack([d0, d1], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=act, state=act.copy(), task="a"
        )

    def task_b_episode(idx: int) -> Episode:
        d1 = 4.0 * np.sin(2 * np.pi * 1.3 * t / n + 0.7 + 0.05 * idx)
        d0 = np.full(n, 2.0)
        tail = t >= 60
        d0[tail] = 2.0 - 6.0 + 3.0 * np.sin(2 * np.pi * 0.9 * (t[tail] - 60) / n + 0.05 * idx)
        act = np.stack([d0, d1], axis=1)
        return Episode(
            index=idx + n_per_task,
            timestamps=t / FPS,
            frame_index=t,
            action=act,
            state=act.copy(),
            task="b",
        )

    episodes = [task_a_episode(i) for i in range(n_per_task)] + [
        task_b_episode(i) for i in range(n_per_task)
    ]
    ds = Dataset(
        root=Path("."), fps=float(FPS), codebase_version="v3.0", robot_type=None, episodes=episodes
    )
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(2 * n_per_task):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)


def _noise_dominated_dim_dataset() -> Dataset:
    """A synthetic dataset with five normal, actively-moving joint dims plus one dim that
    sits almost frozen for the whole dataset (like a torso/neck joint the task never
    really uses), with occasional sensor-noise blips.

    Built by hand for the same reason as the other smoothness fixtures: it needs five
    dims with a natural spread of ``step_p99`` (so the new dim-outlier check has a
    meaningful population to compare against) plus a sixth dim whose own ``step_p99`` is
    a clear outlier among them.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    n_clean = 40
    rng = np.random.default_rng(0)
    freqs = np.array([1.0, 1.6, 0.6, 2.2, 0.9])
    amps = np.array([5.0, 3.0, 7.0, 2.0, 6.0])
    phases0 = np.array([0.3, 1.1, 2.0, 2.9, 4.0])

    def active_dims(idx: int) -> np.ndarray:
        return amps * np.sin(2 * np.pi * freqs[None, :] * t[:, None] / n + phases0 + 0.01 * idx)

    def noise_dim(idx: int, blip_frame: int | None = None, blip_mag: float = 0.0) -> np.ndarray:
        d = 0.002 * np.sin(2 * np.pi * t / 37 + idx) + rng.normal(0, 0.0003, n)
        if blip_frame is not None:
            d = d.copy()
            d[blip_frame:] += blip_mag  # a one-off sensor blip, held (not an immediate
            # reversal, which check_smoothness already treats as a "spike" glitch)
        return d

    def episode(
        idx: int,
        noise: np.ndarray,
        jump_dim: int | None = None,
        jump_frame: int | None = None,
        jump_mag: float = 0.0,
    ) -> Episode:
        act = active_dims(idx)
        if jump_dim is not None:
            act = act.copy()
            act[jump_frame:, jump_dim] += jump_mag
        action = np.concatenate([act, noise[:, None]], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    blip_episodes = range(0, n_clean, 7)
    clean = []
    for i in range(n_clean):
        if i in blip_episodes:
            noise = noise_dim(i, blip_frame=20 + (i % 50), blip_mag=0.05 if i % 2 == 0 else -0.05)
        else:
            noise = noise_dim(i)
        clean.append(episode(i, noise))

    # a genuine, unrelated jump on one of the five normal dims
    jump_ep = episode(n_clean, noise_dim(n_clean + 900), jump_dim=1, jump_frame=45, jump_mag=10.0)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, jump_ep],
    )


def test_smoothness_ignores_a_noise_dominated_dim():
    # Found on a real Hub dataset (RoboCOIN/AI2_Alphabot_2_insert_water_pipe): its torso
    # joints sit still for virtually the whole task (dataset-wide range under 0.08 rad,
    # vs. 0.17+ for every arm/eef/gripper dim), so step_p99 for those dims reflects
    # nothing but sensor/controller noise around a fixed setpoint. That noise, scattered
    # as separate single-frame blips across almost every episode (not one sustained ramp,
    # so the run-counting fix above doesn't help), was flagged as a dataset-wide pile of
    # "abrupt action jump(s)": 19/20 episodes carried a `smoothness` flag, on a dataset
    # whose other checks looked clean (mean score 85.1, 1 episode below 70).
    results = {r.episode_index: r for r in evaluate(_noise_dominated_dim_dataset())}

    for i in range(40):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert results[i].metrics["spikes"] == 0, (i, results[i].metrics)

    # the fix must not blind the check to a real jump on one of the normal dims
    jump_result = results[40]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def _jerkier_than_peers_dataset() -> Dataset:
    """A single-dim dataset where most episodes are a close variation on the same
    smooth reach motion (a tight cluster, by construction), a handful are notably
    smoother still (pulling the cluster's own spread, not its median), one episode is
    only moderately jerkier, and one is genuinely, drastically jerkier.
    """
    n = 240  # 8s at FPS
    t = np.linspace(0, 1, n)
    reach = 50.0 * (1 - np.cos(2 * np.pi * t)) / 2 * np.sin(2 * np.pi * t)

    def make(wiggle_amp: float, wiggle_freq: float, wiggle_phase: float) -> np.ndarray:
        wiggle = wiggle_amp * np.sin(wiggle_freq * 2 * np.pi * t + wiggle_phase)
        return (reach + wiggle)[:, None]

    def episode(idx: int, action: np.ndarray) -> Episode:
        frame_index = np.arange(n)
        return Episode(
            index=idx,
            timestamps=frame_index / FPS,
            frame_index=frame_index,
            action=action,
            state=action.copy(),
        )

    episodes = [episode(i, make(0.3 + 0.02 * i, 5.0, 0.1 * i)) for i in range(14)]
    episodes += [episode(14 + i, make(0.02 + 0.002 * i, 5.0, 0.2 * i)) for i in range(6)]
    episodes.append(episode(20, make(1.1, 5.0, 0.0)))  # moderately jerkier only
    episodes.append(episode(21, make(0.3, 20.0, 0.0)))  # genuinely, drastically jerkier

    return Dataset(
        root=Path("."), fps=FPS, codebase_version="v3.0", robot_type=None, episodes=episodes
    )


def _scale_outlier_dim_dataset() -> Dataset:
    """A synthetic dataset with five normal, actively-moving joint dims plus one dim
    that moves smoothly but through a vanishingly small range (like a torso/neck joint
    whose own typical per-frame step, after normalising by its own tiny range, still
    looks like ordinary motion -- so ``_exclude_noise_dominated_dims``'s step_p99
    comparison across dims doesn't flag it), with an occasional held sensor blip that
    is tiny in absolute terms but huge relative to the dim's own near-zero range.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    n_clean = 40
    rng = np.random.default_rng(0)
    freqs = np.array([1.0, 1.6, 0.6, 2.2, 0.9])
    amps = np.array([5.0, 3.0, 7.0, 2.0, 6.0])
    phases0 = np.array([0.3, 1.1, 2.0, 2.9, 4.0])

    def active_dims(idx: int) -> np.ndarray:
        return amps * np.sin(2 * np.pi * freqs[None, :] * t[:, None] / n + phases0 + 0.01 * idx)

    def tiny_dim(idx: int, blip_frame: int | None = None, blip_mag: float = 0.0) -> np.ndarray:
        d = 0.00008 * np.sin(2 * np.pi * 0.3 * t / n + 0.05 * idx) + rng.normal(0, 2e-6, n)
        if blip_frame is not None:
            d = d.copy()
            d[blip_frame : blip_frame + 5] += blip_mag  # held, not an immediate reversal
        return d

    def episode(
        idx: int,
        tiny: np.ndarray,
        jump_dim: int | None = None,
        jump_frame: int | None = None,
        jump_mag: float = 0.0,
    ) -> Episode:
        act = active_dims(idx)
        if jump_dim is not None:
            act = act.copy()
            act[jump_frame:, jump_dim] += jump_mag
        action = np.concatenate([act, tiny[:, None]], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    clean = [episode(i, tiny_dim(i)) for i in range(n_clean)]
    # a real, false-positive-triggering noise blip on the tiny dim: tiny in absolute
    # terms (0.00015) but ~2x the dim's own dataset-wide range
    blip_ep = episode(n_clean, tiny_dim(n_clean, blip_frame=30, blip_mag=0.00015))
    # a genuine, unrelated jump on one of the five normal dims
    jump_ep = episode(n_clean + 1, tiny_dim(n_clean + 1), jump_dim=1, jump_frame=45, jump_mag=10.0)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, blip_ep, jump_ep],
    )


def test_smoothness_ignores_a_scale_outlier_dim():
    # Found on a real Hub dataset (RoboCOIN/AI2_Alphabot_2_insert_water_pipe), as a
    # residual of the noise-dominated-dim fix above: its `neck_joint_1/2_rad` and
    # `torso_joint_4_rad` dims have a dataset-wide range under 0.0002 rad (scale outlier
    # z=4.1-5.1 against the dataset's other action dims' own scale), but their own
    # step_p99 -- already normalised by that same tiny range -- lands close enough to a
    # genuinely driven dim's step_p99 (outlier z only 1.1-3.0, short of the 4.0
    # threshold) that `_exclude_noise_dominated_dims` let them through, so they kept
    # contributing scattered single-frame blips to the dataset's `smoothness` flags.
    results = {r.episode_index: r for r in evaluate(_scale_outlier_dim_dataset())}

    for i in range(40):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert results[i].metrics["spikes"] == 0, (i, results[i].metrics)
    blip_result = results[40]
    assert blip_result.metrics["jumps"] == 0, blip_result.metrics
    assert blip_result.metrics["spikes"] == 0, blip_result.metrics

    # the fix must not blind the check to a real jump on one of the normal dims
    jump_result = results[41]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def _unused_side_dataset() -> Dataset:
    """A synthetic bimanual dataset where the "right_*" joints are actively driven and
    every matching "left_*" joint sits frozen (small encoder jitter only) for the whole
    dataset -- a single-arm task on a dual-arm robot, as found on real Hub datasets
    (RoboCOIN/AI2_Alphabot_2_package_fruit, _stamp_document). The frozen dims occasionally
    hold a small sensor-noise blip, exactly like the already-fixed noise-dominated-dim
    case, but here there are 7 of them (not 1), too large a minority for the dataset's own
    median/MAD-based outlier tests to separate from the 7 genuinely driven dims. The 7
    driven dims (not fewer) also give the scale-outlier population enough points of its
    own, once the frozen side is removed from it, for a stable robust z-score.
    """
    n = 90  # 3s at FPS
    t = np.arange(n)
    n_clean = 40
    rng = np.random.default_rng(0)
    n_dims = 7
    freqs = np.array([1.0, 1.6, 0.6, 2.2, 0.9, 1.3, 1.9])
    amps = np.array([5.0, 5.5, 6.0, 5.2, 6.5, 5.8, 6.2])
    phases0 = np.array([0.3, 1.1, 2.0, 2.9, 4.0, 0.7, 3.3])
    names = [f"right_joint_{i}_rad" for i in range(n_dims)] + [
        f"left_joint_{i}_rad" for i in range(n_dims)
    ]

    def active_dims(idx: int) -> np.ndarray:
        return amps * np.sin(2 * np.pi * freqs[None, :] * t[:, None] / n + phases0 + 0.01 * idx)

    def frozen_dims(idx: int, blip_frame: int | None = None, blip_mag: float = 0.0) -> np.ndarray:
        d = 0.0003 * rng.normal(0, 1, (n, n_dims)) + 2.6e-5 * np.sin(
            2 * np.pi * 0.3 * t[:, None] / n + 0.05 * idx
        )
        if blip_frame is not None:
            d = d.copy()
            d[blip_frame:, idx % n_dims] += blip_mag  # a held sensor blip on one frozen dim
        return d

    def episode(
        idx: int,
        frozen: np.ndarray,
        jump_dim: int | None = None,
        jump_frame: int | None = None,
        jump_mag: float = 0.0,
    ) -> Episode:
        act = active_dims(idx)
        if jump_dim is not None:
            act = act.copy()
            act[jump_frame:, jump_dim] += jump_mag
        action = np.concatenate([act, frozen], axis=1)
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    blip_episodes = range(0, n_clean, 7)
    clean = []
    for i in range(n_clean):
        if i in blip_episodes:
            frozen = frozen_dims(
                i, blip_frame=20 + (i % 50), blip_mag=0.02 if i % 2 == 0 else -0.02
            )
        else:
            frozen = frozen_dims(i)
        clean.append(episode(i, frozen))

    # a genuine, unrelated jump on one of the five driven dims
    jump_ep = episode(n_clean, frozen_dims(n_clean + 900), jump_dim=1, jump_frame=45, jump_mag=10.0)

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, jump_ep],
        action_names=names,
    )


def test_smoothness_ignores_an_unused_bimanual_side():
    # Found on real Hub datasets beyond the existing validation set
    # (RoboCOIN/AI2_Alphabot_2_package_fruit, RoboCOIN/AI2_Alphabot_2_stamp_document):
    # both are single-arm tasks on a dual-arm robot, so the whole "left_*" group of
    # action dims -- 10+ of ~30 dims, too large a minority for the dataset-wide
    # median/MAD tests above to separate from the genuinely driven "right_*" dims --
    # sits frozen for every episode, yet kept contributing scattered noise blips as
    # `smoothness` "abrupt action jump" flags on 10-14/20 episodes of each dataset.
    ctx = DatasetContext.build(_unused_side_dataset(), Config())
    assert np.isnan(ctx.step_p99[7:14]).all(), ctx.step_p99  # every "left_*" dim excluded
    assert not np.isnan(ctx.step_p99[:7]).any(), ctx.step_p99  # "right_*" dims untouched

    results = {r.episode_index: r for r in evaluate(_unused_side_dataset())}
    for i in range(40):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert results[i].metrics["spikes"] == 0, (i, results[i].metrics)

    # the fix must not blind the check to a real jump on one of the driven dims
    jump_result = results[40]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_smoothness_jerkier_than_peers_needs_a_material_ldlj_gap():
    # Found by running `demoqc score` against a real Hub dataset beyond the existing
    # validation set (EPITECH-LILLE/eval_training): episode 37, scored against a
    # 20-episode peer group, carried a "much jerkier than peers (smoothness z=-3.6)"
    # flag -- but the same episode, re-scored against the dataset's full 40 episodes
    # instead, got z=-0.68 (not flagged) for an almost identical raw LDLJ value. The
    # z-score had changed, not the episode: most of this dataset's episodes are a close
    # variation on the same motion, so the robust MAD reflects only that tight
    # majority's own tiny spread, even with a few notably smoother episodes pulling the
    # population in the other direction -- a moderate, probably-insignificant LDLJ gap
    # from the median (here, ~0.7 nats) gets inflated into an extreme z-score purely by
    # which episodes happen to be in the peer group.
    results = {r.episode_index: r for r in evaluate(_jerkier_than_peers_dataset())}

    for i in range(20):
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    # episode 20 trips the raw z-score threshold (reproducing the pre-fix false
    # positive exactly) but its LDLJ gap from the median is too small to be material
    borderline = results[20]
    assert borderline.metrics["ldlj_z"] < Config().jerk_z
    assert "smoothness" not in _checks(borderline), borderline.flags

    # a genuinely, drastically jerkier episode must still be caught
    jerky = results[21]
    assert jerky.metrics["ldlj_z"] < Config().jerk_z
    assert any("jerkier than peers" in f.message for f in jerky.flags)


def _reach_episode(idx: int, wiggle_amp: float, wiggle_freq: float, wiggle_phase: float) -> Episode:
    n = 240  # 8s at FPS
    t = np.linspace(0, 1, n)
    reach = 50.0 * (1 - np.cos(2 * np.pi * t)) / 2 * np.sin(2 * np.pi * t)
    wiggle = wiggle_amp * np.sin(wiggle_freq * 2 * np.pi * t + wiggle_phase)
    action = (reach + wiggle)[:, None]
    frame_index = np.arange(n)
    return Episode(
        index=idx,
        timestamps=frame_index / FPS,
        frame_index=frame_index,
        action=action,
        state=action.copy(),
    )


def test_smoothness_jerkier_than_peers_needs_enough_peers():
    # Found on a real Hub dataset (RoboCOIN/Galbot_G1_fold_clothes_1, 20 episodes):
    # `demoqc score --max-episodes 5` (and `6`) flagged episode 0 "much jerkier than
    # peers" (z=-4.6 and -3.1), clearing both `jerk_z` and the `min_ldlj_diff` floor
    # already fixed for the EPITECH-LILLE false positive above -- but `--max-episodes 8`
    # and up, and the full 20-episode dataset, score it 100.0 with no smoothness flags
    # at all. The other 4-5 episodes in the tiny peer group happen to share an almost
    # identical LDLJ, so their median/MAD fits them almost exactly; several more
    # episodes turn out to share episode 0's own, ordinary LDLJ once more of the
    # dataset is loaded, and the larger population's own MAD reflects that -- the same
    # "too few peers to know what's normal" instability as the already-fixed case, not
    # closed by a fixed nat floor alone when the tiny group's own spread is this tight.
    tiny_cluster = [_reach_episode(i, 0.3 + 0.02 * i, 5.0, 0.1 * i) for i in range(5)]
    tiny = Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*tiny_cluster, _reach_episode(5, 1.5, 5.0, 0.0)],
    )
    tiny_results = {r.episode_index: r for r in evaluate(tiny)}
    # with too few peers to trust the population's own spread, the check doesn't run
    # at all -- no flag, and no ldlj_z metric either, not just a suppressed flag. Fails
    # without this change (confirmed via `git stash` on just `src/demoqc/checks.py`,
    # before `min_ldlj_peers` existed): episode 5 gets the exact real false positive,
    # "much jerkier than peers (smoothness z=-32.3)".
    for i in range(6):
        assert "ldlj_z" not in tiny_results[i].metrics, (i, tiny_results[i].metrics)
        assert "smoothness" not in _checks(tiny_results[i]), tiny_results[i].flags

    # once there are enough peers, a genuinely, drastically jerkier episode is still caught
    big_cluster = [_reach_episode(i, 0.3 + 0.02 * i, 5.0, 0.1 * i) for i in range(10)]
    big = Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*big_cluster, _reach_episode(10, 0.3, 20.0, 0.0)],
    )
    big_results = {r.episode_index: r for r in evaluate(big)}
    for i in range(10):
        assert "smoothness" not in _checks(big_results[i]), big_results[i].flags
    jerky = big_results[10]
    assert jerky.metrics["ldlj_z"] < Config().jerk_z
    assert any("jerkier than peers" in f.message for f in jerky.flags)


def _gripper_regrip_ldlj_dataset() -> Dataset:
    """A synthetic dataset with one continuously-moving joint dim plus a gripper dim:
    every peer episode grasps once (a single clean open/close snap, varying only in
    when it happens), one episode's arm motion is exactly as smooth as its peers' but
    its gripper opens and closes twice (a second, deliberate re-grip), and one episode
    has a genuine single-frame glitch pair on the *joint* dim itself (not the gripper).
    """
    n = 240  # 8s at FPS

    def episode(idx: int, arm_action: np.ndarray, snap_frames: list[int]) -> Episode:
        g = np.zeros(n)
        state = 0.0
        for f in snap_frames:
            state = 1.0 - state
            g[f:] = state
        action = np.concatenate([arm_action, g[:, None]], axis=1)
        frame_index = np.arange(n)
        return Episode(
            index=idx,
            timestamps=frame_index / FPS,
            frame_index=frame_index,
            action=action,
            state=action.copy(),
        )

    peers = [episode(i, _reach_episode(i, 0.3, 5.0, 0.1 * i).action, [60 + i]) for i in range(16)]
    # same arm motion quality as any peer, but the gripper grasps twice instead of once
    regrip_arm = _reach_episode(16, 0.3, 5.0, 0.1 * 16).action
    regrip = episode(16, regrip_arm, [40, 90, 140, 190])
    # a genuine defect on the joint dim itself, independent of the gripper
    jerky_arm = _reach_episode(17, 0.3, 5.0, 0.1 * 17).action.copy()
    jerky_arm[100] += 20.0
    jerky_arm[101] -= 20.0
    jerky_arm[160] += 20.0
    jerky_arm[161] -= 20.0
    jerky = episode(17, jerky_arm, [60 + 17])

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*peers, regrip, jerky],
        action_names=["joint_0", "gripper"],
    )


def test_smoothness_jerkier_than_peers_excludes_gripper_regrips():
    # Found on the existing validation set itself (shylee/so100_cube, real Hub data):
    # 8/200 episodes carried a "much jerkier than peers" flag (smoothness z=-3.0 to
    # -4.4) even though the real dataset's arm joints (`main_shoulder_pan`..
    # `main_wrist_roll`) are no jerkier than any other episode's -- confirmed directly:
    # recomputing each flagged episode's LDLJ with `main_gripper` excluded drops every
    # one below the z=-3.0 threshold (z=-0.58 to -2.62). The LDLJ trajectory
    # (`check_smoothness`) reads every finite-scale action dim, including the gripper,
    # unlike the jump/spike detector just above it, which already excludes gripper dims
    # by name (`_exclude_gripper_dims`) for exactly this reason: a gripper's deliberate,
    # near-instantaneous full-range snap dwarfs the jerk integral of any genuinely
    # continuous joint motion, so an episode that simply grasps twice instead of once
    # reads as "drastically jerkier" with no change to how smoothly the arm itself moved.
    results = {r.episode_index: r for r in evaluate(_gripper_regrip_ldlj_dataset())}

    for i in range(16):
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    regrip = results[16]
    assert "smoothness" not in _checks(regrip), regrip.flags

    # a genuine defect on the joint dim itself must still be caught
    jerky = results[17]
    assert jerky.metrics["ldlj_z"] < Config().jerk_z
    assert any("jerkier than peers" in f.message for f in jerky.flags)


def _multi_task_ldlj_dataset() -> Dataset:
    """A synthetic multi-task dataset: a 20-episode "fold" task whose episodes are a
    tight cluster of the same smooth reach motion (plus one genuinely, drastically
    jerkier "fold" episode), and a 9-episode "grab" task whose episodes are a
    different, inherently jerkier motion -- but just as tight a cluster among
    themselves, i.e. no individual "grab" episode is a worse recording than any other.
    """
    fold = [_reach_episode(i, 0.3 + 0.01 * i, 5.0, 0.1 * i) for i in range(20)]
    jerky_fold = _reach_episode(20, 0.3, 20.0, 0.0)  # genuinely jerkier within "fold"
    grab = [_reach_episode(21 + i, 3.0 + 0.02 * i, 5.0, 0.05 * i) for i in range(9)]

    for ep in [*fold, jerky_fold]:
        ep.task = "fold the towel"
    for ep in grab:
        ep.task = "grab the cup"

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*fold, jerky_fold, *grab],
    )


def test_smoothness_jerkier_than_peers_scoped_per_task():
    # Found on a real Hub dataset (villekuosmanen/kitchen_interactions, 17 tasks):
    # scored with `--max-episodes 15`, 4/5 episodes of its "pick up the microwave
    # lid" task carried a "much jerkier than peers" flag (z=-3.1 to -3.6) purely
    # because that task's own simpler, single-arm motion is naturally jerkier than
    # the "open the bin, place the item, close the lid" task dominating the rest of
    # the loaded peer group -- not a worse recording, confirmed directly: that
    # task's own 5 episodes have an almost identical LDLJ to each other. Comparing
    # peers across the whole, multi-task dataset at once (as a first version of this
    # fix did for `_dataset_wide_shared_value_prefix_frames`) produces exactly this
    # false positive: the pooled population's own median/MAD is dominated by the
    # larger task, so the smaller task's consistently-different (not consistently
    # *worse*) LDLJ reads as a wall of outliers. Fails without this change (confirmed
    # via `git stash` on just `src/demoqc/checks.py`): every "grab the cup" episode
    # gets "much jerkier than peers" (z=-11.4 to -11.9).
    results = {r.episode_index: r for r in evaluate(_multi_task_ldlj_dataset())}

    for i in range(20):
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    # a genuinely, drastically jerkier episode within its own task is still caught
    jerky = results[20]
    assert jerky.metrics["ldlj_z"] < Config().jerk_z
    assert any("jerkier than peers" in f.message for f in jerky.flags)

    # the "grab" task has too few of its own peers (9 < min_ldlj_peers) to judge --
    # no flag, and no ldlj_z metric either, not a flag suppressed some other way
    for i in range(21, 30):
        assert "ldlj_z" not in results[i].metrics, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), results[i].flags


def _gripper_snap_dataset() -> Dataset:
    """A synthetic dataset with five normal, continuously-moving joint dims plus a
    gripper dim that sits at a steady setpoint with small encoder jitter for almost
    every frame and snaps across its whole 0..1 range in a single frame during an
    ordinary grasp -- rare enough, relative to each episode's length, that the
    dataset-wide ``step_p99`` for the gripper dim reflects only the jitter, not the
    snap (mirroring a real bang-bang actuator's duty cycle).
    """
    n = 150  # 5s at FPS
    t = np.arange(n)
    n_clean = 36
    rng = np.random.default_rng(0)
    freqs = np.array([1.0, 1.6, 0.6, 2.2, 0.9])
    amps = np.array([5.0, 3.0, 7.0, 2.0, 6.0])
    phases0 = np.array([0.3, 1.1, 2.0, 2.9, 4.0])

    def active_dims(idx: int) -> np.ndarray:
        return amps * np.sin(2 * np.pi * freqs[None, :] * t[:, None] / n + phases0 + 0.01 * idx)

    def gripper_dim(idx: int, snap_frame: int) -> np.ndarray:
        g = np.zeros(n) + rng.normal(0, 0.01, n)
        g[snap_frame:] = 1.0 + rng.normal(0, 0.01, n - snap_frame)
        return g

    def episode(idx: int, action: np.ndarray) -> Episode:
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    clean = []
    for i in range(n_clean):
        act = active_dims(i)
        grip = gripper_dim(i, snap_frame=60 + (i % 20))
        clean.append(episode(i, np.concatenate([act, grip[:, None]], axis=1)))

    # the episode under test: an ordinary grasp snap, same as every clean episode
    snap_act = active_dims(n_clean + 500)
    snap_grip = gripper_dim(n_clean + 500, snap_frame=75)
    snap_ep = episode(n_clean, np.concatenate([snap_act, snap_grip[:, None]], axis=1))

    # a genuine, unrelated jump on one of the five normal dims must still be caught
    jump_act = active_dims(n_clean + 501)
    jump_act[90:, 1] += 10.0
    jump_grip = gripper_dim(n_clean + 501, snap_frame=75)
    jump_ep = episode(n_clean + 1, np.concatenate([jump_act, jump_grip[:, None]], axis=1))

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, snap_ep, jump_ep],
        action_names=["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "gripper"],
    )


def test_smoothness_ignores_gripper_snap():
    # Found by running `demoqc score` against a real Hub dataset beyond the existing
    # validation set (allenai/MolmoAct2-BimanualYAM-Dataset): 13/20 episodes carried a
    # spurious "abrupt action jump(s)" smoothness flag, every single flagged frame on a
    # gripper dim (confirmed by inspecting the flagged dim/frame directly), on a dataset
    # whose arm joints -- continuously driven, so their own step_p99 already reflects
    # normal fast motion -- carried zero smoothness flags. A gripper sits static almost
    # the whole episode and snaps across its full range in 1-4 frames during a deliberate
    # grasp/release, so the dataset-wide 99th-percentile step for that dim reflects only
    # its idle-frame jitter, not the snap -- any percentile-based "this step is an
    # outlier" threshold ends up flagging every ordinary grasp.
    results = {r.episode_index: r for r in evaluate(_gripper_snap_dataset())}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def _velocity_command_dataset() -> Dataset:
    """A synthetic dataset with five normal, continuously-moving joint dims plus a
    commanded-velocity dim (``pivot_vx``) that sits at (noisy) 0 for most of an episode
    and steps to a sustained nonzero commanded speed in a single frame partway through --
    mirroring a teleop joystick driving a mobile base, where the dataset-wide ``step_p99``
    for that dim reflects only its resting-frame jitter, not the step itself (the same
    rare-single-frame-transition shape ``_gripper_snap_dataset`` already covers for a
    gripper, just for a commanded velocity instead of a near-binary actuator).
    """
    n = 150  # 5s at FPS
    t = np.arange(n)
    n_clean = 36
    rng = np.random.default_rng(0)
    freqs = np.array([1.0, 1.6, 0.6, 2.2, 0.9])
    amps = np.array([0.5, 0.3, 0.7, 0.2, 0.6])
    phases0 = np.array([0.3, 1.1, 2.0, 2.9, 4.0])

    def active_dims(idx: int) -> np.ndarray:
        base = amps * np.sin(2 * np.pi * freqs[None, :] * t[:, None] / n + phases0 + 0.01 * idx)
        return base + rng.normal(0, 0.05, base.shape)

    def velocity_dim(idx: int, step_frame: int) -> np.ndarray:
        v = rng.normal(0, 0.01, n)
        v[step_frame:] += 0.4
        return v

    def episode(idx: int, action: np.ndarray) -> Episode:
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    clean = []
    for i in range(n_clean):
        act = active_dims(i)
        vel = velocity_dim(i, step_frame=60 + (i % 20))
        clean.append(episode(i, np.concatenate([act, vel[:, None]], axis=1)))

    # the episode under test: an ordinary commanded start, same as every clean episode
    step_act = active_dims(n_clean + 500)
    step_vel = velocity_dim(n_clean + 500, step_frame=75)
    step_ep = episode(n_clean, np.concatenate([step_act, step_vel[:, None]], axis=1))

    # a genuine, unrelated jump on one of the five normal dims must still be caught
    jump_act = active_dims(n_clean + 501)
    jump_act[90:, 1] += 5.0
    jump_vel = velocity_dim(n_clean + 501, step_frame=75)
    jump_ep = episode(n_clean + 1, np.concatenate([jump_act, jump_vel[:, None]], axis=1))

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, step_ep, jump_ep],
        action_names=["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "pivot_vx"],
    )


def test_velocity_dims_matches_commanded_rate_names():
    # Found on BitRobot/HIW-500-LeRobot (a Unitree G1 humanoid with a wheeled "pivot"
    # base): its commanded-velocity action dims are named "pivot_vx"/"pivot_vy"/
    # "pivot_vyaw" (the terse "_v<axis>" convention) and, on a different real dataset
    # (RoboCOIN/Galbot_G1_load_floor_trash_3), "base_vel_x_m_s"/"base_vel_angular_z_rad_s"
    # (the spelled-out "_vel_" convention) -- neither is caught by name or by any existing
    # exclusion, since these aren't gripper/pose dims.
    ds = _velocity_command_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "pivot_vx", "base_vel_x_m_s"]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.velocity_dims == [4, 5]


def test_smoothness_ignores_velocity_command_step():
    # Found on BitRobot/HIW-500-LeRobot: 19/20 episodes carried a spurious "abrupt action
    # jump(s)" smoothness flag (mean score 74.2, 7/20 below 70), almost entirely on
    # "pivot_vx" -- up to 70 "jumps" in a single ~137s episode. The dim sits at 0 almost
    # the whole episode and steps directly to a commanded nonzero speed whenever the
    # operator taps the drive controls; a human instantly starting or stopping a mobile
    # base is normal teleop behaviour, not a recording glitch, unlike the same
    # instantaneous change on a position/pose dim. Fixed by excluding a commanded-velocity
    # dim from spike/jump detection the same way a gripper dim already is.
    results = {r.episode_index: r for r in evaluate(_velocity_command_dataset())}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    pulse_result = results[36]
    assert pulse_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(pulse_result), pulse_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_gripper_dims_matches_vr_controller_trigger_squeeze_names():
    # Found on BitRobot/HIW-500-LeRobot (a Unitree G1 humanoid teleoperated via a VR
    # controller): its gripper-actuation action/state dims are named "left_trigger",
    # "left_squeeze", "right_trigger", "right_squeeze" -- a controller's index-trigger and
    # grip-squeeze axes, not literally "gripper". gripper_dims matched only the substring
    # "gripper", so none of these four were ever detected.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "left_trigger",
        "right_squeeze",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [4, 5]


def test_smoothness_ignores_vr_controller_trigger_snap():
    # Same real dataset as above: 19/20 episodes carried spurious "abrupt action jump(s)"
    # smoothness flags, almost entirely on `right_trigger`/`right_squeeze` -- those dims
    # snap between two steady setpoints during a deliberate grasp, exactly like the
    # already-fixed literal-"gripper"-named case, just under VR-controller naming.
    ds = _gripper_snap_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "right_trigger"]
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_gripper_dims_matches_dexterous_hand_joint_names():
    # Found on RoboCOIN/Unitree_G1edu_u3_place_bread_1 (a Unitree G1 humanoid with a
    # dexterous multi-finger hand instead of a simple gripper): its grasp-actuation action
    # dims are named "left_hand_joint_1_rad".."left_hand_joint_7_rad" (and the same for
    # "right_"), not literally "gripper". gripper_dims matched only "gripper"/"trigger"/
    # "squeeze", so none of these 14 per-finger dims were ever detected.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "left_hand_joint_4_rad",
        "right_hand_joint_7_rad",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [4, 5]


def test_smoothness_ignores_dexterous_hand_joint_snap():
    # Same real dataset as above: 5/10 episodes carried spurious "abrupt action jump(s)"
    # smoothness flags, every flagged frame on a "*_hand_joint_*" dim -- each finger joint
    # sits at a steady setpoint almost the whole episode and snaps through its own range in
    # 1-2 frames during a deliberate grasp/release, exactly the already-fixed
    # literal-"gripper"-named case, just under a dexterous-hand naming convention.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "joint_4",
        "left_hand_joint_3_rad",
    ]
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_gripper_dims_matches_dexterous_hand_finger_name_dims():
    # Found on louis-shadow/ur10e_wuji_2_pipette_subset_noarmq_trimmed (a UR10e arm with a
    # tendon-sensed dexterous hand): its grasp-actuation action dims are named
    # "hand_thumb_S1".."hand_pinky_S4" (one dim per finger per sensed segment), not
    # "*_hand_joint_*". gripper_dims matched only "gripper"/"trigger"/"squeeze"/
    # "hand_joint", so none of these 20 per-finger dims were ever detected.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "hand_thumb_S1",
        "hand_pinky_S4",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [4, 5]


def test_smoothness_ignores_dexterous_hand_finger_name_snap():
    # Same real dataset as above: 3/20 episodes carried spurious "abrupt action jump(s)"
    # smoothness flags, each flagged frame on a different "hand_<finger>_S1" dim at the very
    # start of the episode -- a finger closing from its rest pose, not jerkiness. Each
    # finger's sensed segment sits at a steady setpoint almost the whole episode and snaps
    # through its own range in a couple of frames during a deliberate grasp, exactly the
    # already-fixed "*_hand_joint_*" case, just under a per-finger-name convention.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "joint_4",
        "hand_index_S2",
    ]
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def _numbered_joint_gripper_dataset() -> Dataset:
    """Like ``_gripper_snap_dataset``, but the gripper dim takes only two exact,
    repeated setpoints with no per-frame sensor jitter -- matching a real OpenArm-
    style dataset's *commanded* action stream (``RJ8.pos``/``LJ8.pos`` on
    ``ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam`` take only 3-4
    distinct values across the whole dataset), rather than a continuously-jittering
    sensor reading. Exact, low cardinality is what
    ``_is_near_binary_numbered_joint_dim`` actually tests for, so a dedicated fixture
    is needed (``_gripper_snap_dataset``'s own gripper dim has small per-frame
    jitter, deliberately mimicking a real actuator's encoder noise, which would
    defeat that specific test).
    """
    n = 150  # 5s at FPS
    t = np.arange(n)
    n_clean = 36
    freqs = np.array([1.0, 1.6, 0.6, 2.2, 0.9])
    amps = np.array([5.0, 3.0, 7.0, 2.0, 6.0])
    phases0 = np.array([0.3, 1.1, 2.0, 2.9, 4.0])

    def active_dims(idx: int) -> np.ndarray:
        return amps * np.sin(2 * np.pi * freqs[None, :] * t[:, None] / n + phases0 + 0.01 * idx)

    def gripper_dim(snap_frame: int) -> np.ndarray:
        g = np.zeros(n)
        g[snap_frame:] = 1.2
        return g

    def episode(idx: int, action: np.ndarray) -> Episode:
        return Episode(
            index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy()
        )

    clean = []
    for i in range(n_clean):
        act = active_dims(i)
        grip = gripper_dim(60 + (i % 20))
        clean.append(episode(i, np.concatenate([act, grip[:, None]], axis=1)))

    # the episode under test: an ordinary grasp snap, same as every clean episode
    snap_act = active_dims(n_clean + 500)
    snap_grip = gripper_dim(75)
    snap_ep = episode(n_clean, np.concatenate([snap_act, snap_grip[:, None]], axis=1))

    # a genuine, unrelated jump on one of the five normal dims must still be caught
    jump_act = active_dims(n_clean + 501)
    jump_act[90:, 1] += 10.0
    jump_grip = gripper_dim(75)
    jump_ep = episode(n_clean + 1, np.concatenate([jump_act, jump_grip[:, None]], axis=1))

    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*clean, snap_ep, jump_ep],
        action_names=["RJ1.pos", "RJ2.pos", "RJ3.pos", "RJ4.pos", "RJ5.pos", "RJ6.pos"],
    )


def test_numbered_joint_last_dim_candidates_matches_real_openarm_naming_conventions():
    # Three different real OpenArm-based Hub datasets (a 7-DOF arm plus one gripper
    # joint) name every joint, including the gripper, with nothing but a per-side
    # sequential index -- RJ1.pos..RJ8.pos/LJ1.pos..LJ8.pos (ethanCSL/openarm_pringles_
    # lerobot_real_10_v01_to_sim_3cam), openarm_joint1..openarm_joint8 (puppet-robotics/
    # openarm-tile-flip) and left_motor_1.pos..left_motor_8.pos (largrobotics/
    # openarm_pick_place). None contain "gripper"/"trigger"/"finger"/etc.
    names = [f"RJ{i}.pos" for i in range(1, 9)] + [f"LJ{i}.pos" for i in range(1, 9)]
    assert _numbered_joint_last_dim_candidates(names, min_group_size=5) == [7, 15]

    names = [f"openarm_joint{i}" for i in range(1, 9)]
    assert _numbered_joint_last_dim_candidates(names, min_group_size=5) == [7]

    names = [f"left_motor_{i}.pos" for i in range(1, 9)] + [
        f"right_motor_{i}.pos" for i in range(1, 9)
    ]
    assert _numbered_joint_last_dim_candidates(names, min_group_size=5) == [7, 15]


def test_numbered_joint_last_dim_candidates_requires_a_full_contiguous_sequence():
    # A one-off name that happens to match the <prefix><token><number> shape, or a
    # numbered sequence with a gap, must not produce a candidate -- only a real,
    # complete multi-joint arm sequence should.
    short = [f"RJ{i}.pos" for i in range(1, 4)]  # only 3 members
    assert _numbered_joint_last_dim_candidates(short, min_group_size=5) == []

    gapped = [f"joint{i}" for i in (1, 2, 3, 5, 6)]  # missing joint4
    assert _numbered_joint_last_dim_candidates(gapped, min_group_size=5) == []


def test_is_near_binary_numbered_joint_dim_rejects_a_continuous_joint():
    # The real gripper dims found on RJ8.pos/LJ8.pos take 3-4 distinct values across
    # thousands of frames; an ordinary continuously-driven joint that happens to be
    # last in its numbered sequence (e.g. a genuine wrist roll) takes far more and
    # must not be mistaken for a gripper.
    rng = np.random.default_rng(0)
    gripper_like = np.array([0.0] * 400 + [1.2] * 400 + [0.0] * 400)
    continuous = np.sin(np.linspace(0, 40, 1200)) + rng.normal(0, 0.001, 1200)
    assert _is_near_binary_numbered_joint_dim(gripper_like, max_unique=8, min_range=0.1)
    assert not _is_near_binary_numbered_joint_dim(continuous, max_unique=8, min_range=0.1)


def test_is_near_binary_numbered_joint_dim_rejects_a_frozen_joint():
    # Found on PraneethSomisetty1/bimanual-widowxai-handover-cube1 (a 2-episode
    # test/dry-run recording where every joint barely moves): right_joint_5.pos's
    # whole-dataset range is 0.0015 rad, rounding down to only 5 distinct values from
    # its own sensor/encoder noise around one resting position -- not a deliberate
    # snap across a real open/closed range. The distinct-value test alone can't tell
    # this apart from a genuine gripper, so it must also fail the range test.
    frozen = np.tile([0.0, 0.0004, 0.0008, 0.0012, 0.0008, 0.0004], 100)
    assert not _is_near_binary_numbered_joint_dim(frozen, max_unique=8, min_range=0.1)


def test_gripper_dims_matches_numbered_joint_sequence_gripper():
    # Found on ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam: RJ8.pos/
    # LJ8.pos are the bimanual OpenArm's gripper joints, the last in each side's
    # RJ1.pos..RJ8.pos/LJ1.pos..LJ8.pos sequence, with no gripper-related keyword in
    # either name at all.
    ds = _numbered_joint_gripper_dataset()
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [5]


def test_smoothness_ignores_numbered_joint_sequence_gripper_snap():
    # Same real dataset as above: 20/20 episodes carried a spurious "abrupt action
    # jump(s)" smoothness flag, every flagged frame on RJ8.pos or LJ8.pos (confirmed
    # by inspecting the flagged dim/frame directly), on a dataset whose arm joints
    # (RJ1.pos..RJ7.pos/LJ1.pos..LJ7.pos) carried no smoothness flags at all.
    ds = _numbered_joint_gripper_dataset()
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_gripper_dims_rejects_a_numbered_joint_sequence_with_no_binary_actuator():
    # A dataset whose numbered-joint sequence has no gripper at all (every joint
    # continuously driven, e.g. a redundant 6-DOF arm) must not have its last joint
    # mistaken for one -- see Syanyizhe/openarm_move, whose own last-numbered joint
    # (left_joint_7.pos/right_joint_7.pos) is an ordinary wrist joint; its gripper is
    # a separately, literally named left_trigger.pos/right_trigger.pos.
    ds = _numbered_joint_gripper_dataset()
    # replace the near-binary gripper dim's data with another continuously-moving one
    for ep in ds.episodes:
        ep.action[:, 5] = ep.action[:, 1] * 0.37 + 1.0
        if ep.state is not None:
            ep.state[:, 5] = ep.action[:, 5]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == []


def test_gripper_dims_rejects_a_frozen_numbered_joint_dim():
    # Reproduces the real false positive on PraneethSomisetty1/bimanual-widowxai-
    # handover-cube1: replace the dedicated fixture's gripper candidate (dim 5) with a
    # joint that never moves beyond its own sensor noise (same shape as the real
    # right_joint_5.pos: tiny range, a handful of distinct rounded values). Without the
    # range check, this gets merged into gripper_dims/gripper_chatter_dims the same way
    # the real false positive did; with it, it's correctly rejected.
    ds = _numbered_joint_gripper_dataset()
    for ep in ds.episodes:
        noise = np.resize([0.0, 0.0004, 0.0008, 0.0012, 0.0008, 0.0004], ep.length)
        ep.action[:, 5] = noise
        if ep.state is not None:
            ep.state[:, 5] = noise
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == []
    assert ctx.gripper_chatter_dims == []


def test_gripper_chatter_dims_includes_numbered_joint_sequence_gripper():
    # ctx.gripper_chatter_dims (what check_gripper_chatter actually iterates) was computed
    # from the name-matched gripper_dims *before* DatasetContext.build later merged in a
    # numbered-joint-sequence gripper confirmed from the data (RJ8.pos/LJ8.pos and the other
    # real naming conventions above) -- so a dataset whose gripper has no gripper-related
    # word in its name at all, like every real OpenArm-family dataset found above, could
    # never trigger check_gripper_chatter, even if its gripper actually chattered. This is
    # the deferred follow-up noted in ROADMAP.md for the 2026-12-18 numbered-joint-gripper
    # smoothness fix.
    ds = _numbered_joint_gripper_dataset()
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [5]
    assert ctx.gripper_chatter_dims == [5]


def test_gripper_chatter_detected_on_numbered_joint_sequence_gripper():
    # End-to-end: without the fix above, check_gripper_chatter returns immediately because
    # ctx.gripper_chatter_dims is empty, so real rapid toggling on a numbered-joint-sequence
    # gripper goes completely undetected regardless of how chattery it is.
    ds = _numbered_joint_gripper_dataset()
    s, e = 60, 90
    toggle = np.where(np.arange(e - s) % 2 == 0, -0.6, 0.6)
    chatter_ep = ds.episodes[36]  # the ordinary single-snap episode; replace its snap
    chatter_ep.action[s:e, 5] = 0.6 + toggle
    chatter_ep.state[s:e, 5] = chatter_ep.action[s:e, 5]

    results = {r.episode_index: r for r in evaluate(ds)}
    assert "gripper_chatter" in _checks(results[36])
    assert all("gripper_chatter" not in _checks(r) for i, r in results.items() if i != 36)


def test_gripper_dims_excludes_ee_pose_group_named_with_a_gripper_frame_qualifier():
    # Found on unitreerobotics/G1_Dex1_Hang_Pants: its structured
    # action.left_ee_pose_gripper_base/action.right_ee_pose_gripper_torso sub-features (a
    # continuous end-effector pose *expressed in the gripper's own base/torso frame*, not a
    # gripper actuator) flatten into per-dim names like "left_ee_pose_gripper_base.x"/".roll"
    # -- gripper_dims' bare "gripper" substring search matched all six of these pose-axis
    # dims purely because "gripper" happens to appear in their shared frame-qualifier
    # prefix, not because any of them is a gripper.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "left_ee_pose_gripper_base.x",
        "left_ee_pose_gripper_base.y",
        "left_ee_pose_gripper_base.z",
        "left_ee_pose_gripper_base.roll",
        "left_ee_pose_gripper_base.pitch",
        "gripper",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [5]


def test_smoothness_detects_a_jump_on_an_ee_pose_dim_named_with_a_gripper_frame_qualifier():
    # Same real dataset as above: before this fix, every one of these pose-axis dims was
    # wrongly treated as a gripper dim and excluded from spike/jump detection entirely (its
    # step_p99 set to NaN) -- so a genuine jump on any of them would go completely
    # undetected, not merely miscounted.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "ee_pose_gripper_base.x",
        "ee_pose_gripper_base.y",
        "ee_pose_gripper_base.z",
        "ee_pose_gripper_base.roll",
        "ee_pose_gripper_base.pitch",
        "gripper",
    ]
    results = {r.episode_index: r for r in evaluate(ds)}

    # the genuine, unrelated jump injected on dim 1 ("ee_pose_gripper_base.y") must be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)

    # every ordinary episode (including the gripper's own real snap) stays silent
    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)


def test_gripper_dims_matches_generic_finger_command_names():
    # Found on unitreerobotics/G1_WBT_Brainco_Pickup_Pillow (a Unitree G1 with a BrainCo
    # dexterous hand): its grasp-actuation action dims are named "hand_cmd.finger_0"..
    # "finger_11" -- a bare "finger_<N>" command under a "hand_cmd" group prefix, not
    # "*_hand_joint_*" or "hand_<fingername>". gripper_dims matched none of the existing
    # keywords, so none of these 12 per-finger dims were ever detected.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "hand_cmd.finger_0",
        "hand_cmd.finger_11",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [4, 5]


def test_gripper_dims_matches_fig6d_hand_pose_names():
    # Same real dataset as above: it also logs a vendor-specific 6-DOF hand-pose
    # representation under "left_fig6d"/"right_fig6d", with per-dim suffixes "thumb_oc",
    # "thumb_lat", "index", "middle", "ring" and "little" -- none of which contain "hand_"
    # at all, so none of the five "hand_<finger>" keywords match either.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "right_fig6d.thumb_oc",
        "right_fig6d.little",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [4, 5]


def test_smoothness_ignores_finger_command_snap():
    # Same real dataset as above: 19/20 episodes carried spurious "abrupt action jump(s)"
    # flags (mean score 83.2), every flagged frame on a "hand_cmd.finger_*" or "*_fig6d.*"
    # dim -- each sits at a steady setpoint almost the whole episode and snaps through its
    # own range in 1-3 frames during a deliberate grasp/release, exactly the already-fixed
    # dexterous-hand cases above, just under two more naming conventions.
    ds = _gripper_snap_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "hand_cmd.finger_3"]
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_smoothness_ignores_fig6d_hand_pose_snap():
    # Same real dataset and finding as above, for the other new naming convention.
    ds = _gripper_snap_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "right_fig6d.middle"]
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_gripper_dims_matches_hand_cmd_names():
    # Found on unitreerobotics/G1_WBT_Inspire_Take_Plates_Into_Dishwasher (a Unitree G1
    # with an Inspire dexterous hand): its grasp-actuation action dims are a structured
    # "hand_cmd" sub-feature numbered plainly, "hand_cmd.hand_cmd_0".."hand_cmd_11", with
    # no "finger"/"fig6d"/"hand_<fingername>" word in the name at all, so none of the
    # existing keywords match.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "hand_cmd.hand_cmd_4",
        "hand_cmd.hand_cmd_11",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [4, 5]


def test_smoothness_ignores_hand_cmd_snap():
    # Same real dataset as above: 3 of its 12 "hand_cmd.hand_cmd_*" dims alone caused every
    # one of its first 15 episodes to carry a spurious "abrupt action jump(s)" flag (mean
    # score 83.5 -> 88.8 once excluded, 4 episodes going from flagged to clean), confirmed
    # by inspecting the flagged dim/frame directly: each sits mostly still with occasional
    # fast, large-range finger motion during a grasp, exactly the already-fixed dexterous-
    # hand cases above, just under a fourth naming convention.
    ds = _gripper_snap_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "hand_cmd.hand_cmd_3"]
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_gripper_dims_matches_camelcase_hand_finger_names():
    # Found on n1robotics/G1_Brainco_StackCups_Dataset (a Unitree G1 with a BrainCo
    # dexterous hand): its grasp-actuation action dims are named "kLeftHandThumb",
    # "kLeftHandThumbAux", "kLeftHandIndex", "kLeftHandMiddle", "kLeftHandRing",
    # "kLeftHandPinky" (and the same for "kRight") -- the same per-finger-name convention
    # "hand_thumb"/"hand_index"/etc. already cover, but in CamelCase with no underscore, so
    # a plain "kw in name.lower()" search never matched any of these 12 dims.
    ds = _gripper_snap_dataset()
    ds.action_names = [
        "joint_0",
        "joint_1",
        "joint_2",
        "joint_3",
        "kLeftHandThumb",
        "kRightHandPinky",
    ]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [4, 5]


def test_smoothness_ignores_camelcase_hand_finger_snap():
    # Same real dataset and finding as above: 19/20 episodes carried spurious "abrupt
    # action jump(s)" flags, each a mix of genuine arm-joint jumps and one of these
    # CamelCase hand-finger dims riding alongside (confirmed by printing the flagged
    # dim/frame directly).
    ds = _gripper_snap_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "kLeftHandIndex"]
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(36):
        assert results[i].metrics["jumps"] == 0, (i, results[i].metrics)
        assert "smoothness" not in _checks(results[i]), (i, results[i].flags)

    snap_result = results[36]
    assert snap_result.metrics["jumps"] == 0
    assert "smoothness" not in _checks(snap_result), snap_result.flags

    # a genuine, unrelated jump on a normal joint dim must still be caught
    jump_result = results[37]
    assert jump_result.metrics["jumps"] == 1
    assert "smoothness" in _checks(jump_result)


def test_stale_state(make_dataset):
    specs = clean_specs()
    specs[7] = EpisodeSpec(stale_state_from=(60, 150), seed=7)
    results = _results(make_dataset, specs)

    assert results[7].metrics["stale_state_fraction"] > 0.2
    assert "stale_state" in _checks(results[7])
    assert all("stale_state" not in _checks(r) for i, r in enumerate(results) if i != 7)


def test_stale_state_ignores_a_dataset_wide_low_rate_baseline(make_dataset):
    """A robot whose observation.state publishes slower than the logging fps holds state
    for a frame or two throughout every episode -- a hardware characteristic, not a stale
    read. Found on RoboCOIN/Galbot_G1_bag_table_trash_1: every one of 15 episodes had a
    tight, consistent ~22% stale-state fraction (confirmed correlated across all 38
    action/state dims, not isolated to the chassis), flagging every episode of an otherwise
    clean dataset. A genuinely bad episode (a real localized stale burst on top of that same
    baseline) must still be caught."""
    specs = [
        EpisodeSpec(seconds=8.0 + 0.3 * (i % 4), seed=i, state_hold_every=5) for i in range(12)
    ]
    specs.append(EpisodeSpec(seconds=8.0, seed=99, state_hold_every=5, stale_state_from=(60, 150)))
    results = _results(make_dataset, specs)

    for i in range(12):
        assert "stale_state" not in _checks(results[i]), (i, results[i].metrics, results[i].flags)
    assert "stale_state" in _checks(results[12])


def test_stale_state_ignores_a_dataset_wide_degenerate_state(make_dataset):
    """observation.state can be an unpopulated placeholder, bit-identical across every
    frame of every episode (e.g. shipped as all-zero), while action still moves normally.
    _stale_mask's bit-for-bit repeat test then trivially fires on every frame the action
    happens to be moving -- nothing to do with a real stale sensor read -- the same
    "data never carried this signal" case check_idle's own dataset-wide-constant handling
    already covers, just for the other column. Found scanning lerobot/cmu_franka_exploration_
    dataset: observation.state never varies across the whole dataset, and 89/199 episodes
    were flagged stale_state (several down to score 70.0) purely from this."""
    specs = [
        EpisodeSpec(seconds=8.0, lead_idle_s=lead, seed=i, degenerate_state=True)
        for i, lead in enumerate([0.0] * 6 + [6.5] * 6)
    ]
    results = _results(make_dataset, specs)

    for r in results:
        assert "stale_state" not in _checks(r), (r.episode_index, r.metrics, r.flags)


def test_video_and_metadata_mismatch(make_dataset):
    specs = clean_specs()
    specs[1] = EpisodeSpec(video_span_s=6.0, seed=1)
    specs[4] = EpisodeSpec(meta_length_delta=-12, seed=4)
    results = _results(make_dataset, specs)

    assert "video_sync" in _checks(results[1])
    assert "metadata" in _checks(results[4])


def test_disable_check_suppresses_flags_and_metrics(make_dataset):
    # a dataset with a real sync defect: --disable-check sync must silence it completely,
    # not just hide the flag, so a noisy check can be turned off without polluting the
    # report with metrics for a check the user doesn't trust
    specs = clean_specs()
    specs[6] = EpisodeSpec(state_lag_frames=6, seed=6)
    ds = load_dataset(make_dataset(specs))

    results = evaluate(ds, disabled_checks=frozenset({"sync"}))

    assert all("sync" not in _checks(r) for r in results)
    assert all("sync_lag_frames" not in r.metrics for r in results)


def test_disable_check_leaves_other_checks_running(make_dataset):
    # disabling one check must not affect the (split) metadata/video_sync checks or any
    # other check in the same episode
    specs = clean_specs()
    specs[1] = EpisodeSpec(video_span_s=6.0, seed=1)
    specs[4] = EpisodeSpec(meta_length_delta=-12, seed=4)
    ds = load_dataset(make_dataset(specs))

    results = evaluate(ds, disabled_checks=frozenset({"video_sync"}))

    assert "video_sync" not in _checks(results[1])
    assert "metadata" in _checks(results[4])


def test_fixed_duration_recordings_are_not_length_outliers(make_dataset):
    # same wall-clock length, tiny spread: no episode should be called "aborted"
    specs = [EpisodeSpec(seconds=10, trail_idle_s=1.0 + 0.01 * i, seed=i) for i in range(12)]
    results = _results(make_dataset, specs)
    assert all("length" not in _checks(r) for r in results)


def test_short_active_episode_is_flagged(make_dataset):
    specs = clean_specs()
    specs[9] = EpisodeSpec(seconds=3.0, seed=9)
    results = _results(make_dataset, specs)
    assert "length" in _checks(results[9])


def test_disable_check_length_has_no_episode_half_but_still_works(make_dataset):
    # "length" is only ever emitted by check_relative (there's no EPISODE_CHECKS entry to
    # disable), so it needs its own disabled_checks plumbing through evaluate()
    specs = clean_specs()
    specs[9] = EpisodeSpec(seconds=3.0, seed=9)
    ds = load_dataset(make_dataset(specs))

    results = evaluate(ds, disabled_checks=frozenset({"length"}))

    assert all("length" not in _checks(r) for r in results)


def _moving_episode(idx: int, n_frames: int, task: str | None) -> Episode:
    """A single-dim episode that moves at a constant speed throughout -- no idle at the
    start or end, so ``_active_s`` equals ``duration_s`` exactly and the length check's
    only signal is each episode's own frame count.
    """
    t = np.arange(n_frames)
    action = (0.1 * t)[:, None]
    ep = Episode(index=idx, timestamps=t / FPS, frame_index=t, action=action, state=action.copy())
    ep.task = task
    return ep


def test_length_outlier_scoped_per_task():
    # Found on a real Hub dataset (villekuosmanen/move_objects_multitask, 58 tasks,
    # 140 episodes): its 3-episode "pick up the large pot with both hands and place it
    # on the shelf behind you" task (own episodes 20.5-32.0s of active time) had its
    # longest episode flagged "unusually long" (z=4.4) purely because the other 57
    # tasks are much quicker "pick up X and place it inside the cardboard box" demos
    # that pull the whole-dataset median down to 13.7s -- not a longer recording, that
    # episode is the longest of only 3 peers doing a task that's genuinely slower.
    # Fails without this change (confirmed via `git stash` on just
    # `src/demoqc/checks.py`): every "slow task" episode below is flagged "unusually
    # long" against the "quick task" majority, even though each is an ordinary
    # recording of its own, genuinely slower task.
    quick = [_moving_episode(i, 60 + i, "quick task") for i in range(25)]  # ~2.0-2.8s
    quick_aborted = _moving_episode(25, 12, "quick task")  # a real abort, ~0.4s
    slow = [_moving_episode(26 + i, 360 + 2 * i, "slow task") for i in range(5)]  # ~12s
    slow_long = _moving_episode(31, 600, "slow task")  # genuinely longer, ~20s
    tiny = [_moving_episode(32 + i, 360 + i, "tiny task") for i in range(3)]  # ~12s

    ds = Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[*quick, quick_aborted, *slow, slow_long, *tiny],
    )
    results = {r.episode_index: r for r in evaluate(ds)}

    for i in range(25):
        assert "length" not in _checks(results[i]), (i, results[i].flags)
    assert "length" in _checks(results[25])

    # the "slow task" cluster is systematically slower than "quick task", not
    # individually abnormal -- no false "unusually long" flag dataset-wide
    for i in range(26, 31):
        assert "length" not in _checks(results[i]), (i, results[i].flags)
    # a genuinely longer episode within its own "slow task" peers is still caught
    assert "length" in _checks(results[31])

    # "tiny task" has too few of its own peers (3 < min_length_peers) to judge -- no
    # flag, and no active_z metric either, not a flag suppressed some other way
    for i in range(32, 35):
        assert "active_z" not in results[i].metrics, (i, results[i].metrics)
        assert "length" not in _checks(results[i]), results[i].flags


def test_sync_lag_outlier(make_dataset):
    # every episode's follower tracks the leader with a 1-frame delay, except one that
    # was recorded with a USB latency spike and lags by 6 frames (0.2s at 30fps)
    specs = clean_specs()
    specs[6] = EpisodeSpec(state_lag_frames=6, seed=6)
    results = _results(make_dataset, specs)

    assert results[6].metrics["sync_lag_frames"] == pytest.approx(6, abs=1)
    assert "sync" in _checks(results[6])
    assert all("sync" not in _checks(r) for i, r in enumerate(results) if i != 6)


def test_sync_low_correlation(make_dataset):
    # a recorder bug scrambles observation.state relative to action for one episode
    specs = clean_specs()
    specs[8] = EpisodeSpec(state_decorrelated=True, seed=8)
    results = _results(make_dataset, specs)

    assert results[8].metrics["sync_peak_corr"] < 0.4
    assert "sync" in _checks(results[8])
    assert all("sync" not in _checks(r) for i, r in enumerate(results) if i != 8)


def test_clean_dataset_has_consistent_sync_lag(make_dataset):
    results = _results(make_dataset, clean_specs())
    for r in results:
        assert r.metrics["sync_lag_frames"] == pytest.approx(1, abs=1)
        assert r.metrics["sync_peak_corr"] > 0.8


def test_sync_matches_dims_by_name_when_reordered(make_dataset):
    # observation.state's columns are in a different order than action's (e.g. the
    # recorder enumerates sensors differently per stream); matching dims positionally
    # would compare unrelated joints and see no correlation anywhere
    specs = clean_specs()
    path = make_dataset(specs, state_perm=[5, 1, 2, 3, 4, 0])
    results = evaluate(load_dataset(path))

    for r in results:
        assert r.metrics["sync_lag_frames"] == pytest.approx(1, abs=1)
        assert r.metrics["sync_peak_corr"] > 0.8
        assert "sync" not in _checks(r)


def test_sync_survives_extra_unmatched_action_dim(make_dataset):
    # an action-only "force_sensor" column (no observation.state counterpart) used to make
    # action.shape[1] != state.shape[1] and disable the sync check for the whole dataset
    specs = clean_specs()
    specs[6] = EpisodeSpec(state_lag_frames=6, seed=6)
    path = make_dataset(specs, extra_action_dim=True)
    results = evaluate(load_dataset(path))

    assert results[6].metrics["sync_lag_frames"] == pytest.approx(6, abs=1)
    assert "sync" in _checks(results[6])
    assert all("sync" not in _checks(r) for i, r in enumerate(results) if i != 6)


def _moderate_corr_sync_dataset() -> Dataset:
    """A single-dim dataset where ``observation.state`` is only ever a partial echo of
    ``action`` (mixed with an unrelated motion at a different frequency), so every clean
    episode's peak correlation lands in a tight, moderate 0.3-0.4 band -- mirroring a real
    action encoding (e.g. an absolute target end-effector pose in a different
    representation/frame than observation.state) that never reaches a high correlation
    even with no desync at all. One episode's state is genuinely scrambled (a real
    recorder defect) and must still be caught.
    """
    n = 240  # 8s at FPS
    t = np.arange(n) / FPS
    f1, f2, lag, alpha = 0.6, 1.3, 1, 0.48

    def episode(idx: int, rng: np.random.Generator | None) -> Episode:
        phase1, phase2 = 0.1 * idx, 0.37 + 0.13 * idx
        action = 50.0 * np.sin(2 * np.pi * f1 * t + phase1)
        if rng is not None:
            # a real recorder bug: state is unrelated to action, not a delayed/mixed copy
            state = rng.permutation(action)
        else:
            action_lagged = np.concatenate([np.repeat(action[:1], lag), action[:-lag]])
            indep = 50.0 * np.sin(2 * np.pi * f2 * t + phase2)
            state = alpha * action_lagged + (1 - alpha) * indep
        frame_index = np.arange(n)
        return Episode(
            index=idx,
            timestamps=frame_index / FPS,
            frame_index=frame_index,
            action=action[:, None],
            state=state[:, None],
        )

    episodes = [episode(i, None) for i in range(12)]
    episodes.append(episode(12, np.random.default_rng(0)))
    return Dataset(
        root=Path("."), fps=FPS, codebase_version="v3.0", robot_type=None, episodes=episodes
    )


def test_sync_weak_correlation_needs_a_material_drop_from_baseline():
    # Found by running `demoqc score` against real Hub datasets beyond the existing
    # validation set (`lerobot/LIBERO-Cosmos3`, `lerobot/LIBERO_10-Cosmos3`): 40-60% of
    # episodes carried a "weak correlation" `sync` flag, with peak correlations spread
    # smoothly across a tight 0.30-0.53 band and no separation between any "low" and
    # "high" cluster -- the dataset's own action encoding (an absolute target
    # end-effector pose in a different representation than observation.state) just
    # never reaches a high correlation, the same fixed-absolute-threshold instability
    # already fixed for stale_state/length/ldlj_z.
    results = {r.episode_index: r for r in evaluate(_moderate_corr_sync_dataset())}

    for i in range(12):
        assert results[i].metrics["sync_peak_corr"] < Config().sync_min_peak_corr
        assert "sync" not in _checks(results[i]), (i, results[i].flags)

    # a genuine recorder defect (state unrelated to action) must still be caught
    scrambled = results[12]
    assert scrambled.metrics["sync_peak_corr"] < 0.1
    assert "sync" in _checks(scrambled)


def test_sync_short_episode_does_not_produce_an_impossible_correlation():
    # Found by running `demoqc score` against a real Hub dataset beyond the existing
    # validation set (`IPEC-COMMUNITY/kuka_lerobot`, 10 fps, many ~1s episodes): several
    # short episodes' `sync` flag printed "r=-2.00" -- a Pearson correlation outside the
    # mathematically possible [-1, 1] range -- alongside a `RuntimeWarning: invalid value
    # encountered in divide`. Root cause: `check_sync`'s own `ep.length < 10` floor admits
    # an episode whose velocity series (one frame shorter, from `np.diff`) has only 9
    # frames -- too short for `_best_lag`'s inner `len(at) < 10` floor at *every* lag in
    # its search window, so the loop never updated `best_corr`'s initial sentinel and it
    # leaked out unmodified as the "measured" correlation. The same sentinel, pulled in by
    # `_sync_corr_baseline` from every episode this short, drags a dataset's median
    # baseline down toward that impossible value -- demonstrated below by a baseline that
    # would otherwise suppress the flag on a genuinely desynced episode.
    n_long, length_long = 8, 8 * FPS
    t = np.arange(length_long) / FPS

    def clean_long(idx: int) -> Episode:
        action = 50.0 * np.sin(2 * np.pi * 0.6 * t + 0.1 * idx)
        state = np.concatenate([action[:1], action[:-1]])  # tracks action with a 1-frame lag
        frame_index = np.arange(length_long)
        return Episode(
            index=idx,
            timestamps=frame_index / FPS,
            frame_index=frame_index,
            action=action[:, None],
            state=state[:, None],
        )

    def short(idx: int) -> Episode:
        length = 10  # right at check_sync's own `ep.length < 10` floor
        action = 50.0 * np.sin(2 * np.pi * 0.6 * np.arange(length) / FPS + 0.2 * idx)
        state = np.concatenate([action[:1], action[:-1]])  # same clean 1-frame lag, just short
        frame_index = np.arange(length)
        return Episode(
            index=idx,
            timestamps=frame_index / FPS,
            frame_index=frame_index,
            action=action[:, None],
            state=state[:, None],
        )

    def scrambled(idx: int) -> Episode:
        action = 50.0 * np.sin(2 * np.pi * 0.6 * t + 0.3)
        state = np.random.default_rng(0).permutation(action)  # a real recorder defect
        frame_index = np.arange(length_long)
        return Episode(
            index=idx,
            timestamps=frame_index / FPS,
            frame_index=frame_index,
            action=action[:, None],
            state=state[:, None],
        )

    episodes = [clean_long(i) for i in range(n_long)]
    episodes += [short(n_long + i) for i in range(6)]
    episodes.append(scrambled(n_long + 6))
    ds = Dataset(
        root=Path("."), fps=FPS, codebase_version="v3.0", robot_type=None, episodes=episodes
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        results = {r.episode_index: r for r in evaluate(ds)}

    # too short to measure a correlation at all -- no bogus metric, no flag off a sentinel
    for i in range(n_long, n_long + 6):
        assert "sync_peak_corr" not in results[i].metrics
        assert "sync" not in _checks(results[i])

    # the sentinel must not have dragged the dataset's own baseline toward -2.0
    for i in range(n_long):
        assert results[i].metrics["sync_peak_corr"] > 0.8

    # with a sane baseline, the genuinely desynced episode is still caught
    scrambled_result = results[n_long + 6]
    assert scrambled_result.metrics["sync_peak_corr"] < 0.3
    assert "sync" in _checks(scrambled_result)


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_camera_dead(make_dataset, version):
    # one episode's camera stats are near-black for the whole episode: a disconnected
    # camera or a lens cap left on, caught from metadata alone (no video ever opened)
    specs = clean_specs()
    specs[4] = EpisodeSpec(camera_dead=True, seed=4)
    results = evaluate(load_dataset(make_dataset(specs, version=version)))

    assert "camera" in _checks(results[4])
    assert results[4].metrics["camera_dead_count"] == 1
    assert all("camera" not in _checks(r) for i, r in enumerate(results) if i != 4)


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_camera_dead_in_every_episode_is_not_flagged(make_dataset, version):
    # one camera (e.g. an IR stream never populated for this recording setup) is near-black
    # in *every* episode of the whole dataset, while a second camera is fine throughout --
    # found on a real Hub dataset (unitreerobotics/G1_Dex1_Assembling_Motor): the dead
    # camera isn't a per-episode disconnection (there's no single episode to fix), so it
    # shouldn't be flagged as one
    specs = [EpisodeSpec(camera_dead=True, seed=i) for i in range(12)]
    results = evaluate(load_dataset(make_dataset(specs, version=version, second_camera=True)))

    assert all("camera" not in _checks(r) for r in results)
    assert all("camera_dead_count" not in r.metrics for r in results)


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_camera_dead_in_every_episode_still_flags_if_every_camera_is_dead(make_dataset, version):
    # if *every* camera in the dataset is dead in every episode, that's a real, dataset-wide
    # video failure worth surfacing loudly, not one unused sensor to silently exclude
    specs = [EpisodeSpec(camera_dead=True, camera2_dead=True, seed=i) for i in range(12)]
    results = evaluate(load_dataset(make_dataset(specs, version=version, second_camera=True)))

    assert all("camera" in _checks(r) for r in results)
    assert all(r.metrics["camera_dead_count"] == 2 for r in results)


def test_gripper_chatter(make_dataset):
    # the operator rapidly double-taps the gripper for half a second: an anxious squeeze,
    # not a deliberate open/close
    specs = clean_specs()
    specs[3] = EpisodeSpec(gripper_chatter_at=(100, 115), seed=3)
    results = _results(make_dataset, specs)

    assert results[3].metrics["gripper_toggles_per_window"] >= 4
    assert "gripper_chatter" in _checks(results[3])
    assert all("gripper_chatter" not in _checks(r) for i, r in enumerate(results) if i != 3)


def _dexterous_finger_jitter_dataset() -> Dataset:
    """A ``hand_index``-named dim that only ever makes small, continuous positional
    adjustments (a dexterous hand's fine motor control, not a two-position gripper snap),
    matching the real ``unitreerobotics/G1_Dex3_Pouring_Dataset``'s
    ``kLeftHandIndex0``/``kLeftHandMiddle0`` finger joints: dataset-wide range ~0.03 rad,
    comparable to its own frame-to-frame sensor noise, so the span-derived hysteresis band
    is no wider than ordinary jitter and crosses it repeatedly with no deliberate open/close
    ever happening.
    """
    n = 300
    rng = np.random.default_rng(2)
    t = np.arange(n)
    arm = 20.0 * np.sin(2 * np.pi * 0.3 * t[:, None] / n) * np.ones((1, 4))
    finger = 0.18 + 0.012 * np.sin(2 * np.pi * 6.0 * t / FPS) + rng.normal(0, 0.001, n)
    action = np.concatenate([arm, finger[:, None]], axis=1)
    ep = Episode(index=0, timestamps=t / FPS, frame_index=t, action=action, state=action.copy())
    return Dataset(
        root=Path("."),
        fps=float(FPS),
        codebase_version="v3.0",
        robot_type=None,
        episodes=[ep],
        action_names=["joint_0", "joint_1", "joint_2", "joint_3", "hand_index0"],
    )


def test_gripper_chatter_ignores_a_dexterous_finger_dominated_by_its_own_jitter():
    # Without the band/noise-ratio check, this dim's whole-episode span (~0.03 rad) clears
    # the "barely moved" bar, so check_gripper_chatter runs its hysteresis counter on a
    # band (~0.004 rad) that's narrower than the finger's own per-frame noise -- every
    # small wiggle counts as a toggle. Fails without the fix (confirmed via `git stash` on
    # just checks.py: 13 toggles, flagged).
    ds = _dexterous_finger_jitter_dataset()
    results = evaluate(ds)
    assert "gripper_chatter" not in _checks(results[0])


def test_gripper_chatter_detected_with_grouped_feature_names(make_dataset):
    # Real ALOHA-format datasets store action/observation.state "names" as a dict grouping
    # all dims under one motor-group key, not a flat list (see
    # test_dataset.test_grouped_feature_names_are_flattened for the full root cause). Before
    # flattening it, DatasetContext.gripper_dims searched the dict's *keys* ("motors") for
    # "gripper", found nothing, and gripper_chatter silently never fired on any such
    # dataset -- exactly the real-world teleoperated grippers it exists to catch.
    specs = clean_specs()
    specs[3] = EpisodeSpec(gripper_chatter_at=(100, 115), seed=3)
    path = make_dataset(specs, grouped_names=True)
    results = evaluate(load_dataset(path))

    assert results[3].metrics["gripper_toggles_per_window"] >= 4
    assert "gripper_chatter" in _checks(results[3])
    assert all("gripper_chatter" not in _checks(r) for i, r in enumerate(results) if i != 3)


def test_gripper_chatter_detected_with_wrapped_feature_names(make_dataset):
    # Real dataset flex-pi/self_repair_gripper_dagger stores action/observation.state
    # "names" as the flat per-dim list wrapped in an extra outer list ([[...]], see
    # test_dataset.test_wrapped_feature_names_are_flattened for the full root cause).
    # Before flattening it, DatasetContext.gripper_dims iterated that single "dim" (whose
    # "name" is the whole 6-element list) and crashed on `name.lower()` -- so this dataset
    # couldn't be scored at all, not even silently miscalibrated.
    specs = clean_specs()
    specs[3] = EpisodeSpec(gripper_chatter_at=(100, 115), seed=3)
    path = make_dataset(specs, wrapped_names=True)
    results = evaluate(load_dataset(path))

    assert results[3].metrics["gripper_toggles_per_window"] >= 4
    assert "gripper_chatter" in _checks(results[3])
    assert all("gripper_chatter" not in _checks(r) for i, r in enumerate(results) if i != 3)


def test_sync_matches_all_dims_with_grouped_feature_names(make_dataset):
    # Same root cause as the gripper_chatter case above: with "names" as an unflattened
    # dict ({"motors": [...]}), _match_sync_dims read it via enumerate()/`in`, which only
    # sees the dict's one key ("motors") as if it were a single dim 0 -- pairing away all
    # other real dims instead of matching all 6 by name. Assert directly on the matched
    # dim indices (the actual root cause) rather than through the correlation heuristic,
    # since a single-dim match can coincidentally still look "synced enough" to pass the
    # heuristic-level test above.
    from demoqc.checks import Config, DatasetContext

    path = make_dataset(clean_specs(2), grouped_names=True)
    ctx = DatasetContext.build(load_dataset(path), Config())

    assert ctx.sync_dims == (list(range(6)), list(range(6)))


def test_integrity_flags_nonfinite_action(make_dataset):
    # a sensor glitch or corrupted write leaves a NaN in one frame's action
    specs = clean_specs()
    specs[5] = EpisodeSpec(nan_action_at=[50], seed=5)
    results = _results(make_dataset, specs)

    flags = [f for f in results[5].flags if f.check == "integrity"]
    assert len(flags) == 1
    assert flags[0].severity == "error"
    assert "action" in flags[0].message
    assert all("integrity" not in _checks(r) for i, r in enumerate(results) if i != 5)


def test_integrity_flags_nonfinite_state(make_dataset):
    specs = clean_specs()
    specs[2] = EpisodeSpec(nan_state_at=[30, 31], seed=2)
    results = _results(make_dataset, specs)

    flags = [f for f in results[2].flags if f.check == "integrity"]
    assert len(flags) == 1
    assert "observation.state" in flags[0].message
    assert all("integrity" not in _checks(r) for i, r in enumerate(results) if i != 2)


def test_nan_in_one_episode_does_not_disable_checks_on_others(make_dataset):
    # DatasetContext.build used to compute action_scale with plain np.percentile/.std,
    # which propagate NaN across an entire column: a single bad frame in one episode's
    # gripper dim silently set action_scale[gripper] to NaN for the *whole dataset*,
    # disabling gripper_chatter (which requires a finite scale) on every episode, not
    # just the corrupted one.
    specs = clean_specs()
    specs[0] = EpisodeSpec(nan_gripper_at=[50], seed=0)
    specs[3] = EpisodeSpec(gripper_chatter_at=(100, 115), seed=3)
    results = _results(make_dataset, specs)

    assert "integrity" in _checks(results[0])
    assert "gripper_chatter" in _checks(results[3])


def test_gripper_chatter_dims_excludes_vr_trigger_when_an_actuator_dim_exists():
    # Found on unitreerobotics/G1_Dex1_Arrange_Surgical_Kits: it logs both a VR
    # controller's "trigger"/"squeeze" command axis and the actual
    # "left_gripper.gripper_pos"/"right_gripper.gripper_pos" actuator reading side by
    # side. gripper_dims matches both by name; gripper_chatter_dims (what
    # check_gripper_chatter actually iterates) should keep only the actuator reading,
    # since it's the direct evidence of what the gripper did.
    ds = _gripper_snap_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "gripper"]
    ds.action_names.append("right_trigger")
    for ep in ds.episodes:
        extra = np.zeros((ep.length, 1))
        ep.action = np.concatenate([ep.action, extra], axis=1)
        ep.state = np.concatenate([ep.state, extra], axis=1)
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_dims == [5, 6]
    assert ctx.gripper_chatter_dims == [5]


def test_gripper_chatter_dims_falls_back_to_the_control_axis_without_an_actuator_dim():
    # Same as BitRobot/HIW-500-LeRobot: with no literal gripper/hand-joint reading at
    # all, the VR controller's trigger/squeeze axis is the only gripper-equivalent
    # signal available, so it must still be used.
    ds = _gripper_snap_dataset()
    ds.action_names = ["joint_0", "joint_1", "joint_2", "joint_3", "left_trigger", "right_squeeze"]
    ctx = DatasetContext.build(ds, Config())
    assert ctx.gripper_chatter_dims == ctx.gripper_dims == [4, 5]


def test_gripper_chatter_ignores_vr_trigger_noise_but_still_catches_real_chatter(make_dataset):
    # Found on unitreerobotics/G1_Dex1_Arrange_Surgical_Kits: 16/20 episodes carried a
    # `gripper_chatter` flag, every single one on the VR controller's
    # "gripper_controls.left_trigger"/"right_trigger"/"left_squeeze"/"right_squeeze" axes
    # -- never on "left_gripper.gripper_pos"/"right_gripper.gripper_pos", the actual
    # actuator position logged right alongside them. Printing the raw values found the
    # cause: the trigger axis held its commanded extreme (e.g. fully squeezed) but dipped
    # briefly -- a few frames, never close to the opposite extreme -- several times in a
    # row, while the matching gripper_pos barely reacted and kept moving smoothly in one
    # direction the whole time. check_gripper_chatter's hysteresis band only requires
    # crossing the midpoint, not reaching either real extreme, so those glitches landing
    # within one second counted as genuine rapid toggling even though the gripper itself
    # never moved. A dataset's real gripper acting up for real must still be caught.
    specs = clean_specs()
    specs[7] = EpisodeSpec(gripper_chatter_at=(100, 115), seed=7)  # real chatter on "gripper"
    ds = load_dataset(make_dataset(specs))
    ds.action_names = [*ds.action_names, "right_trigger"]
    for i, ep in enumerate(ds.episodes):
        trigger = np.full(ep.length, 10.0)
        if i == 3:
            # a handful of brief, partial dips clustered within 1s -- never near 0, the
            # gripper's own true "closed" extreme
            for k in range(4):
                s = 100 + k * 6
                trigger[s : s + 2] = 3.0
        trigger_col = trigger[:, None]
        ep.action = np.concatenate([ep.action, trigger_col], axis=1)
        ep.state = np.concatenate([ep.state, trigger_col], axis=1)
    results = {r.episode_index: r for r in evaluate(ds)}

    assert "gripper_chatter" not in _checks(results[3]), results[3].flags
    assert "gripper_chatter" in _checks(results[7])
    assert all("gripper_chatter" not in _checks(r) for i, r in results.items() if i not in (3, 7))


def test_gripper_chatter_ignores_a_frozen_unused_side_gripper_but_still_catches_real_chatter(
    make_dataset,
):
    # Found on RoboCOIN/AI2_Alphabot_2_pick_stirring_rod (a single-arm task on a dual-arm
    # robot): 13/20 episodes carried a `gripper_chatter` flag on `left_gripper_open`, a raw
    # actuator reading that never left {1004, 1005} across any of the 20 episodes loaded --
    # pure sensor-quantization noise on a gripper this task never actuates -- while
    # `right_gripper_open` (the arm actually doing the pick) ranged over 61-1004 with 400+
    # distinct values. See check_gripper_chatter's docstring for why the per-episode
    # "barely moved" exclusion can't catch this (it compares against this same dim's own
    # dataset-wide scale, which degenerates to the same tiny order as the noise itself) and
    # why `_unused_side_dims` (already built for the matching frozen arm/eef dims) is the
    # right exclusion to extend here.
    specs = clean_specs()
    specs[7] = EpisodeSpec(gripper_chatter_at=(100, 115), seed=7)  # real chatter, right side
    ds = load_dataset(make_dataset(specs))
    ds.action_names = [f"right_{n}" for n in ds.action_names]
    rng = np.random.default_rng(1)
    for ep in ds.episodes:
        n = ep.length
        left_joints = 0.0003 * rng.normal(0, 1, (n, 4))
        left_gripper = np.full(n, 1000.0)
        # sensor-quantization jitter: the real dataset's left_gripper_open never left
        # {1004, 1005} on any episode -- a single-count flip is this dim's entire range,
        # yet it crosses the hysteresis band on every flip since the band is a fraction of
        # that same tiny range. Isolated single-frame blips (not one sustained run) so
        # each one is its own rise+fall pair of hysteresis edges, the way real sensor
        # quantization noise looks.
        for s in range(60, 78, 3):
            left_gripper[s] = 1000.6
        extra = np.concatenate([left_joints, left_gripper[:, None]], axis=1)
        ep.action = np.concatenate([ep.action, extra], axis=1)
        ep.state = np.concatenate([ep.state, extra], axis=1)
    ds.action_names += [
        "left_joint_0",
        "left_joint_1",
        "left_joint_2",
        "left_joint_3",
        "left_gripper",
    ]

    results = {r.episode_index: r for r in evaluate(ds)}
    assert "gripper_chatter" in _checks(results[7])
    assert all("gripper_chatter" not in _checks(r) for i, r in results.items() if i != 7)


def _gripper_dim_with_scripted_release_tail(n: int, seed: int) -> np.ndarray:
    """A gripper trace with one ordinary early grasp (open, hold, close) followed, a few
    frames before the episode's own last frame, by a two-stage open-close-open-close
    "put it down and let go" gesture -- the same shape every episode of a synthetic
    dataset built from this shares, with a couple of frames of per-episode jitter in
    exactly where it starts, mirroring real recorder timing variance."""
    rng = np.random.default_rng(seed)
    pos = np.zeros(n)
    pos[40:55] = np.linspace(0, 40, 15)
    pos[55:70] = np.linspace(40, 0, 15)
    tail = np.concatenate(
        [
            np.linspace(0, 35, 5),
            np.linspace(35, 0, 5),
            np.linspace(0, 30, 5),
            np.linspace(30, 0, 5),
        ]
    )
    jitter = int(rng.integers(0, 3))
    start = n - len(tail) - jitter
    pos[start : start + len(tail)] = tail
    return pos


def test_gripper_chatter_ignores_a_shared_scripted_release_gesture_but_still_catches_real_chatter(
    make_dataset,
):
    # Found on murobotics/handumi-towel-piper-562-640 (a bimanual towel-folding task, via
    # list_datasets(filter="LeRobot", search="piper")): 137/562 episodes carried a
    # gripper_chatter flag on right_gripper. Direct inspection found the same two-stage
    # open-close-open-close "put the towel down and let go" gesture in every episode,
    # always within a few seconds of the episode's own last frame -- only some happened
    # to have both sub-events land inside the 1.0s counting window, purely from
    # per-episode timing variance in exactly when that gesture starts. See
    # _dataset_wide_gripper_release_tail_dims. Episodes are long enough (20s+) to leave
    # room for a genuine, non-recurring chatter burst well clear of gripper_chatter_tail_s.
    specs = [EpisodeSpec(seconds=20.0 + 0.3 * (i % 4), seed=i) for i in range(12)]
    ds = load_dataset(make_dataset(specs))
    for i, ep in enumerate(ds.episodes):
        tail = _gripper_dim_with_scripted_release_tail(ep.length, seed=i)
        ep.action[:, GRIPPER_DIM] = tail
        ep.state[:, GRIPPER_DIM] = tail
    # episode 7 also has its own, non-recurring chatter burst well clear of both the
    # early grasp and the shared tail -- a real anxious squeeze must still be caught
    toggle = np.where(np.arange(15) % 2 == 0, 0.0, 40.0)
    ds.episodes[7].action[150:165, GRIPPER_DIM] = toggle
    ds.episodes[7].state[150:165, GRIPPER_DIM] = toggle

    results = {r.episode_index: r for r in evaluate(ds)}
    assert "gripper_chatter" in _checks(results[7])
    assert all("gripper_chatter" not in _checks(r) for i, r in results.items() if i != 7)
