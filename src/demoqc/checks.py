"""Per-episode quality checks.

Every check is computed relative to a :class:`DatasetContext` built from the whole
dataset, so thresholds adapt to the robot's units and the operator's typical speed
instead of being hard-coded per embodiment. Thresholds were calibrated on public
LeRobot datasets (``lerobot/svla_so101_pickplace``, ``lerobot/pusht``).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import get_type_hints

import numpy as np

from demoqc.dataset import Dataset, Episode

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ERROR, WARN, INFO = "error", "warn", "info"


def _coerce(expected: type, value: object, where: str) -> float | int:
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}: expected an integer, got {value!r}")
        return value
    raise ValueError(f"{where}: unsupported config field type {expected!r}")  # pragma: no cover


@dataclass
class Config:
    gap_factor: float = 1.5  # a timestep > gap_factor / fps is a gap
    idle_fraction_of_p75: float = 0.1  # idle if speed < this * dataset 75th-pct speed
    idle_smoothing_s: float = 0.2
    trim_pad_s: float = 0.25  # context kept around trimmed idle
    min_trimmable_idle_s: float = 1.0
    max_idle_fraction: float = 0.4
    max_pause_s: float = 3.0
    spike_factor: float = 6.0  # step > spike_factor * dataset p99 step
    stale_state_max_fraction: float = 0.1  # flag if an episode's stale-state fraction exceeds
    # the dataset's own baseline (DatasetContext.stale_state_baseline) by more than this
    outlier_z: float = 3.5
    min_relative_length_diff: float = 0.25
    min_length_peers: int = 5  # the "unusually short/long" length comparison needs at
    # least this many episodes in the same task's own peer group (one group, i.e. the
    # whole dataset, when it carries no per-episode task string) before trusting that
    # group's own median/MAD -- see check_relative
    jerk_z: float = -3.0
    min_ldlj_diff: float = 1.0  # jerkier-than-peers also needs an LDLJ gap from the median
    # of at least this many nats (~2.7x the underlying jerk integral) -- guards against a
    # z-score inflated by a tiny MAD when most episodes share a near-identical motion
    min_ldlj_peers: int = 10  # jerkier-than-peers needs at least this many episodes with a
    # valid LDLJ, not just 5 -- with only 5-6 peers the median/MAD can still be a near-exact
    # fit to everything but the one outlier, so a value that's actually common once more
    # episodes are loaded (e.g. via --max-episodes) gets an extreme, sample-size-dependent
    # z-score instead of a stable one; see check_relative
    sync_max_lag_s: float = 0.5  # search window for action/state cross-correlation
    sync_min_peak_corr: float = 0.4  # below this, the lag estimate is unreliable
    sync_corr_min_drop: float = 0.25  # once a dataset has a reliable baseline peak correlation
    # (DatasetContext.sync_corr_baseline), a "weak correlation" flag also needs the episode's
    # own peak correlation to fall at least this far below it -- see check_sync
    sync_lag_outlier_frames: float = 2.0  # flag if an episode's lag differs from the median by more
    dedupe_resample_len: int = 50  # points each trimmed action trajectory is resampled to
    dedupe_z: float = 3.0  # near-duplicate if nn distance < median nn distance - this * MAD
    gripper_active_frac: float = 0.5  # episode's gripper range must exceed this * dataset scale
    gripper_hysteresis_frac: float = 0.15  # fraction of the episode's own range, debounces noise
    gripper_chatter_window_s: float = 1.0  # sliding window toggles are counted over
    gripper_chatter_min_toggles: int = (
        4  # that many open/close transitions in the window is chatter
    )
    gripper_chatter_band_noise_ratio: float = 8.0  # the hysteresis band (see
    # gripper_hysteresis_frac) must be at least this many times the dim's own median
    # frame-to-frame step in this episode, or the band is too tight relative to ordinary
    # sensor jitter to debounce reliably -- see check_gripper_chatter
    gripper_chatter_tail_s: float = 6.0  # window at the end of the episode checked for a
    # recurring scripted release gesture -- see _dataset_wide_gripper_release_tail_dims
    gripper_chatter_tail_min_frac: float = 0.9  # that many toggling episodes must have the
    # burst land in the final gripper_chatter_tail_s seconds before it's treated as a
    # dataset-wide release gesture rather than per-episode chatter
    camera_dark_mean_max: float = 0.03  # pixel mean below this (0-1 scale) is near-black
    camera_dark_std_max: float = 0.02  # pixel std below this means almost no variation either
    video_decode_max_samples: int = 20  # frames sampled per camera when --decode-video is used
    video_dark_run_min_frac: float = 0.15  # fraction of sampled frames that must be dark to flag
    video_freeze_max_abs_diff: float = 0.03  # largest per-block thumbnail diff (0-1) still "frozen"
    angular_wrap_tol: float = 0.05  # float slack past +-pi an "angular" dim's values may still hit
    angular_wrap_reach: float = 0.3  # how close to +-pi a dim must get to count as wrapping
    angular_pair_cancel_frac: float = 0.25  # gimbal-lock: x/z step cancels if their combined
    # step is below this fraction of each axis's own step
    smoothness_dim_outlier_z: float = 4.0  # exclude a dim from spike/jump detection if
    # log(step_p99) is this many robust MADs from the dataset's other action dims' own
    # median -- a joint/axis the task barely ever moves, so step_p99 reflects only noise
    unused_side_scale_ratio: float = 100.0  # exclude a bimanual robot's whole "left"/
    # "right" side from spike/jump detection if every one of its dims' own robust scale is
    # at least this many times smaller than its named counterpart on the other side -- see
    # _exclude_unused_side_dims
    smoothness_ramp_gap_frames: int = 10  # bridge a same-direction gap of up to this many
    # frames between two big-step frames on the same dim before counting runs -- frame-to-
    # frame noise mid-ramp shouldn't split one continuous motion into many "jumps"
    start_transient_window_frames: int = 5  # a dim's step in the first N frames of the
    # episode -- the one span every episode can be compared at regardless of its own
    # length -- counts as a dataset-wide scripted-reset transient, not a per-episode
    # defect, once it's "big" there in at least start_transient_min_frac of the episodes
    start_transient_min_frac: float = 0.9  # see start_transient_window_frames; see also
    # _dataset_wide_start_transient_dims
    start_frame_glitch_min_frac: float = 0.5  # a big step on *some* action dim at the
    # very first step of the episode (step-index 0 only, not a window), in at least this
    # fraction of episodes, is a dataset-wide first-sample glitch (e.g. a state estimator
    # that hasn't converged yet) even when it's a different dim each time -- see
    # _dataset_wide_start_frame_glitch. Lower than start_transient_min_frac since the
    # defect this catches is specifically one where no single dim ever gets hit often
    # enough on its own to clear that higher per-dim bar.
    end_frame_glitch_tail_s: float = 4.0  # a big step on *some* action dim (a different
    # one each time) somewhere in the final this-many seconds of the episode -- a time
    # window, not a frame count, since an end-of-recording reset takes a variable number of
    # frames to settle depending on how fast it happens -- counts as a dataset-wide
    # controller-release glitch, not a per-episode defect, once it happens in at least
    # end_frame_glitch_min_frac of the episodes; mirrors start_frame_glitch_min_frac,
    # anchored to the end instead of step-index 0 -- see _dataset_wide_end_frame_glitch
    end_frame_glitch_min_frac: float = 0.5  # see end_frame_glitch_tail_s. Lower than
    # start_transient_min_frac for the same reason start_frame_glitch_min_frac is: the
    # defect this catches is specifically one where no single dim ever gets hit often
    # enough on its own to clear that higher per-dim bar.
    shared_value_prefix_tol: float = 1e-3  # a dim's leading run of frames counts as a
    # dataset-wide shared (scripted) trajectory prefix if its raw value stays within this
    # fraction of the dim's own scale across start_transient_min_frac of the episodes --
    # see _dataset_wide_shared_value_prefix_frames
    quaternion_norm_tol: float = 0.05  # a candidate group of 4 action dims (by feature name)
    # is only trusted as a real unit quaternion if its dataset-wide sum-of-squares stays
    # within this of 1.0 -- rejects a false grouping from naming coincidence alone
    rotvec_norm_tol: float = 0.05  # a candidate x/y/z rotation-vector group (by feature name)
    # is only trusted as a real axis-angle representation if its dataset-wide combined norm
    # never exceeds pi by more than this
    rotvec_pi_reach: float = 0.3  # the group's combined norm must also get at least this
    # close to pi somewhere in the dataset -- otherwise the trajectory never visits the
    # singularity this fix guards and the group is left alone
    rotvec_pi_tol: float = 0.3  # a sign-flip jump is only cancelled when both frames' own
    # combined norm is within this of pi
    rotvec_cancel_frac: float = 0.25  # cancels if the *flipped* distance between consecutive
    # frames is below this fraction of the raw (unflipped) distance
    numbered_joint_group_min_size: int = 5  # a name matching <prefix><joint|motor|j><number>
    # only produces a numbered-joint gripper candidate (see
    # _numbered_joint_last_dim_candidates) if its contiguous sequence has at least this
    # many members -- a real multi-joint arm, not a coincidental one-off name
    numbered_joint_gripper_max_unique: int = 8  # a numbered-joint candidate is only
    # confirmed as a gripper if it takes at most this many distinct (rounded) values
    # across the whole dataset -- see _is_near_binary_numbered_joint_dim
    numbered_joint_gripper_min_range: float = 0.1  # radians; a numbered-joint candidate
    # must also move at least this much across the whole dataset, so a joint that
    # barely moves at all (its few distinct values are sensor/rounding noise around one
    # resting position, not a deliberate snap across its open/closed range) isn't
    # mistaken for a gripper -- see _is_near_binary_numbered_joint_dim

    def with_overrides(self, values: dict[str, object], source: str = "--config") -> Config:
        """Return a copy with ``values`` applied, validating keys and types.

        Every key must name an existing field (a typo or a renamed field fails loudly
        instead of being silently ignored) and every value must match that field's type
        (all fields are ``float`` or ``int``).
        """
        hints = get_type_hints(type(self))
        known = {f.name for f in fields(self)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"{source}: unknown config key(s): {', '.join(unknown)}")
        changes = {k: _coerce(hints[k], v, f"{source}: {k}") for k, v in values.items()}
        return replace(self, **changes)

    @classmethod
    def from_file(cls, path: str | Path) -> Config:
        """Load threshold/penalty overrides from a TOML file (see README for keys)."""
        try:
            with open(path, "rb") as f:
                data = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"{path}: invalid TOML: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a table of config keys")
        return cls().with_overrides(data, source=str(path))


@dataclass
class Flag:
    check: str
    severity: str
    message: str
    penalty: float = 0.0


@dataclass
class EpisodeResult:
    episode_index: int
    length: int
    duration_s: float
    task: str | None
    metrics: dict[str, float] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)
    trim: tuple[int, int] | None = None  # suggested [start, end) frame range

    @property
    def score(self) -> float:
        return float(max(0.0, 100.0 - sum(f.penalty for f in self.flags)))


def _match_sync_dims(
    action_names: list[str] | None,
    state_names: list[str] | None,
    action_width: int | None,
    state_width: int | None,
) -> tuple[list[int], list[int]] | None:
    """Pair up action and observation.state dims to cross-correlate for the sync check.

    Matches by feature name when both streams have names, so a reordered or extra dim
    (e.g. an added sensor) doesn't disable the check; falls back to comparing same-width
    streams positionally when names aren't available.
    """
    if action_names and state_names:
        state_pos = {name: i for i, name in enumerate(state_names) if name}
        pairs = [(i, state_pos[name]) for i, name in enumerate(action_names) if name in state_pos]
        if not pairs:
            return None  # names present but nothing in common; don't guess positionally
        a_idx, s_idx = zip(*pairs, strict=True)
        return list(a_idx), list(s_idx)
    if action_width is None or state_width is None or action_width != state_width:
        return None
    return list(range(action_width)), list(range(state_width))


@dataclass
class DatasetContext:
    fps: float
    action_scale: np.ndarray | None  # robust std per action dim
    step_p99: np.ndarray | None  # 99th pct |delta action| per dim, in scaled units
    idle_speed: float  # speed threshold, scaled units / s
    gripper_dims: list[int] = field(default_factory=list)  # action dims named per
    # _GRIPPER_NAME_KEYWORDS ("*gripper*", or a VR-teleop controller's "*trigger*"/"*squeeze*")
    gripper_chatter_dims: list[int] = field(default_factory=list)  # subset of gripper_dims
    # actually used by check_gripper_chatter -- see _gripper_chatter_dims
    gripper_release_tail_dims: frozenset[int] = frozenset()  # gripper_chatter_dims members
    # whose toggle edges in the final gripper_chatter_tail_s seconds of the episode are
    # excluded from the chatter window count -- a recorder's/task's own scripted release
    # gesture at the end of nearly every episode, not per-episode anxious chatter -- see
    # _dataset_wide_gripper_release_tail_dims
    velocity_dims: list[int] = field(default_factory=list)  # action dims that are a
    # commanded rate/velocity rather than a position/pose -- see _is_velocity_command_dim
    sync_dims: tuple[list[int], list[int]] | None = None  # matched (action, state) dim indices
    angular_dims: np.ndarray | None = None  # action dims that wrap as a radian angle in [-pi, pi]
    angular_pairs: list[tuple[int, int]] = field(default_factory=list)  # x/z axis dim pairs of
    # the same Euler-angle rotation triple, which can trade off at a gimbal-lock singularity
    quaternion_groups: list[tuple[int, int, int, int]] = field(default_factory=list)  # groups of
    # 4 action dims (w, x, y, z) that together form a unit quaternion -- see
    # _quaternion_action_groups
    half_quaternion_groups: list[tuple[int, int, float]] = field(default_factory=list)  # (w, a,
    # scale) pairs of action dims that together form a *half* unit quaternion (a single-axis
    # rotation, e.g. a wheeled base's yaw) -- see _half_quaternion_action_groups
    rotation_vector_groups: list[tuple[int, int, int]] = field(default_factory=list)  # groups
    # of 3 action dims (x, y, z) that together form an axis-angle rotation vector, whose sign
    # can flip outright at the theta=pi singularity -- see _rotation_vector_groups
    start_transient_dims: np.ndarray | None = None  # action dims whose very first step is
    # "big" in nearly every episode of the dataset -- a scripted/simulated policy resetting
    # to the same pose before each recording, not an individual demo's jerky start -- see
    # _dataset_wide_start_transient_dims
    start_frame_glitch: bool = False  # whether *some* action dim (a different one each
    # time) has a big step at the episode's very first step in enough episodes to be a
    # dataset-wide first-sample glitch rather than per-episode jerkiness -- see
    # _dataset_wide_start_frame_glitch
    end_frame_glitch: bool = False  # whether *some* action dim (a different one each time)
    # has a big step somewhere in the final end_frame_glitch_tail_s seconds in enough
    # episodes to be a dataset-wide controller-release glitch (e.g. a VR/teleop
    # end-effector target snapping back toward a home/neutral pose the instant the
    # operator releases it, still inside the recorded episode) rather than per-episode
    # jerkiness -- see _dataset_wide_end_frame_glitch
    shared_prefix_frames: dict[str | None, np.ndarray] = field(default_factory=dict)  # per-
    # task (None if the dataset has no per-episode task string) dict of per-dim leading-
    # frame counts whose raw action value is shared within that task group (a scripted
    # multi-phase controller's deterministic lead-in, released at a per-episode-varying
    # magnitude) -- see _dataset_wide_shared_value_prefix_frames
    stale_state_baseline: float = 0.0  # dataset's own median per-episode stale-state fraction;
    # some robots (e.g. a humanoid whose chassis/arm state publishes slower than the logging
    # fps) hold observation.state for a frame or two on every episode as a hardware artifact,
    # not a recorder bug -- see check_staleness.
    state_degenerate: bool = False  # observation.state is bit-identical across every frame of
    # every loaded episode (an unpopulated placeholder, e.g. shipped as all-zero) -- unlike a
    # frozen *action* stream, which check_idle's own scale-based "no motion" fallback already
    # handles, a state this way trivially "repeats" every single frame by construction, with
    # zero relation to whether the robot's action was actually moving -- see check_staleness.
    sync_corr_baseline: float | None = None  # dataset's own median per-episode sync peak
    # correlation (None below 5 qualifying episodes); some action encodings (e.g. an absolute
    # target end-effector pose in a different frame/representation than observation.state, as
    # opposed to a direct per-joint command) cap out at a moderate correlation for every
    # episode even with no desync at all -- see check_sync.
    # --decode-video support (check_video_freeze); video_root is only set for a local
    # dataset (v2.x or v3.0), since videos are never downloaded from the Hub (see
    # video.resolve_v2_video_path/resolve_v3_video_path).
    video_root: Path | None = None
    video_path_template: str | None = None
    chunks_size: int = 1000
    camera_names: list[str] = field(default_factory=list)
    dead_cameras: frozenset[str] = frozenset()  # camera names that are near-black in
    # *every* episode that reports stats for them -- see _dead_dataset_wide_cameras

    @classmethod
    def build(cls, ds: Dataset, cfg: Config, decode_video: bool = False) -> DatasetContext:
        action_names = ds.action_names or []
        gripper_dims = [
            i
            for i, name in enumerate(action_names)
            if name
            and any(
                _fold_name_separators(kw) in _fold_name_separators(name)
                for kw in _GRIPPER_NAME_KEYWORDS
            )
            and not _is_pose_axis_group_member(name, action_names)
        ]
        velocity_dims = [
            i for i, name in enumerate(action_names) if name and _is_velocity_command_dim(name)
        ]
        a_width = next((e.action.shape[1] for e in ds.episodes if e.action is not None), None)
        s_width = next((e.state.shape[1] for e in ds.episodes if e.state is not None), None)
        sync_dims = _match_sync_dims(ds.action_names, ds.state_names, a_width, s_width)
        sync_corr_baseline = _sync_corr_baseline(ds.episodes, sync_dims, cfg.sync_max_lag_s, ds.fps)
        video_root = ds.root if decode_video and ds.repo_id is None else None
        video_ctx = dict(
            video_root=video_root,
            video_path_template=ds.video_path_template,
            chunks_size=ds.chunks_size,
            camera_names=ds.camera_names,
            dead_cameras=_dead_dataset_wide_cameras(ds.episodes, cfg),
        )
        actions = [e.action for e in ds.episodes if e.action is not None and len(e.action) > 1]
        episodes_with_action = [
            e for e in ds.episodes if e.action is not None and len(e.action) > 1
        ]
        tasks = [e.task for e in ds.episodes if e.action is not None and len(e.action) > 1]
        states = [e.state for e in ds.episodes if e.state is not None and len(e.state) > 1]
        state_degenerate = False
        if states:
            allS = np.concatenate(states)
            state_degenerate = bool(np.isfinite(allS).all() and np.all(allS == allS[0]))
        if not actions:
            return cls(
                fps=ds.fps,
                action_scale=None,
                step_p99=None,
                idle_speed=0.0,
                gripper_dims=gripper_dims,
                gripper_chatter_dims=_gripper_chatter_dims(gripper_dims, action_names),
                velocity_dims=velocity_dims,
                sync_dims=sync_dims,
                sync_corr_baseline=sync_corr_baseline,
                state_degenerate=state_degenerate,
                **video_ctx,
            )
        allA = np.concatenate(actions)
        # a dim named per a numbered-joint sequence (e.g. "RJ8.pos", "openarm_joint8",
        # "left_motor_8.pos") only joins gripper_dims once the data itself confirms it's
        # a near-binary actuator, not just an ordinary last joint in the sequence (e.g.
        # a wrist roll) -- see _numbered_joint_last_dim_candidates and
        # _is_near_binary_numbered_joint_dim.
        numbered_joint_candidates = [
            i
            for i in _numbered_joint_last_dim_candidates(
                action_names, cfg.numbered_joint_group_min_size
            )
            if i not in gripper_dims
            and _is_near_binary_numbered_joint_dim(
                allA[:, i],
                cfg.numbered_joint_gripper_max_unique,
                cfg.numbered_joint_gripper_min_range,
            )
        ]
        if numbered_joint_candidates:
            gripper_dims = sorted(gripper_dims + numbered_joint_candidates)
        # computed from the final gripper_dims (after the numbered-joint-sequence merge
        # above), not the name-matched list alone, so a numbered-joint gripper actuator
        # (e.g. "RJ8.pos") is debounce-counted by check_gripper_chatter too -- see
        # _gripper_chatter_dims.
        gripper_chatter_dims = _gripper_chatter_dims(gripper_dims, action_names)
        # nan-aware: a single non-finite value (sensor glitch, corrupted write) in one
        # episode must not poison the scale for every other episode in the dataset. A
        # plain np.percentile/.std propagates NaN across the *whole* column it appears in,
        # which would silently disable idle/smoothness/gripper_chatter on that dimension
        # dataset-wide instead of only on the one corrupted episode (see check_integrity).
        q75, q25 = np.nanpercentile(allA, [75, 25], axis=0)
        scale = (q75 - q25) / 1.349
        std = np.nanstd(allA, axis=0)
        scale = np.where(scale > 1e-9, scale, std)
        scale = np.where(scale > 1e-9, scale, np.nan)  # constant dims are ignored
        angular_dims = _angular_action_dims(allA, cfg)
        angular_pairs = _angular_pair_axes(ds.action_names, angular_dims)
        rotation_vector_groups = _rotation_vector_groups(ds.action_names, allA, cfg)
        quaternion_groups = _quaternion_action_groups(ds.action_names, allA, cfg)
        corrected_actions = [_correct_quaternion_signs(a, quaternion_groups) for a in actions]
        step_arrays = [np.abs(_angular_diff(a, angular_dims)) / scale for a in corrected_actions]
        steps = np.concatenate(step_arrays)
        speeds = np.concatenate([_speed(a, scale, ds.fps) for a in actions])
        p75 = float(np.nanpercentile(speeds, 75)) if np.isfinite(speeds).any() else 0.0
        # a dim with scale already NaN'd out above (constant dataset-wide) makes its whole
        # `steps` column NaN too; only run nanpercentile on the live columns so that doesn't
        # raise numpy's "All-NaN slice encountered" on a dataset where some/all dims never
        # vary at all (e.g. a single-episode dataset with a frozen action stream).
        live = np.isfinite(scale)
        step_p99 = np.full(scale.shape, np.nan)
        if live.any():
            step_p99[live] = np.nanpercentile(steps[:, live], 99, axis=0)
        # dims that almost never change (e.g. a binary gripper) have no step scale;
        # leave them out of spike detection rather than flag every toggle
        step_p99 = np.where(step_p99 > 1e-9, step_p99, np.nan)
        # an unused side's dims are dropped from both the live step_p99 array *and* the
        # population the next two tests build their own median/MAD from (a separate copy,
        # scale_for_outliers -- ctx.action_scale itself must stay intact for every other
        # check that uses it), so a real but smaller defect elsewhere isn't masked by a
        # whole frozen limb skewing the dataset's own median -- see _unused_side_dims.
        unused_side_dims = _unused_side_dims(ds.action_names, scale, cfg.unused_side_scale_ratio)
        step_p99[unused_side_dims] = np.nan
        scale_for_outliers = scale.copy()
        scale_for_outliers[unused_side_dims] = np.nan
        # an unused side's own gripper dim (e.g. "left_gripper_open" on a single-arm task
        # on a dual-arm robot) is excluded from gripper_chatter_dims too -- see
        # check_gripper_chatter's docstring for why this specific dim needs it on top of
        # the step_p99 exclusion above.
        if unused_side_dims:
            unused_side_set = frozenset(unused_side_dims)
            gripper_chatter_dims = [i for i in gripper_chatter_dims if i not in unused_side_set]
        gripper_release_tail_dims = _dataset_wide_gripper_release_tail_dims(
            ds.episodes, gripper_chatter_dims, scale, cfg
        )
        step_p99 = _exclude_noise_dominated_dims(step_p99, cfg.smoothness_dim_outlier_z)
        step_p99 = _exclude_scale_outlier_dims(
            step_p99, scale_for_outliers, cfg.smoothness_dim_outlier_z
        )
        step_p99 = _exclude_gripper_dims(step_p99, gripper_dims)
        step_p99 = _exclude_velocity_dims(step_p99, velocity_dims)
        # half-quaternion pairs (e.g. base_orient_quat_z/w) would otherwise have just been
        # excluded above as a scale/noise outlier (their raw components' own IQR-based
        # scale really is tiny) -- override with the physically meaningful rotation-angle
        # step instead of leaving them excluded or using the misleading component-based one.
        half_quaternion_stats = _half_quaternion_dataset_stats(ds.action_names, allA, actions, cfg)
        for w, a, _hscale, p99 in half_quaternion_stats:
            step_p99[w] = p99
            step_p99[a] = p99
        half_quaternion_groups = [(w, a, hscale) for w, a, hscale, _p99 in half_quaternion_stats]
        start_transient_dims = _dataset_wide_start_transient_dims(
            step_arrays,
            step_p99,
            cfg.spike_factor,
            cfg.start_transient_window_frames,
            cfg.start_transient_min_frac,
        )
        start_frame_glitch = _dataset_wide_start_frame_glitch(
            step_arrays, step_p99, cfg.spike_factor, cfg.start_frame_glitch_min_frac
        )
        end_frame_glitch = _dataset_wide_end_frame_glitch(
            episodes_with_action,
            step_arrays,
            step_p99,
            cfg.spike_factor,
            cfg.end_frame_glitch_tail_s,
            cfg.end_frame_glitch_min_frac,
        )
        shared_prefix_frames = _dataset_wide_shared_value_prefix_frames(
            actions, tasks, scale, cfg.start_transient_min_frac, cfg.shared_value_prefix_tol
        )
        idle_speed = cfg.idle_fraction_of_p75 * p75
        stale_fracs = [
            float(_stale_mask(e.action, e.state, scale, idle_speed, ds.fps).mean())
            for e in ds.episodes
            if e.action is not None and e.state is not None and len(e.action) >= 3
        ]
        stale_state_baseline = float(np.median(stale_fracs)) if stale_fracs else 0.0
        return cls(
            fps=ds.fps,
            action_scale=scale,
            step_p99=step_p99,
            idle_speed=idle_speed,
            gripper_dims=gripper_dims,
            gripper_chatter_dims=gripper_chatter_dims,
            gripper_release_tail_dims=gripper_release_tail_dims,
            velocity_dims=velocity_dims,
            sync_dims=sync_dims,
            angular_dims=angular_dims,
            angular_pairs=angular_pairs,
            rotation_vector_groups=rotation_vector_groups,
            quaternion_groups=quaternion_groups,
            half_quaternion_groups=half_quaternion_groups,
            start_transient_dims=start_transient_dims,
            start_frame_glitch=start_frame_glitch,
            end_frame_glitch=end_frame_glitch,
            shared_prefix_frames=shared_prefix_frames,
            stale_state_baseline=stale_state_baseline,
            state_degenerate=state_degenerate,
            sync_corr_baseline=sync_corr_baseline,
            **video_ctx,
        )


def _exclude_noise_dominated_dims(step_p99: np.ndarray, z_thresh: float) -> np.ndarray:
    """Exclude (set to NaN) action dims whose ``step_p99`` is a wild outlier among this
    dataset's *other* dims, in log space (dims span orders of magnitude multiplicatively).

    Found on a real dataset (``RoboCOIN/AI2_Alphabot_2_insert_water_pipe``): its torso
    joints sit still for virtually the entire task (dataset-wide range under 0.08 rad,
    vs. 0.17+ for every arm/eef/gripper dim), so their ``step_p99`` reflects nothing but
    sensor/controller noise around a fixed setpoint -- and that noise, scattered as many
    separate single-frame blips across almost every episode (not one sustained ramp, so
    the existing run-counting fix doesn't help), was flagged as a dataset-wide pile of
    "abrupt action jump(s)": 19/20 episodes carried a `smoothness` flag, several hitting
    the check's max penalty, on a dataset whose other checks looked clean. A genuinely
    driven dim's ``step_p99`` (99th-pct per-frame step, already normalised by the dim's own
    scale) clusters tightly with every other genuinely driven dim regardless of its
    physical units, since it reflects control/teleop dynamics (how many frames a typical
    motion takes), not the unit itself -- so comparing a dim's ``step_p99`` to the
    *dataset's own other dims'* median, via a robust z-score, needs no per-unit tuning and
    is a no-op on a dataset where every dim is actually used (confirmed on
    ``zekaiwang/trex_dataset``, a 58-action-dim dexterous-hand dataset whose dims
    naturally spread over a much wider range of ``step_p99`` than a simple arm: every
    genuinely moved finger dim there stays within z=+-3, while two already-known
    barely-used finger dims (range 0.02-0.03 rad, an order of magnitude below every other
    finger's 0.4-1.1 rad) sit at z=+5.4/+5.9 and are correctly excluded instead).
    Skipped entirely below 5 live dims, where a robust z-score isn't meaningful.
    """
    valid = np.isfinite(step_p99) & (step_p99 > 0)
    if valid.sum() < 5:
        return step_p99
    idx = np.flatnonzero(valid)
    logp = np.log(step_p99[idx])
    med = np.median(logp)
    mad = np.median(np.abs(logp - med)) * 1.4826
    if mad < 1e-9:
        return step_p99
    z = np.abs(logp - med) / mad
    out = step_p99.copy()
    out[idx[z > z_thresh]] = np.nan
    return out


def _exclude_scale_outlier_dims(
    step_p99: np.ndarray, scale: np.ndarray, z_thresh: float
) -> np.ndarray:
    """Exclude (set to NaN) action dims whose own range (robust ``scale``) is a wild
    low outlier among this dataset's *other* dims, in log space.

    A dim that moves a tiny amount all episode (e.g. a torso/neck joint the task barely
    uses) can still pass ``_exclude_noise_dominated_dims``: that check compares each dim's
    ``step_p99`` -- the 99th-pct per-frame step *already divided by the dim's own scale* --
    across dims, and dividing a dim's own sensor noise by its own (equally tiny) scale can
    land that ratio in the same range as a genuinely driven dim's ratio, hiding exactly the
    dim it's meant to catch. The dim's raw ``scale`` itself, compared directly to every
    other dim's ``scale`` (not run through that same per-dim normalisation), has no such
    blind spot.

    Found on a real dataset (``RoboCOIN/AI2_Alphabot_2_insert_water_pipe``): its
    ``neck_joint_1/2_rad`` and ``torso_joint_4_rad`` dims have a dataset-wide range under
    0.0002 rad -- scale outlier z=4.1-5.1 against the dataset's other dims' own
    median/MAD of log-scale -- yet their ``step_p99`` outlier z (against other dims'
    ``step_p99``) only reaches 1.1-2.1, well short of ``smoothness_dim_outlier_z``'s 4.0,
    so they stayed in spike/jump detection and kept contributing scattered single-frame
    noise blips to the dataset's `smoothness` flags. Every genuinely driven dim in the
    same dataset sits within scale outlier z=+-1.4 of the median (confirmed directly), and
    on ``zekaiwang/trex_dataset`` (58 action dims spanning a naturally wide range of motion
    scale) every dim stays within z=+-2.2, so this needs no per-unit tuning either. Only a
    *low*-side outlier (a barely-used dim) is excluded -- a dim with an unusually *large*
    scale (e.g. a literal gripper's wide open/closed range) is a legitimate signal, not
    this artifact, and gripper dims are already excluded by name via
    ``_exclude_gripper_dims``. Skipped entirely below 5 live dims, same as
    ``_exclude_noise_dominated_dims``.
    """
    valid = np.isfinite(scale) & (scale > 0)
    if valid.sum() < 5:
        return step_p99
    idx = np.flatnonzero(valid)
    logs = np.log(scale[idx])
    med = np.median(logs)
    mad = np.median(np.abs(logs - med)) * 1.4826
    if mad < 1e-9:
        return step_p99
    z = (logs - med) / mad
    out = step_p99.copy()
    out[idx[z < -z_thresh]] = np.nan
    return out


def _unused_side_dims(names: list[str] | None, scale: np.ndarray, min_ratio: float) -> list[int]:
    """Return the action dim indices of a bimanual robot's "left" or "right" side when
    that whole side is never actually commanded for the whole dataset.

    Found on real Hub datasets beyond the existing validation set
    (``RoboCOIN/AI2_Alphabot_2_package_fruit``, ``RoboCOIN/AI2_Alphabot_2_stamp_document``,
    both single-arm tasks on a dual-arm robot): 10+ of ~30 action dims -- the *entire*
    unused ``left_arm_joint_1..7_rad``/``left_eef_pos_x/y/z_m``/``left_eef_rot_euler_x/y/
    z_rad`` group -- sit at a near-frozen setpoint for every episode of the whole dataset
    (dataset-wide robust ``scale`` under 4e-5, vs. 0.02-0.3 for the matching ``right_*``
    dim actually driving the task). This cluster, left in the dim population either of the
    two existing per-dim exclusions (``_exclude_noise_dominated_dims``,
    ``_exclude_scale_outlier_dims``) compares against, is itself ~a third of the dataset's
    dims -- too large a minority for their dataset-wide median/MAD not to shift toward it,
    which both masks the frozen left arm itself (every one of its members' own outlier z
    caps at 3.6-3.8, just under ``smoothness_dim_outlier_z``'s 4.0) *and*, on exactly this
    dataset, masks the real, smaller defect underneath: the genuinely torso-noise-dominated
    ``torso_joint_1/2/3_rad`` dims (the same ``RoboCOIN/AI2_Alphabot_2_insert_water_pipe``
    pattern the scale-outlier test was built for) land at scale outlier z~=0 instead of the
    4+ they'd get without the frozen left arm pulling the dataset's median scale down toward
    its own near-zero range -- confirmed directly: removing the frozen left arm from the
    population first, then recomputing, correctly surfaces `torso_joint_1/2/3_rad` as the
    scale outliers they are. The result before this fix: 10-14/20 episodes of each dataset
    carried a `smoothness` "abrupt action jump" flag from scattered torso noise (confirmed
    by inspecting the flagged dim/frame directly), on datasets whose actually-driven
    ``right_*`` dims and other checks were clean.

    Unlike those two dataset-wide-median tests, this doesn't need the frozen cluster to be
    a small minority of *all* dims to find it in the first place: it only compares each
    "left"/"right"-named dim directly against its own named counterpart (matched by
    replacing "left" with "right" in the feature name, e.g. ``"left_arm_joint_3_rad"`` <->
    ``"right_arm_joint_3_rad"``), so a whole-limb cluster is no harder to catch than a
    single dim. A whole side is only returned when *every* matched pair agrees, both in
    which side is the tiny one and by a decisive margin (``min_ratio``, 100x): a real
    bimanual task, even a lopsided one, has no reason to move one arm literally two orders
    of magnitude less than the other on *every single joint and pose axis at once* --
    that's the signature of a control channel never being commanded at all, not real
    asymmetric motion. Needs at least 4 matched pairs, so a dataset with only one or two
    "left"/"right"-named dims (too little evidence either way) is left alone. A dataset
    where both sides are genuinely driven (every dataset in the existing validation set,
    plus every ALOHA/Agilex two-arm dataset from earlier fixes) has near-1 ratios on every
    pair and returns nothing.
    """
    if not names:
        return []
    lower = [n.lower() if n else "" for n in names]
    name_to_idx = {n: i for i, n in enumerate(lower) if n}
    pairs = []
    for i, name in enumerate(lower):
        if "left" not in name:
            continue
        j = name_to_idx.get(name.replace("left", "right"))
        if j is not None:
            pairs.append((i, j))
    if len(pairs) < 4:
        return []
    left_idx = np.array([p[0] for p in pairs])
    right_idx = np.array([p[1] for p in pairs])
    valid = np.isfinite(scale[left_idx]) & np.isfinite(scale[right_idx])
    valid &= (scale[left_idx] > 0) & (scale[right_idx] > 0)
    if valid.sum() < 4:
        return []
    ratio = np.log(scale[left_idx[valid]]) - np.log(scale[right_idx[valid]])
    log_min_ratio = np.log(min_ratio)
    if np.all(ratio < -log_min_ratio):
        unused_side = "left"
    elif np.all(ratio > log_min_ratio):
        unused_side = "right"
    else:
        return []
    return [i for i, name in enumerate(lower) if unused_side in name]


_GRIPPER_NAME_KEYWORDS = (
    "gripper",
    "trigger",
    "squeeze",
    "hand_joint",
    "hand_thumb",
    "hand_index",
    "hand_middle",
    "hand_ring",
    "hand_pinky",
    "finger",
    "fig6d",
    "hand_cmd",
)
# "trigger"/"squeeze" cover VR-controller teleop naming (e.g. a Quest-style controller's
# index-trigger/grip-squeeze axis driving a humanoid hand's open/close), the same
# near-binary actuator pattern as a literal "*gripper*" dim -- see _exclude_gripper_dims.
# "hand_joint" covers a dexterous multi-finger hand replacing a simple gripper (e.g. a
# Unitree G1's per-finger joints, "left_hand_joint_1_rad".."left_hand_joint_7_rad"): each
# finger joint sits at a steady open/closed setpoint almost the whole episode and snaps
# through its range in 1-2 frames during a deliberate grasp/release, exactly the gripper
# pattern -- "hand_joint" rather than bare "hand" so an eef/wrist pose dim incidentally
# named "*_hand_pos_*"/"*_hand_rot_*" (continuous, not near-binary) isn't swept in too.
# "hand_thumb"/"hand_index"/"hand_middle"/"hand_ring"/"hand_pinky" cover the same
# dexterous-hand pattern under a per-finger-name (rather than per-joint-number) naming
# convention, e.g. a tendon-sensed hand's "hand_thumb_S1".."hand_pinky_S4" (one dim per
# finger per sensed segment) -- same steady-setpoint-then-snap behaviour, just named by
# finger instead of by joint index. Each of the five is still specific enough (an eef/wrist
# pose dim would have to coincidentally be named after a finger, not just "hand") to avoid
# the same false match bare "hand" would risk.
# "finger" and "fig6d" cover a third dexterous-hand naming convention (e.g. Unitree G1
# BrainCo-hand datasets): bare "hand_cmd.finger_0".."finger_11" per-actuator commands (no
# "hand_" prefix on the finger word itself, so none of the five "hand_<finger>" keywords
# above match), and a vendor-specific "left_fig6d"/"right_fig6d" 6-DOF hand representation
# whose six per-dim suffixes ("thumb_oc", "thumb_lat", "index", "middle", "ring", "little")
# share that prefix rather than a "hand_"/"hand_joint" one. Matching the "fig6d" group
# prefix directly (rather than the bare finger-name suffixes "index"/"middle"/"ring", which
# are too generic to search for safely on their own) catches all six of its members without
# risking an unrelated dim that happens to be named "index" or "middle" for some other
# reason.
# "hand_cmd" covers a fourth Unitree G1 naming convention that doesn't even use a per-finger
# word: a structured sub-feature literally named "hand_cmd" with its dims numbered plainly
# ("hand_cmd_0".."hand_cmd_11", flattened to "hand_cmd.hand_cmd_0" etc.), so none of
# "finger"/"fig6d"/the five "hand_<finger>" keywords above ever matches. Found on two real
# Hub datasets: unitreerobotics/G1_WBT_Dex1_Put_Clothes_into_Washing_Machine (a 2-dim
# "hand_cmd.hand_cmd_0"/"hand_cmd_1" open/close command, one per hand) and
# unitreerobotics/G1_WBT_Inspire_Take_Plates_Into_Dishwasher (a 12-dim "hand_cmd.hand_cmd_0"
# .."hand_cmd_11" per-finger command for its Inspire dexterous hand). On the latter, three of
# those 12 dims ("hand_cmd_0"/"hand_cmd_3"/"hand_cmd_4") alone caused every one of its first
# 15 episodes to carry a spurious "abrupt action jump(s)" flag (confirmed by inspecting the
# flagged dim/frame directly: mean score 83.5, 4 episodes wrongly at 80-90 purely from these
# dims); excluding them raises the mean to 88.8 with 4 of those 15 episodes now clean
# (remaining flags on other, unnamed "robot_q_desired" dims are a separate, not-yet-
# understood issue on this dataset, left for a follow-up). Each hand_cmd dim sits mostly
# still with occasional fast, large-range finger motion during a grasp, same as every other
# gripper/dexterous-hand pattern above.


def _fold_name_separators(name: str) -> str:
    """Lowercase with underscores removed, so a keyword like "hand_thumb" matches that
    same per-finger dim regardless of whether a dataset names it with underscores
    ("hand_thumb_S1") or CamelCase with none at all ("kLeftHandThumb").

    Found on a real Hub dataset beyond the existing validation set
    (``n1robotics/G1_Brainco_StackCups_Dataset``, a Unitree G1 with a BrainCo dexterous
    hand, found via ``list_datasets(filter="LeRobot", sort="downloads")``): its
    grasp-actuation action dims are named ``kLeftHandThumb``/``kLeftHandThumbAux``/
    ``kLeftHandIndex``/``kLeftHandMiddle``/``kLeftHandRing``/``kLeftHandPinky`` (and the
    same for ``kRight``) -- the exact same per-finger-name convention
    ``_GRIPPER_NAME_KEYWORDS``'s ``"hand_thumb"``/``"hand_index"``/etc. already cover, just
    without the underscore the keywords assume, so a plain ``kw in name.lower()`` search
    never matched any of these 12 dims. 19/20 episodes carried a spurious "abrupt action
    jump(s)" smoothness flag, each one a mix of genuine arm-joint jumps and one of these
    hand dims riding alongside -- confirmed by printing the flagged dim/frame directly.
    Folding both sides the same way is safe for every other keyword too: none of
    "gripper"/"trigger"/"squeeze"/"finger"/"fig6d" contains an underscore to begin with,
    and the name side losing its underscores can only ever make an existing match *more*
    permissive about separator style, never introduce a match where the words themselves
    (ignoring how they're punctuated) didn't already appear together.
    """
    return name.lower().replace("_", "")


_VELOCITY_AXIS_SUFFIX = re.compile(r"(?:^|_)v(?:x|y|z|yaw|roll|pitch)(?:_|$)", re.IGNORECASE)
_VELOCITY_TOKEN = re.compile(r"(?:^|_)vel(?:ocity)?(?:_|$)", re.IGNORECASE)


def _is_velocity_command_dim(name: str) -> bool:
    """Whether an action dim's name marks it as a commanded rate/velocity, rather than a
    position/pose, of some other dim or axis (e.g. ``pivot_vx``, ``base_vel_x_m_s``).

    Found on ``BitRobot/HIW-500-LeRobot`` (a Unitree G1 humanoid with a wheeled "pivot"
    base): its ``pivot_vx``/``pivot_vy``/``pivot_vyaw`` action dims are the base's
    commanded planar velocity, driven by a human operator's teleop joystick -- they sit at
    exactly 0 for most of an episode and step directly to a nonzero commanded speed and
    back for brief bursts whenever the operator taps the drive controls, the same
    "near-binary actuator, duty-cycle-dominated step_p99" shape that ``_exclude_gripper_
    dims`` already excludes for a gripper. A velocity *command* legitimately changing in a
    single frame -- stop instantly, start instantly -- is normal teleop behaviour, not a
    recording glitch or jerky demo, unlike the same kind of instantaneous change on a
    position/pose dim. Confirmed directly: 19/20 episodes of this dataset carried a
    spurious "abrupt action jump(s)" smoothness flag (mean score 74.2, 7/20 below 70),
    almost entirely on ``pivot_vx`` (up to 70 "jumps" in a single ~137s episode), with no
    change to the dataset's genuine jerkiness elsewhere (e.g. ``pivot_roll``/``pivot_
    pitch``/``pivot_yaw``, continuously-varying orientation feedback, not a command, still
    flag normally). The bare ``_v<axis>`` convention (``pivot_vx``) and the spelled-out
    ``_vel_``/``_velocity_`` token convention (e.g. ``RoboCOIN/Galbot_G1_load_floor_
    trash_3``'s ``base_vel_x_m_s``/``base_vel_angular_z_rad_s`` dims, named in this
    project's own literal-duplicate-dim fix in ``dataset.py``) are both covered, since
    real datasets use either.
    """
    return bool(_VELOCITY_AXIS_SUFFIX.search(name) or _VELOCITY_TOKEN.search(name))


_GRIPPER_CONTROL_KEYWORDS = ("trigger", "squeeze")


def _gripper_chatter_dims(gripper_dims: list[int], action_names: list[str]) -> list[int]:
    """Narrow ``gripper_dims`` to the dims ``check_gripper_chatter`` should actually
    debounce-count toggles on: a VR-teleop controller's ``*trigger*``/``*squeeze*`` axis
    is the human's *command* to the gripper, not a reading of the gripper itself, so it's
    excluded whenever a more direct actuator reading (a literal ``*gripper*`` dim, or a
    dexterous hand's ``*hand_joint*``/per-finger dim) is also present; a dataset with no
    such actuator dim at all falls back to every ``gripper_dims`` member, unchanged.

    Found on a real Hub dataset beyond the existing validation set
    (``unitreerobotics/G1_Dex1_Arrange_Surgical_Kits``, a Unitree G1 humanoid teleoperated
    via a VR controller, found via ``list_datasets(filter="LeRobot", sort="downloads")``):
    16/20 episodes carried a `gripper_chatter` flag, every single one on
    `gripper_controls.left_trigger`/`right_trigger`/`left_squeeze`/`right_squeeze` (the VR
    controller's own analog axes) -- never on `left_gripper.gripper_pos`/
    `right_gripper.gripper_pos`, the actual actuator position logged right alongside them
    in the same dataset. Printing the raw values around every flagged window found the
    cause: the trigger/squeeze axis dips from its held extreme to partway across its range
    for a handful of frames, then snaps straight back, while the matching `gripper_pos`
    barely reacts and keeps gliding smoothly in a single direction the whole time -- a
    transmission glitch or the operator's finger trembling on the control, not a second
    deliberate open/close. `check_gripper_chatter`'s hysteresis band only requires crossing
    the midpoint, not reaching either real extreme, so a handful of these glitches landing
    within one second counted as genuine rapid toggling even though the gripper itself
    never moved. The actuator's own position is strictly more authoritative evidence of
    what the gripper actually did, so it's preferred outright rather than merged with the
    noisier command axis. Matched on the dotted name's *last* segment, not the whole name,
    so a group prefix that happens to contain "gripper" (e.g. this very dataset's
    ``gripper_controls.left_trigger``) doesn't itself count as an actuator reading.
    """
    actuator_dims = [
        i
        for i in gripper_dims
        if not any(
            kw in action_names[i].rsplit(".", 1)[-1].lower() for kw in _GRIPPER_CONTROL_KEYWORDS
        )
    ]
    return actuator_dims or gripper_dims


_POSE_AXIS_SUFFIXES = frozenset({"x", "y", "z", "roll", "pitch", "yaw"})


def _is_pose_axis_group_member(name: str, all_names: list[str]) -> bool:
    """True if ``name`` is one axis of a >=3-dim position/orientation group sharing a
    dotted prefix (e.g. ``"left_ee_pose_gripper_base.x"``, one of that group's
    ``.x``/``.y``/``.z``/``.roll``/``.pitch``/``.yaw`` siblings).

    Found on a real Hub dataset beyond the existing validation set
    (``unitreerobotics/G1_Dex1_Hang_Pants``, found via ``list_datasets(filter="LeRobot",
    sort="downloads")``): its structured ``action.left_ee_pose_gripper_base``/
    ``action.right_ee_pose_gripper_torso`` sub-features (a continuous end-effector pose
    *expressed in the gripper's own base/torso frame*, not a gripper actuator) get flattened
    into per-dim names like ``"left_ee_pose_gripper_base.x"``/``".roll"`` by
    ``dataset._structured_subfeature_names``, which prefixes each axis with the
    sub-feature's own dotted key. ``gripper_dims``' bare ``"gripper" in name.lower()``
    search matches every one of these 24 dims purely because "gripper" happens to appear in
    that shared *reference-frame* qualifier, not because any of them is a gripper -- unlike
    a real gripper/trigger/squeeze/hand_joint actuator, whose own per-dim name (not just a
    shared group prefix) encodes the keyword (``"gripper_pos"``, ``"left_trigger"``,
    ``"left_hand_joint_1_rad"``). Confirmed on the real dataset: these dims are continuous,
    high-cardinality position/orientation signals (1100+ distinct values across ~1700
    frames of one episode, smoothly varying throughout), not a near-binary actuator -- and
    excluding them from spike/jump detection (as every other ``gripper_dims`` member is)
    silently disabled smoothness checking on all 24 of them with no visible symptom, exactly
    the "silently disabled, no error" failure mode this tool already treats as seriously as
    a false positive. A group is only recognised this way with 3+ of its dims actually
    sharing one of the six canonical pose-axis suffixes, so a coincidental single dim
    literally named e.g. ``"some_gripper.roll"`` (no x/y/z/pitch/yaw siblings) is left alone.
    """
    if "." not in name:
        return False
    prefix, suffix = name.rsplit(".", 1)
    if suffix.lower() not in _POSE_AXIS_SUFFIXES:
        return False
    sibling_prefix = prefix + "."
    siblings = {
        n.rsplit(".", 1)[1].lower() for n in all_names if n.startswith(sibling_prefix) and "." in n
    }
    return len(siblings & _POSE_AXIS_SUFFIXES) >= 3


def _exclude_gripper_dims(step_p99: np.ndarray, gripper_dims: list[int]) -> np.ndarray:
    """Exclude (set to NaN) gripper action dims from spike/jump detection.

    Found on a real Hub dataset beyond the existing validation set
    (``allenai/MolmoAct2-BimanualYAM-Dataset``): its gripper dims sit static almost the
    whole episode (holding open or closed) and snap through their full 0..1 range in just
    1-4 frames during a deliberate grasp or release -- normal, expected behaviour for a
    near-binary actuator driven to a setpoint as fast as possible, not jerkiness. Because
    these transitions are brief and rare, the dataset-wide 99th-percentile step for a
    gripper dim reflects the (near-zero) holding frames, not the transition itself, so
    *any* percentile-based "this step is an outlier" threshold ends up flagging every
    ordinary grasp as an "abrupt action jump": 13/20 episodes here, none of them a real
    defect, on a dataset whose arm joints (continuously driven, so their own `step_p99`
    already reflects normal fast motion) carried no smoothness flags at all.
    ``check_gripper_chatter`` already owns detecting genuinely bad gripper behaviour
    (rapid open/close toggling) via a hysteresis-debounced counter that doesn't depend on
    this percentile baseline, so this generic jump/spike detector adds no value for
    gripper dims and only miscalibrates on exactly the actuator type it's least suited to.

    The same pattern recurs on VR-controller-teleoperated humanoids under a different
    name: found on ``BitRobot/HIW-500-LeRobot`` (a Unitree G1 teleoperated via a VR
    controller), whose ``right_trigger``/``right_squeeze`` action dims (0..10 and 0..1
    ranges) snap between two steady setpoints exactly like a literal gripper dim, but
    were invisible to the "gripper" name match -- 19/20 episodes carried spurious "abrupt
    action jump(s)" flags, almost entirely on those two dims. See
    ``_GRIPPER_NAME_KEYWORDS``.

    Also recurs on a humanoid with a dexterous multi-finger hand instead of a simple
    gripper: found on ``RoboCOIN/Unitree_G1edu_u3_place_bread_1``, whose
    ``left/right_hand_joint_1..7_rad`` action dims (14 per-finger joints) each sit at a
    steady setpoint for most of an episode and snap through their own range in 1-2 frames
    during a grasp/release, same as a literal gripper dim -- 5/10 episodes carried spurious
    "abrupt action jump(s)" flags, every flagged frame on a ``*_hand_joint_*`` dim.

    And again on a third dexterous-hand naming convention: found on
    ``unitreerobotics/G1_WBT_Brainco_Pickup_Pillow`` (a Unitree G1 with a BrainCo
    dexterous hand), whose ``hand_cmd.finger_0``..``finger_11`` actuator commands and
    ``left/right_fig6d.thumb_oc``/``thumb_lat``/``index``/``middle``/``ring``/``little``
    6-DOF hand-pose dims each sit at a steady setpoint and snap through their own range in
    1-3 frames during a grasp/release, same as the other two dexterous-hand cases above --
    19/20 episodes carried spurious "abrupt action jump(s)" flags (mean score 83.2), every
    flagged frame on one of these two dim groups (confirmed by printing the flagged
    dim/frame directly) -- never on any arm joint or leg joint dim. See
    ``_GRIPPER_NAME_KEYWORDS``.
    """
    if not gripper_dims:
        return step_p99
    out = step_p99.copy()
    out[gripper_dims] = np.nan
    return out


_NUMBERED_JOINT_RE = re.compile(
    r"^(?P<prefix>.*?)_?(?P<token>joint|motor|j)_?0*(?P<num>\d+)$", re.IGNORECASE
)
_NUMBERED_JOINT_STRIP_SUFFIXES = (".pos",)


def _strip_numbered_joint_suffix(name: str) -> str:
    lower = name.lower()
    for suffix in _NUMBERED_JOINT_STRIP_SUFFIXES:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _numbered_joint_last_dim_candidates(action_names: list[str], min_group_size: int) -> list[int]:
    """Find the highest-numbered dim of each contiguous, same-prefix numbered-joint
    sequence (e.g. ``RJ1.pos``..``RJ8.pos``, ``openarm_joint1``..``openarm_joint8``,
    ``left_motor_1.pos``..``left_motor_8.pos``) -- a candidate for being that arm's
    gripper actuator, confirmed (or rejected) from the data by
    :func:`_is_near_binary_numbered_joint_dim`.

    Found by scanning real Hub datasets beyond the existing validation set
    (``list_datasets(search="openarm", filter="LeRobot")``): several independent
    OpenArm-based robots (a 7-DOF arm plus one gripper joint) name every joint,
    including the gripper, with nothing but a per-side sequential index and no word
    like "gripper"/"trigger"/"finger" at all -- ``ethanCSL/openarm_pringles_lerobot_
    real_10_v01_to_sim_3cam`` (``RJ1.pos``..``RJ8.pos``/``LJ1.pos``..``LJ8.pos``),
    ``puppet-robotics/openarm-tile-flip`` (``openarm_joint1``..``openarm_joint8``) and
    ``largrobotics/openarm_pick_place`` (``left_motor_1.pos``..``left_motor_8.pos``/
    ``right_motor_1.pos``..``right_motor_8.pos``) are three different naming
    conventions for the exact same robot family, none matched by any
    ``_GRIPPER_NAME_KEYWORDS`` entry -- so the gripper's deliberate open/close snap
    (the same near-binary-actuator pattern ``_exclude_gripper_dims`` already handles
    for a named gripper) was invisible to it, and on
    ``ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam`` caused every single
    loaded episode (20/20) to carry a spurious "abrupt action jump(s)" flag, entirely
    on ``RJ8.pos``/``LJ8.pos``.

    The name alone only narrows the search: any name matching ``<prefix><token>
    <number>`` (``token`` one of ``joint``/``motor``/the bare single letter ``j``, the
    three conventions found above) is grouped with every other dim sharing the exact
    same prefix and token, ignoring the number; a group only produces a candidate (its
    highest-numbered member) if its numbers form a contiguous run of at least
    ``min_group_size`` (a real multi-joint arm, not a coincidental one-off name) --
    this alone doesn't tell a gripper apart from an ordinary last joint (e.g. a wrist
    roll), which the data-driven confirmation in
    :func:`_is_near_binary_numbered_joint_dim` is responsible for.
    """
    groups: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i, name in enumerate(action_names):
        if not name:
            continue
        m = _NUMBERED_JOINT_RE.match(_strip_numbered_joint_suffix(name))
        if not m:
            continue
        key = (m.group("prefix").lower(), m.group("token").lower())
        groups.setdefault(key, []).append((int(m.group("num")), i))
    candidates = []
    for members in groups.values():
        nums = [n for n, _ in members]
        if len(nums) < min_group_size or len(set(nums)) != len(nums):
            continue
        if max(nums) - min(nums) + 1 != len(nums):
            continue  # gaps -- not a clean, complete joint sequence
        last_num = max(nums)
        candidates.append(next(i for n, i in members if n == last_num))
    return candidates


def _is_near_binary_numbered_joint_dim(
    values: np.ndarray, max_unique: int, min_range: float
) -> bool:
    """Whether ``values`` (one action dim, every loaded frame) looks like a near-binary
    actuator -- a handful of distinct setpoints reached by snapping across a real
    open/closed range, not a continuously-sampled signal or a joint that simply never
    moved -- confirming a :func:`_numbered_joint_last_dim_candidates` name match as a
    real gripper rather than an ordinary numbered joint that happens to be last in its
    sequence (e.g. a genuine wrist joint).

    Found on the real datasets named in ``_numbered_joint_last_dim_candidates``: the
    confirmed gripper dims take 3-4 distinct (rounded) values across thousands of
    loaded frames, while every one of their sibling arm joints -- and every ordinary
    last-in-sequence joint checked on datasets that don't have this bug (e.g.
    ``gtgando/openarm_cube_pickplace_v4``'s own last numbered dim before its
    separately, literally named ``gripper.pos``) -- takes hundreds to thousands.

    The distinct-value count alone isn't enough, though: found on a real Hub dataset
    (``PraneethSomisetty1/bimanual-widowxai-handover-cube1``, a 2-episode test/dry-run
    recording where every joint barely moves at all): ``right_joint_5.pos`` -- an
    ordinary wrist joint, not a gripper -- has a whole-dataset range of only 0.0015 rad,
    rounding down to just 5 distinct values purely from its own sensor/encoder noise
    around one resting position, and was wrongly merged into ``gripper_dims``, which in
    turn made ``check_gripper_chatter`` report "rapid open/close toggling" on that same
    noise in both episodes (score 67.5/76.5) -- a real false positive, not a
    miscalibration on a dataset nothing else flags. A genuine gripper's few distinct
    values are reached by actually moving across its real open/closed range (0.79-1.39
    rad on the real ``RJ8.pos``/``LJ8.pos`` gripper dims this fix was built for), so
    also requiring the dim's own range to clear ``min_range`` rejects the noise-only
    case while leaving every confirmed real gripper dim untouched.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    n_unique = len(np.unique(np.round(finite, 4)))
    if not (1 < n_unique <= max_unique):
        return False
    return float(finite.max() - finite.min()) >= min_range


def _exclude_velocity_dims(step_p99: np.ndarray, velocity_dims: list[int]) -> np.ndarray:
    """Exclude (set to NaN) commanded-velocity action dims from spike/jump detection.

    See :func:`_is_velocity_command_dim`: a commanded rate/velocity dim sits at 0 for
    most of an episode and steps directly to and from a nonzero commanded speed in a
    single frame -- normal teleop behaviour (a human operator tapping the drive
    controls), not jerkiness. Because these transitions are brief and the dim spends most
    of its time at rest, the dataset-wide 99th-percentile step for it reflects the resting
    frames, not the steps themselves, so any percentile-based "this step is an outlier"
    threshold flags nearly every commanded start/stop as an "abrupt action jump" -- the
    same mechanism ``_exclude_gripper_dims`` already fixes for a gripper, just for a
    velocity command instead of a near-binary actuator.
    """
    if not velocity_dims:
        return step_p99
    out = step_p99.copy()
    out[velocity_dims] = np.nan
    return out


def _angular_action_dims(allA: np.ndarray, cfg: Config) -> np.ndarray:
    """Which action dims are a radian angle wrapped to [-pi, pi] (e.g. ``eef_rot_euler_z``).

    Detected from the data, not the feature name: a dim counts as wrapping only if every
    value for it, across the whole dataset, stays within ``+-(pi + angular_wrap_tol)`` *and*
    it actually reaches within ``angular_wrap_reach`` of both +pi and -pi -- i.e. it uses the
    full wrap range, not just a joint whose physical limits happen to sit under pi. A
    position (metres) or a joint with a narrower range never satisfies both at once, so this
    only ever matches a genuine wrapped angle.
    """
    lo = np.nanmin(allA, axis=0)
    hi = np.nanmax(allA, axis=0)
    bounded = (hi <= np.pi + cfg.angular_wrap_tol) & (lo >= -np.pi - cfg.angular_wrap_tol)
    reach = cfg.angular_wrap_reach
    reaches_both_ends = (hi >= np.pi - reach) & (lo <= -np.pi + reach)
    return bounded & reaches_both_ends


def _angular_diff(action: np.ndarray, angular: np.ndarray | None) -> np.ndarray:
    """``np.diff(action, axis=0)``, with wrapping angle dims taken as their shortest step.

    A wrapped angle (values confined to [-pi, pi]) jumps by ~2*pi on an ordinary frame that
    crosses the wrap boundary during otherwise continuous rotation -- indistinguishable from
    real motion to a plain diff. Found on a real dataset
    (RoboCOIN/Agilex_Cobot_Magic_heat_burger): its ``eef_rot_euler_x/z_rad`` dims wrap during
    normal wrist motion, and the plain diff below used to flag that crossing as a
    single-frame "abrupt action jump" on nearly every episode. Taking the equivalent diff in
    (-pi, pi] instead removes exactly that artifact and nothing else -- it's a no-op for any
    dim whose steps never approach +-pi.
    """
    d = np.diff(action, axis=0)
    if angular is not None and angular.any():
        d = d.copy()
        d[:, angular] = _wrap_pi(d[:, angular])
    return d


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    """Wrap radian value(s) to the shortest equivalent in ``(-pi, pi]``."""
    return (x + np.pi) % (2 * np.pi) - np.pi


_AXIS_SUFFIX = re.compile(r"^(.+)_([a-zA-Z])_rad$")
_RPY_SUFFIX = re.compile(r"^(.+)[._](roll|pitch|yaw)$", re.IGNORECASE)
_RPY_TO_AXIS = {"roll": "x", "pitch": "y", "yaw": "z"}


def _axis_suffix(name: str) -> tuple[str, str] | None:
    """Return ``(group prefix, axis letter in 'x'/'y'/'z')`` for a dim name ending in either
    the ``<prefix>_x_rad`` convention or a roll/pitch/yaw convention (``<prefix>.roll``,
    ``<prefix>_yaw``, ...), or ``None`` if it matches neither.

    Found on a real Hub dataset beyond the existing validation set
    (``unitreerobotics/G1_WBT_Inspire_Plastic_Box_Parts``, a Unitree G1 humanoid): its
    ``right_ee_pose_gripper_torso.roll``/``.pitch``/``.yaw`` (a Cartesian end-effector pose)
    carries the exact same gimbal-lock artifact ``_angular_pair_axes`` already fixes for the
    ``_x_rad``/``_z_rad`` naming convention, just spelled out as words instead of axis
    letters -- confirmed directly: at every flagged frame, ``pitch`` sits near its own
    +-pi/2 singularity (e.g. -1.44, -1.21, -1.35 rad) and ``roll``/``yaw`` individually swing
    by 0.3-0.7 rad while their ``roll + yaw`` (or ``roll - yaw``, sign-convention dependent)
    combination moves by under 0.1 rad -- the same "x/z swap for a y/pitch singularity" shape,
    under "roll"/"pitch"/"yaw" instead of "x"/"y"/"z".
    """
    m = _AXIS_SUFFIX.match(name)
    if m:
        return m.group(1), m.group(2).lower()
    m = _RPY_SUFFIX.match(name)
    if m:
        return m.group(1), _RPY_TO_AXIS[m.group(2).lower()]
    return None


def _angular_pair_axes(
    action_names: list[str] | None, angular_dims: np.ndarray | None
) -> list[tuple[int, int]]:
    """Pairs of wrapped-angle dims that are the x/z axes of the same Euler-angle rotation
    triple (same feature-name prefix, e.g. ``eef_rot_euler_x_rad``/``eef_rot_euler_z_rad``,
    or ``ee_pose.roll``/``ee_pose.yaw``).

    Found on a real dataset (``RoboCOIN/Agilex_Cobot_Magic_place_towel_flat``): when the
    middle (``_y_rad``, pitch) axis nears its own +-pi/2 gimbal-lock singularity, a tiny real
    rotation can swing the x and z axes' individual values by a large, precisely correlated
    amount even though the end effector barely moved -- each axis read in isolation looks
    like an abrupt jump. The exact combination that stays (near) constant through this --
    ``x - z`` or ``x + z``, depending on sign convention -- is checked directly in
    ``check_smoothness`` rather than relying on locating the pitch axis itself, so this needs
    no assumption about which Euler convention or axis order produced the data. See
    ``_axis_suffix`` for the roll/pitch/yaw naming convention this also covers.
    """
    if action_names is None or angular_dims is None:
        return []
    groups: dict[str, dict[str, int]] = {}
    for i in np.nonzero(angular_dims)[0]:
        name = action_names[i] if i < len(action_names) else None
        m = _axis_suffix(name) if name else None
        if m:
            groups.setdefault(m[0], {})[m[1]] = int(i)
    return [(g["x"], g["z"]) for g in groups.values() if "x" in g and "z" in g]


def _suppress_gimbal_lock_pairs(
    action: np.ndarray, big: np.ndarray, pairs: list[tuple[int, int]], cancel_frac: float
) -> None:
    """Clear a spike/jump flag shared by a paired rotation-axis dim when it's a gimbal-lock
    representation artifact rather than real motion (see ``_angular_pair_axes``), by testing
    whether ``a - b`` or ``a + b`` barely moved while each axis's own step is large. Mutates
    ``big`` in place.
    """
    for a, b in pairs:
        flagged = big[:, a] | big[:, b]
        if not flagged.any():
            continue
        da = _wrap_pi(np.diff(action[:, a]))
        db = _wrap_pi(np.diff(action[:, b]))
        combo_minus = np.abs(_wrap_pi(np.diff(action[:, a] - action[:, b])))
        combo_plus = np.abs(_wrap_pi(np.diff(action[:, a] + action[:, b])))
        best_combo = np.minimum(combo_minus, combo_plus)
        dominant = np.maximum(np.abs(da), np.abs(db))
        cancels = flagged & (best_combo < cancel_frac * dominant)
        big[cancels, a] = False
        big[cancels, b] = False


def _rotation_vector_groups(
    action_names: list[str] | None, allA: np.ndarray, cfg: Config
) -> list[tuple[int, int, int]]:
    """Groups of 3 action dims (x, y, z sharing a feature-name prefix ending in ``_rad``,
    e.g. ``left_eef_rot_euler_x/y/z_rad``) that together encode an axis-angle *rotation
    vector* rather than three independent Euler angles.

    Found on a real Hub dataset beyond the existing validation set
    (``RoboCOIN/AI2_Alphabot_2_sort_garbage_bag_and_box``): despite the ``_euler_`` name,
    6/20 episodes carried a `smoothness` "abrupt action jump(s)" flag on
    ``left_eef_rot_euler_x/y/z_rad``, each flagged frame showing all three dims flip sign at
    once (e.g. ``(-2.44, -1.83, -0.75)`` -> ``(2.43, 1.84, 0.74)``) while their *combined*
    norm stayed almost exactly pi before and after -- confirmed directly that converting
    both vectors to a rotation matrix via Rodrigues' formula gives matrices agreeing to
    within 0.013, i.e. the robot's real orientation barely changed. That's the standard
    axis-angle ambiguity: a rotation by angle theta about axis n is the exact same rotation
    as theta about -n only when theta is exactly pi, so a trajectory whose rotation
    magnitude passes through pi can have its vector's sign flip outright with no real
    motion -- a different root cause from the already-fixed gimbal-lock pair (two axes
    trading off while a third holds a near-constant combination) and quaternion sign-flip
    (always valid, not just near a singularity) cases. Candidate groups are found by name
    (the same x/z-suffix convention as ``_angular_pair_axes``, now requiring all three axes
    rather than just two), then confirmed from the data: real per-axis Euler angles
    (``_angular_action_dims``/``_angular_pair_axes``) wrap independently with no reason to
    keep their *combined* norm bounded by pi, so a group is only trusted if its dataset-wide
    norm never exceeds pi by more than ``rotvec_norm_tol`` *and* actually reaches within
    ``rotvec_pi_reach`` of pi at least once -- i.e. the trajectory actually visits the
    singularity this fix guards against -- the same "name narrows the search, data decides"
    approach already used for quaternion groups.
    """
    if action_names is None:
        return []
    groups: dict[str, dict[str, int]] = {}
    for i, name in enumerate(action_names):
        m = _AXIS_SUFFIX.match(name) if name else None
        if m:
            groups.setdefault(m.group(1), {})[m.group(2).lower()] = i
    out = []
    for g in groups.values():
        if not all(c in g for c in "xyz") or len(g) != 3:
            continue
        cols = (g["x"], g["y"], g["z"])
        norm = np.sqrt(np.nansum(allA[:, cols] ** 2, axis=1))
        finite = np.isfinite(norm)
        if finite.sum() < 10:
            continue
        peak = float(np.nanmax(norm[finite]))
        if peak > np.pi + cfg.rotvec_norm_tol or peak < np.pi - cfg.rotvec_pi_reach:
            continue
        out.append(cols)
    return out


def _suppress_rotation_vector_flips(
    action: np.ndarray,
    big: np.ndarray,
    groups: list[tuple[int, int, int]],
    pi_tol: float,
    cancel_frac: float,
) -> None:
    """Clear a spike/jump flag on a rotation-vector triple (see ``_rotation_vector_groups``)
    when consecutive frames are the same orientation's two antipodal representations at the
    theta=pi singularity, rather than real motion: both frames' own combined norm must sit
    within ``pi_tol`` of pi, and flipping the later frame's sign must shrink the distance
    between them to below ``cancel_frac`` of the raw (unflipped) distance. Mutates ``big``
    in place.
    """
    for x, y, z in groups:
        cols = [x, y, z]
        flagged = big[:, x] | big[:, y] | big[:, z]
        if not flagged.any():
            continue
        v = action[:, cols]
        norm = np.linalg.norm(v, axis=1)
        near_pi = np.abs(norm - np.pi) < pi_tol
        both_near_pi = near_pi[:-1] & near_pi[1:]
        orig_dist = np.linalg.norm(v[1:] - v[:-1], axis=1)
        flip_dist = np.linalg.norm(v[1:] + v[:-1], axis=1)
        cancels = flagged & both_near_pi & (flip_dist < cancel_frac * orig_dist)
        big[cancels, x] = False
        big[cancels, y] = False
        big[cancels, z] = False


_QUATERNION_SUFFIX = re.compile(r"^(.+?)[._-]?q(?:uat)?[._-]?([wxyz])$", re.IGNORECASE)
# matches both a bare "q"+letter suffix ("left_ee.qw") and a spelled-out "quat"+letter
# suffix ("base_orient_quat_w") -- the latter found on a real Hub dataset (see
# _half_quaternion_action_groups below).


def _quaternion_action_groups(
    action_names: list[str] | None, allA: np.ndarray, cfg: Config
) -> list[tuple[int, int, int, int]]:
    """Groups of 4 action dims that together form a unit quaternion (e.g. an end-effector
    orientation stored as ``left_ee.qw``/``left_ee.qx``/``left_ee.qy``/``left_ee.qz``).

    Candidate groups are found by feature name (four dims sharing a prefix, each ending in
    a ``q``+w/x/y/z suffix), then confirmed from the data itself: a real quaternion's
    components always sum-of-squares to 1 for every frame, so a false grouping from naming
    coincidence alone is rejected rather than trusted -- the same "data decides, name only
    narrows the search" approach as ``_angular_action_dims``.
    """
    if action_names is None:
        return []
    groups: dict[str, dict[str, int]] = {}
    for i, name in enumerate(action_names):
        m = _QUATERNION_SUFFIX.match(name) if name else None
        if m:
            groups.setdefault(m.group(1), {})[m.group(2).lower()] = i
    out = []
    for g in groups.values():
        if not all(c in g for c in "wxyz") or len(g) != 4:
            continue
        cols = (g["w"], g["x"], g["y"], g["z"])
        norm_sq = np.nansum(allA[:, cols] ** 2, axis=1)
        finite = np.isfinite(norm_sq)
        if finite.sum() < 10:
            continue
        if np.median(np.abs(norm_sq[finite] - 1.0)) > cfg.quaternion_norm_tol:
            continue
        out.append(cols)
    return out


def _half_quaternion_action_groups(
    action_names: list[str] | None, allA: np.ndarray, cfg: Config
) -> list[tuple[int, int]]:
    """Pairs of action dims (``qw`` plus exactly one of ``qx``/``qy``/``qz``) that together
    form a *half* unit quaternion: a pure single-axis (planar) rotation, where the other two
    quaternion components are always exactly 0 and never logged as a feature at all.

    Found on a real Hub dataset beyond the existing validation set
    (``RoboCOIN/Galbot_G1_load_floor_trash_3``, a wheeled-base humanoid): its base's yaw is
    stored as ``base_orient_quat_z``/``base_orient_quat_w`` -- no ``qx``/``qy`` feature in
    sight, confirmed directly that ``z**2 + w**2`` is 1.0 (to float precision) across every
    frame of every episode. ``w`` sits within 0.045 of 1.0 for virtually the whole dataset
    (the robot rarely rotates its base), so its own IQR-based ``scale`` is tiny; a genuine,
    modest, perfectly smooth base turn still moves ``w`` (and ``z``) by many multiples of
    that tiny scale, well past ``smoothness_dim_outlier_z``'s 4.0 exclusion threshold. Unlike
    the already-fixed noise-dominated/scale-outlier torso-joint case, this dim is not noise
    around a fixed setpoint that should simply be excluded -- it carries a real, meaningful
    signal (how much the base turned) that's just encoded non-linearly (``w = cos(theta/2)``)
    in a way raw per-component diffing can't see: near ``theta=0`` the component values barely
    move per radian turned, so per-component ``step_p99`` reflects almost no real motion at
    all. Candidate pairs are found by feature name (the same ``q``/``quat`` suffix convention
    as ``_quaternion_action_groups``, just with only 2 of the 4 letters present), then
    confirmed from the data the same "name narrows the search, data decides" way: a
    coincidental 2-dim naming match whose sum-of-squares isn't near 1 is rejected. See
    ``_half_quaternion_step`` for how this is turned into a real, well-scaled step instead.
    """
    if action_names is None:
        return []
    groups: dict[str, dict[str, int]] = {}
    for i, name in enumerate(action_names):
        m = _QUATERNION_SUFFIX.match(name) if name else None
        if m:
            groups.setdefault(m.group(1), {})[m.group(2).lower()] = i
    out = []
    for g in groups.values():
        axis_letters = [c for c in "xyz" if c in g]
        if "w" not in g or len(g) != 2 or len(axis_letters) != 1:
            continue
        w, a = g["w"], g[axis_letters[0]]
        norm_sq = np.nansum(allA[:, [w, a]] ** 2, axis=1)
        finite = np.isfinite(norm_sq)
        if finite.sum() < 10:
            continue
        if np.median(np.abs(norm_sq[finite] - 1.0)) > cfg.quaternion_norm_tol:
            continue
        out.append((w, a))
    return out


def _half_quaternion_angle(action: np.ndarray, w: int, a: int) -> np.ndarray:
    """The rotation half-angle (radians, ``theta/2``) a half-quaternion ``(w, a)`` pair
    encodes, recovered directly via ``atan2`` instead of the nonlinear raw components."""
    return np.arctan2(action[:, a], action[:, w])


def _half_quaternion_step(action: np.ndarray, w: int, a: int) -> np.ndarray:
    """Signed per-frame rotation step (radians) for a half-quaternion ``(w, a)`` pair: the
    shortest-path circular diff of its recovered half-angle, well-scaled and linear in the
    real rotation regardless of where ``w``/``a`` individually sit -- unlike diffing ``w``
    or ``a`` directly, which is most insensitive to real motion exactly where this
    representation spends almost all its time (``theta`` near 0, i.e. ``w`` near +-1).
    """
    return _wrap_pi(np.diff(_half_quaternion_angle(action, w, a)))


def _half_quaternion_dataset_stats(
    action_names: list[str] | None,
    allA: np.ndarray,
    actions: list[np.ndarray],
    cfg: Config,
) -> list[tuple[int, int, float, float]]:
    """For each detected half-quaternion pair (``_half_quaternion_action_groups``), the
    dataset-wide scale (robust IQR of the recovered rotation half-angle, see
    ``_half_quaternion_angle``) and 99th-percentile normalised step -- computed the exact
    same way ``DatasetContext.build`` computes every other action dim's ``scale``/
    ``step_p99``, just on the derived angle instead of the raw, nonlinear components.
    Returns ``(w, a, scale, step_p99)`` tuples; a pair whose angle never varies at all
    across the dataset (the base never rotates) is left out, same as any other constant
    dim.
    """
    out = []
    for w, a in _half_quaternion_action_groups(action_names, allA, cfg):
        half_theta = _half_quaternion_angle(allA, w, a)
        finite = np.isfinite(half_theta)
        if finite.sum() < 2:
            continue
        q75, q25 = np.nanpercentile(half_theta[finite], [75, 25])
        scale = (q75 - q25) / 1.349
        std = float(np.nanstd(half_theta[finite]))
        scale = scale if scale > 1e-9 else std
        if scale <= 1e-9:
            continue
        dtheta = np.concatenate(
            [_half_quaternion_step(act, w, a) for act in actions if len(act) > 1]
        )
        if dtheta.size == 0:
            continue
        p99 = float(np.nanpercentile(np.abs(dtheta) / scale, 99))
        if p99 <= 1e-9:
            continue
        out.append((w, a, scale, p99))
    return out


def _apply_half_quaternion_steps(
    step: np.ndarray, action: np.ndarray, groups: list[tuple[int, int, float]]
) -> np.ndarray:
    """Replace a half-quaternion pair's own component steps in ``step`` with the shared,
    physically meaningful rotation-angle step (see ``_half_quaternion_step``), scaled by
    the dataset-wide spread of that angle (``DatasetContext.build``) instead of either raw
    component's own (misleadingly tiny or nonlinear) scale.
    """
    if not groups:
        return step
    out = step.copy()
    for w, a, scale in groups:
        dtheta = _half_quaternion_step(action, w, a) / scale
        out[:, w] = dtheta
        out[:, a] = dtheta
    return out


def _correct_quaternion_signs(
    action: np.ndarray, groups: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Return a copy of ``action`` with each quaternion group's sign made continuous
    frame-to-frame.

    Found on a real Hub dataset beyond the existing validation set
    (``adityx23/icl-dataset``, a bimanual arm teleoperated via end-effector pose): its
    ``left/right_ee.qw/qx/qy/qz`` action dims flip sign outright between two consecutive
    frames (confirmed directly: the dot product of the two frames' quaternions is exactly
    -1.0), which plain per-dim diffing reads as all four dims jumping by up to their full
    range in a single frame -- but a unit quaternion ``q`` and its negation ``-q`` represent
    the *exact same* orientation (the standard double-cover property of the representation),
    so nothing about the robot's pose actually changed. For each group, the sign of every
    frame after the first is flipped (cumulatively) whenever its raw dot product with the
    previous frame is negative, which removes exactly this artifact and nothing else: two
    genuinely close orientations already have a positive dot product and are untouched.
    """
    if not groups:
        return action
    out = action.copy()
    for cols in groups:
        q = out[:, cols]
        if len(q) < 2:
            continue
        raw_dot = np.sum(q[:-1] * q[1:], axis=1)
        sign = np.where(raw_dot >= 0, 1.0, -1.0)
        sign = np.where(np.isfinite(raw_dot), sign, 1.0)  # a non-finite frame: don't flip
        s = np.concatenate([[1.0], np.cumprod(sign)])
        out[:, cols] = q * s[:, None]
    return out


def _bridge_sustained_motion_gaps(big: np.ndarray, step: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill a short, same-direction gap between two big-step frames on the same dim.

    Found on a real dataset (``RoboCOIN/Galbot_G1_load_floor_trash_3``, a wheeled-base
    humanoid): its base orientation is logged as a quaternion z/w pair, and ``w`` sits
    within 0.045 of 1.0 for virtually the entire dataset (the robot rarely rotates its
    base), so its own IQR-based ``scale`` -- and therefore ``step_p99`` -- is tiny. A
    genuine, continuous, smooth base rotation then produces a long run of frames whose
    step ratio exceeds ``spike_factor * step_p99``, exactly the already-handled "sustained
    ramp" case (see ``check_smoothness``) -- but ordinary frame-to-frame measurement noise
    occasionally drops one or two consecutive frames' ratio back under that threshold mid-
    turn, since the motion isn't perfectly uniform. ``_runs`` only merges *literally
    consecutive* big frames, so what is physically one continuous rotation was split into
    8-22 separate "jumps" per episode (several hitting the check's max penalty) instead of
    the one real event it is. Bridges a gap of up to ``max_gap`` frames between two big
    frames on the *same dim* only when the step's sign doesn't change across the gap, so
    two genuinely separate, oppositely-signed excursions close together are never merged
    (confirmed on the real dataset: every genuinely distinct rotation event there is
    hundreds of frames from the next, far past any reasonable gap tolerance).
    """
    if max_gap <= 0:
        return big
    out = big.copy()
    for d in range(big.shape[1]):
        idx = np.flatnonzero(big[:, d])
        if len(idx) < 2:
            continue
        gaps = np.diff(idx)
        bridge = (gaps > 1) & (gaps <= max_gap + 1)
        for start, end in zip(idx[:-1][bridge], idx[1:][bridge], strict=True):
            if np.sign(step[start, d]) == np.sign(step[end, d]):
                out[start + 1 : end, d] = True
    return out


def _dataset_wide_start_transient_dims(
    step_arrays: list[np.ndarray],
    step_p99: np.ndarray,
    spike_factor: float,
    window: int,
    min_frac: float,
) -> np.ndarray:
    """Action dims with a "big" step (exceeding ``spike_factor * step_p99``) somewhere in
    the first ``window`` frames -- the one span every episode can be compared at regardless
    of its own length -- in at least ``min_frac`` of the dataset's episodes.

    Found on real Hub datasets (``lerobot/aloha_sim_insertion_scripted``,
    ``lerobot/aloha_sim_transfer_cube_scripted``): 15/15 episodes of each carried an
    identical "1 abrupt action jump(s)" smoothness flag, always at step-index 0-2 of the
    episode, on the bimanual arms' shoulder and wrist joints -- confirmed directly that the
    flagged steps are nearly byte-identical across every episode (e.g. ``left_shoulder``'s
    first three steps: -0.362, -0.481/-0.482, -0.272..-0.275 on all 15), though not every
    dim's own big step lands at exactly the same step-index: the shoulder moves first
    (step-index 0), the wrist follows one frame later (step-index 1), as one continuous
    multi-joint settling motion. This is a scripted policy resetting to the exact same
    fixed pose before every recording and then snapping to the task's actual start pose in
    the first couple of frames -- a property of the *scripted controller*, not of any
    individual demo, since it recurs on the same dims with nearly the same magnitude on
    literally every episode. The matching "_human" (teleoperated) release of the same two
    tasks has no such pattern and scores cleanly, confirming this is specific to a
    scripted/replayed episode's deterministic reset, not an inherent property of the task.

    Requiring (nearly) every episode to show it, rather than excluding the dim outright
    like the gripper/noise-dominated-dim exclusions do, means a real teleop dataset where a
    recording genuinely starts mid-motion on just a handful of episodes is still flagged on
    those episodes -- only a dataset-wide, start-of-episode repeat is treated as a
    controller artifact. Skipped below 5 qualifying episodes, the same floor used by the
    other dataset-wide baselines (``stale_state_baseline``, ``sync_corr_baseline``).
    """
    out = np.zeros(step_p99.shape, dtype=bool)
    qualifying = [s for s in step_arrays if len(s) > 0]
    if len(qualifying) < 5:
        return out
    limit = spike_factor * step_p99
    counts = np.zeros(step_p99.shape)
    for s in qualifying:
        w = min(window, len(s))
        counts += (np.abs(s[:w]) > limit).any(axis=0)
    frac = counts / len(qualifying)
    return np.isfinite(step_p99) & (frac >= min_frac)


def _dataset_wide_end_frame_glitch(
    episodes: list[Episode],
    step_arrays: list[np.ndarray],
    step_p99: np.ndarray,
    spike_factor: float,
    tail_s: float,
    min_frac: float,
) -> bool:
    """Whether at least ``min_frac`` of the dataset's episodes have a big step (exceeding
    ``spike_factor * step_p99``) on *some* action dim somewhere in the final ``tail_s``
    seconds of the episode -- a time window, not a frame count, since this ending takes a
    variable number of frames to settle episode to episode -- regardless of which dim,
    unlike ``_dataset_wide_start_transient_dims``'s per-dim recurrence test. The
    end-of-episode mirror of ``_dataset_wide_start_frame_glitch``.

    Found on a real Hub dataset (``etince11e/bi_arx5_quest_webxr_test``, a bimanual arm
    teleoperated via a VR/WebXR headset, 6D continuous-rotation ``*_tcp.r1``..``r6`` action
    dims): every one of 15/15 episodes carried a `smoothness` "abrupt action jump(s)" flag
    (mean score 88.4, every episode below 100), always within the episode's last ~0.6-3.1s,
    consistent with the end-effector pose snapping back toward a near-upright orientation
    the instant the VR controller is released at the end of the recording -- confirmed
    directly that *some* rotation dim always glitches there, but, like the redundant-pose
    case below, scattered across a different, inconsistent subset of the six rotation dims
    each time (e.g. ``right_tcp.r2``/``r4``/``r6`` on one episode, ``left_tcp.r4``/``r5`` on
    another), so no individual dim's own per-dim recurrence ever reaches
    ``_dataset_wide_start_transient_dims``'s style of threshold even though virtually every
    episode shows this same tail-window glitch somewhere -- confirmed directly by trying the
    per-dim version of this check first: it left every one of these dims unsuppressed and
    the dataset still mean-scored 88.4. Time-based (rather than frame-count) so it still
    lands on the right window regardless of a dataset's fps or per-episode length, unlike
    the start-of-episode glitch, which is anchored to step-index 0 exactly because a warm-
    up artifact happens at the very first logged sample regardless of how long the episode
    runs afterward.

    Requiring (nearly) every episode to show it, rather than excluding any dim outright,
    means a real teleop dataset where a recording genuinely ends mid-motion on just a
    handful of episodes is still flagged on those. Skipped below 5 qualifying episodes, the
    same floor used by the other dataset-wide baselines.
    """
    qualifying = [(s, ep) for s, ep in zip(step_arrays, episodes, strict=True) if len(s) > 0]
    if len(qualifying) < 5:
        return False
    limit = spike_factor * step_p99
    hits = 0
    for s, ep in qualifying:
        tail_start = ep.timestamps[-1] - tail_s
        in_tail = ep.timestamps[1 : len(s) + 1] >= tail_start
        if in_tail.any() and np.any(np.abs(s[in_tail]) > limit):
            hits += 1
    return hits / len(qualifying) >= min_frac


def _suppress_start_transient(
    big: np.ndarray, start_transient_dims: np.ndarray, window: int
) -> None:
    """Clear every big-step flag in the first ``window`` frames of the episode for a dim
    identified as a dataset-wide scripted-reset transient (see
    ``_dataset_wide_start_transient_dims``). A later jump on the same dim, once the episode
    has settled into its own task, is unaffected. Mutates ``big`` in place.
    """
    w = min(window, len(big))
    for d in np.flatnonzero(start_transient_dims):
        big[:w, d] = False


def _suppress_end_frame_glitch(big: np.ndarray, timestamps: np.ndarray, tail_s: float) -> None:
    """Clear every big-step flag, on every dim, within the final ``tail_s`` seconds of the
    episode once a dataset-wide end-of-episode glitch has been identified (see
    ``_dataset_wide_end_frame_glitch``). An earlier jump anywhere before that tail window,
    while the episode is still doing its own task, is unaffected. Mutates ``big`` in place.
    """
    tail_start = timestamps[-1] - tail_s
    in_tail = timestamps[1 : len(big) + 1] >= tail_start
    big[in_tail, :] = False


def _dataset_wide_start_frame_glitch(
    step_arrays: list[np.ndarray],
    step_p99: np.ndarray,
    spike_factor: float,
    min_frac: float,
) -> bool:
    """Whether at least ``min_frac`` of the dataset's episodes have a big step (exceeding
    ``spike_factor * step_p99``) on *some* action dim at the episode's very first step
    (step-index 0 only) -- regardless of which dim, unlike
    ``_dataset_wide_start_transient_dims``'s per-dim recurrence test.

    Found on a real Hub dataset (``unitreerobotics/G1_WBT_Inspire_Sort_Fruit``, a bimanual
    whole-body-tracking humanoid whose 78-dim action space reports the same handful of
    physical joints a second and third time as forward-kinematics-derived end-effector/
    torso/camera poses in two reference frames): 10/15 episodes carried a `smoothness` "1
    abrupt action jump(s)" flag, always at step-index 0, but scattered across a different,
    essentially random subset of the redundant pose dims each time (confirmed directly:
    dims 34/46/70 flagged on one episode, dims 37/47/61/71 on another, no two episodes
    sharing the same flagged set). Direct inspection found frame 0's own raw value is an
    outlier relative to the rest of that same episode -- e.g. one dim's frame-1 value
    clusters 0.13-0.21 across every episode of the dataset, while its frame-0 value ranges
    -0.10 to 0.49 -- consistent with the state estimator/forward-kinematics pipeline behind
    these derived poses not having converged yet at the very first logged sample, so
    whichever dims happen to differ most from the episode's actual start pose register a
    "jump" from that one throwaway sample. Because *which* dim gets hit varies episode to
    episode, no single dim ever reaches ``_dataset_wide_start_transient_dims``'s own
    ``min_frac`` (0.9) on its own, even though virtually every episode shows this same
    single-frame glitch somewhere -- ``min_frac`` here (0.5) is deliberately lower, since
    the defect this is built for is specifically one where no individual dim's own count
    would ever clear a higher bar. Restricted to step-index 0 only, not a window, since
    that is the one sample an unconverged estimator would specifically produce before
    locking onto the real pose -- a dataset with no such recorder/estimator warm-up quirk
    has no reason for this many episodes to independently jump on step 0 by coincidence.
    Skipped below 5 qualifying episodes, the same floor used by the other dataset-wide
    baselines.
    """
    qualifying = [s for s in step_arrays if len(s) > 0]
    if len(qualifying) < 5:
        return False
    limit = spike_factor * step_p99
    hits = sum(1 for s in qualifying if np.any(np.abs(s[0]) > limit))
    return hits / len(qualifying) >= min_frac


def _shared_value_prefix_for_group(
    actions: list[np.ndarray],
    scale: np.ndarray,
    min_frac: float,
    tol_frac: float,
) -> np.ndarray:
    """Per-dim count of leading frames, from episode start, whose raw action *value*
    (not step) is nearly identical -- within ``tol_frac * scale[d]`` -- across at least
    ``min_frac`` of ``actions``. Skipped (all zero) below 5 qualifying episodes, the same
    floor used by the other dataset-wide baselines. See
    ``_dataset_wide_shared_value_prefix_frames``, which groups episodes by task before
    calling this.
    """
    n_dims = scale.shape[0]
    qualifying = [a for a in actions if len(a) > 0]
    if len(qualifying) < 5:
        return np.zeros(n_dims, dtype=np.int64)
    n_total = len(qualifying)
    max_len = max(len(a) for a in qualifying)
    stacked = np.full((n_total, max_len, n_dims), np.nan)
    for i, a in enumerate(qualifying):
        stacked[i, : len(a)] = a
    valid_count = np.isfinite(stacked).sum(axis=0)
    enough = valid_count >= min_frac * n_total
    value_range = np.nanmax(stacked, axis=0) - np.nanmin(stacked, axis=0)
    tol = tol_frac * np.where(np.isfinite(scale), scale, 0.0)[None, :]
    shared = enough & np.isfinite(value_range) & (value_range <= tol)
    prefix_len = np.zeros(n_dims, dtype=np.int64)
    for d in range(n_dims):
        diverge = np.flatnonzero(~shared[:, d])
        prefix_len[d] = int(diverge[0]) if len(diverge) else max_len
    return prefix_len


def _dataset_wide_shared_value_prefix_frames(
    actions: list[np.ndarray],
    tasks: list[str | None],
    scale: np.ndarray,
    min_frac: float,
    tol_frac: float,
) -> dict[str | None, np.ndarray]:
    """Per-task dict of the per-dim leading-frame counts from ``_shared_value_prefix_for_group``,
    grouping episodes by ``Episode.task`` before comparing them.

    Found on a real Hub dataset (``lerobot/metaworld_mt50``, a MuJoCo MetaWorld benchmark
    recorded from a scripted multi-phase policy, with a per-episode language ``task``
    string naming which of its 50 tasks that episode is): 20/20 episodes of one task have a
    byte-identical action trajectory on the `x`/`y` end-effector dims through step-index
    46 -- not just a frozen hold, but the whole scripted reach-and-settle motion up to that
    point, confirmed directly frame by frame -- then jump to the task's actual (randomised)
    target at step-index 46/47, exactly the already-handled "scripted controller resets
    before snapping to the real target" signature (see
    ``_dataset_wide_start_transient_dims``), just with the release 19-47 frames into the
    episode instead of in the first few, and with a per-episode release *magnitude* that
    depends on the randomised target rather than being itself consistent across episodes.
    That second difference is why the existing, magnitude-threshold-based detector misses
    it: only 6/20 episodes happened to have a release large enough to exceed
    ``spike_factor * step_p99``, so requiring ``min_frac`` of episodes to have a *big* step
    there (as the existing check does) falls well short even though literally every episode
    shares the identical lead-in and the identical release *position* -- the same "flagged
    only because of how the threshold happens to land" instability already guarded against
    elsewhere (``min_ldlj_diff``, ``stale_state_baseline``). Matching on the shared raw
    *value* up to that point, rather than on the release step's magnitude, catches this
    regardless of how large any one episode's release happens to be.

    Grouping by task matters because each of this dataset's 50 tasks has its own scripted
    trajectory: comparing across the whole, multi-task dataset at once (as a first version
    of this fix did) never finds a value shared by ``min_frac`` of *all* episodes, so it
    only ever helped on a single-task subset (e.g. ``--max-episodes 20`` happening to land
    on one task) and was a no-op on the full, 50-task dataset -- confirmed directly: byte-
    identical mean score and flag count on a 200-episode run with and without task
    grouping. A dataset with no per-episode task string (``Episode.task`` is ``None`` for
    every episode, true of most LeRobot datasets) falls into one ``None`` group containing
    every episode, identical to comparing across the whole dataset.

    Anchored at episode start for the same reason as the magnitude-based check: it is the
    one span every episode of a task can be compared at regardless of its own length. A
    real dataset where every episode happens to begin at the same calibrated rest pose
    (common for a physical arm) would need every one of those frames to be essentially
    bit-identical across at least ``min_frac`` of the group to match at all -- ordinary
    sensor noise, encoder jitter and human-to-human variation make that this exact for real
    recorded data, so this is specific to a replayed/scripted trajectory, not an artifact of
    a dataset that merely starts from a similar pose.
    """
    groups: dict[str | None, list[np.ndarray]] = {}
    for action, task in zip(actions, tasks, strict=True):
        if action is None or len(action) == 0:
            continue
        groups.setdefault(task, []).append(action)
    result: dict[str | None, np.ndarray] = {}
    for task, group in groups.items():
        prefix = _shared_value_prefix_for_group(group, scale, min_frac, tol_frac)
        if prefix.any():
            result[task] = prefix
    return result


def _suppress_shared_value_prefix(big: np.ndarray, prefix_frames: np.ndarray) -> None:
    """Clear every big-step flag within the dataset-wide shared leading trajectory
    identified by ``_dataset_wide_shared_value_prefix_frames``, including the step that
    exits it. A later jump on the same dim, once the episode has diverged from the shared
    lead-in, is unaffected. Mutates ``big`` in place.
    """
    for d in np.flatnonzero(prefix_frames > 0):
        w = min(int(prefix_frames[d]), len(big))
        big[:w, d] = False


def _speed(action: np.ndarray, scale: np.ndarray, fps: float) -> np.ndarray:
    """RMS speed across (scaled) action dims, one value per transition.

    Dims with ``scale`` set to NaN (constant across the whole dataset, excluded from
    spike/idle thresholds by ``DatasetContext.build``) are dropped per frame. A frame
    where *every* dim is excluded this way -- every action dim is constant dataset-wide,
    i.e. nothing in the dataset ever moves -- used to come out as ``nanmean`` of an
    all-NaN row: a ``RuntimeWarning`` and a ``NaN`` speed. That NaN then compared False to
    every idle threshold, so ``check_idle``'s absolute "no motion detected" fallback
    silently never fired on a dataset that's completely dead. "Every tracked dim held
    still" is a real zero speed, not an unknown one, so return 0 for that frame instead.
    """
    v = np.diff(action, axis=0) / scale * fps
    valid = np.isfinite(v)
    sq = np.where(valid, v * v, 0.0)
    counts = np.maximum(valid.sum(axis=1), 1)
    return np.sqrt(sq.sum(axis=1) / counts)


def _robust_z(x: float, population: np.ndarray) -> float:
    med = float(np.median(population))
    mad = float(np.median(np.abs(population - med))) * 1.4826
    if mad < 1e-9:
        return 0.0
    return (x - med) / mad


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True runs."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def check_timing(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    if ep.length < 2:
        return
    expected = 1.0 / ctx.fps
    dt = np.diff(ep.timestamps)
    non_monotonic = int((dt <= 0).sum())
    gaps = dt > cfg.gap_factor * expected
    dropped = int(np.round(dt[gaps] / expected).sum() - gaps.sum()) if gaps.any() else 0
    fi_steps = np.diff(ep.frame_index)
    fi_missing = int(np.clip(fi_steps - 1, 0, None).sum())
    out.metrics.update(
        dropped_frames=dropped,
        dropped_fraction=dropped / (ep.length + dropped),
        max_gap_s=float(dt.max()),
        non_monotonic_steps=non_monotonic,
        frame_index_missing=fi_missing,
    )
    if non_monotonic:
        out.flags.append(
            Flag("timing", ERROR, f"{non_monotonic} non-increasing timestamp step(s)", 30)
        )
    if dropped:
        frac = out.metrics["dropped_fraction"]
        out.flags.append(
            Flag(
                "timing",
                WARN if frac < 0.05 else ERROR,
                f"~{dropped} dropped frame(s) ({frac:.1%}), largest gap {dt.max():.3f}s",
                min(40.0, 300 * frac + 5),
            )
        )
    if fi_missing and not dropped:
        out.flags.append(Flag("timing", WARN, f"{fi_missing} missing frame_index value(s)", 10))


def check_metadata(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    if ep.meta_length is not None and ep.meta_length != ep.length:
        out.flags.append(
            Flag(
                "metadata",
                ERROR,
                f"metadata says {ep.meta_length} frames, data has {ep.length}",
                20,
            )
        )


def check_integrity(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    """Non-finite (NaN/Inf) value(s) in ``action`` or ``observation.state``: a corrupted
    write or sensor glitch. Every other check's thresholds come from robust statistics
    computed across the whole dataset (``DatasetContext.build``); without this check, a
    single bad frame in one episode is invisible on its own (``nanmean``/``nanpercentile``
    elsewhere just quietly drop it), yet the episode itself is unusable for training as-is."""
    bad = []
    for name, arr in (("action", ep.action), ("observation.state", ep.state)):
        if arr is None or arr.size == 0:
            continue
        n_bad = int((~np.isfinite(arr)).any(axis=1).sum())
        if n_bad:
            bad.append(f"{name} ({n_bad} frame(s))")
    if bad:
        out.flags.append(
            Flag("integrity", ERROR, "non-finite (NaN/Inf) value(s) in " + ", ".join(bad), 60.0)
        )


def check_video_sync(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    tolerance = cfg.gap_factor / ctx.fps
    data_duration = ep.length / ctx.fps
    bad = []
    for cam, (start, end) in ep.video_spans.items():
        if abs((end - start) - data_duration) > tolerance:
            bad.append(f"{cam} {end - start:.2f}s")
    if bad:
        out.flags.append(
            Flag(
                "video_sync",
                ERROR,
                f"video span != data duration {data_duration:.2f}s: " + ", ".join(bad),
                20,
            )
        )


def _dead_dataset_wide_cameras(episodes: list[Episode], cfg: Config) -> frozenset[str]:
    """Camera names that are near-black in *every* episode that reports stats for them.

    Found on a real Hub dataset beyond the existing validation set
    (``unitreerobotics/G1_Dex1_Assembling_Motor``, a Unitree G1 humanoid with two IR wrist
    cameras alongside two stereo head cameras and two regular wrist cameras): all 20/20
    episodes carried a `camera` ERROR for ``wrist_left_ir``/``wrist_right_ir`` (mean=0.000,
    std=0.000 -- not just near-black but bit-identical zero -- on literally every episode),
    at the check's max 50-point penalty each time (mean score 40.3, all 20 episodes below
    70), while the other four cameras had ordinary, varying, non-zero means on every one of
    the same episodes. ``check_camera``'s per-episode "disconnected camera or lens cap?"
    framing assumes an independent, per-recording hardware failure, but the exact same two
    cameras being zero on *every single episode of the whole dataset* -- with every other
    camera fine throughout -- is the signature of a sensor that was simply never populated
    for this recording setup (e.g. an IR stream not wired up or not needed for this task),
    the same "dataset-wide placeholder, not an independent per-episode defect" pattern
    already guarded against for a frozen action/state feature and a noise-dominated action
    dim. Flagging it as a disconnection 20 separate times, each costing up to 50 points,
    buries the dataset's real, otherwise-clean score under a problem no single episode can
    be trimmed or dropped to fix. A camera only counts as dataset-wide dead when it has
    stats in at least 2 episodes and is dead in all of them; if *every* camera in the
    dataset would qualify (the whole video pipeline failed, not one unused sensor), none are
    excluded, since that is a real, dataset-wide defect worth surfacing loudly rather than
    silencing entirely.
    """
    stats_by_camera: dict[str, list[tuple[float, float]]] = {}
    for ep in episodes:
        for cam, stat in ep.camera_stats.items():
            stats_by_camera.setdefault(cam, []).append(stat)
    if not stats_by_camera:
        return frozenset()
    dead = {
        cam
        for cam, stats in stats_by_camera.items()
        if len(stats) >= 2
        and all(
            mean <= cfg.camera_dark_mean_max and std <= cfg.camera_dark_std_max
            for mean, std in stats
        )
    }
    if dead == set(stats_by_camera):
        return frozenset()
    return frozenset(dead)


def check_camera(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    """A camera that's near-black for the whole episode: a disconnected camera, a lens cap
    left on, or video that failed to record. Uses the per-episode pixel mean/std LeRobot
    already writes to its own metadata (``meta/episodes`` on v3.0, ``episodes_stats.jsonl``
    on v2.x); no video file is ever opened. A camera that's near-black in *every* episode of
    the dataset (``ctx.dead_cameras``) is excluded -- see ``_dead_dataset_wide_cameras``."""
    if not ep.camera_stats:
        return
    dead = [
        f"{cam} (mean={mean:.3f}, std={std:.3f})"
        for cam, (mean, std) in sorted(ep.camera_stats.items())
        if cam not in ctx.dead_cameras
        and mean <= cfg.camera_dark_mean_max
        and std <= cfg.camera_dark_std_max
    ]
    if dead:
        out.metrics["camera_dead_count"] = len(dead)
        out.flags.append(
            Flag(
                "camera",
                ERROR,
                "near-black for the whole episode (disconnected camera or lens cap?): "
                + "; ".join(dead),
                min(50.0, 25.0 * len(dead)),
            )
        )


def check_video_freeze(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    """A camera that goes black, or a video file that fails to decode, partway through an
    episode: real, training-blocking defects that the metadata-only ``camera`` check can't
    see because it only has one mean/std for the whole episode. Opt-in (``--decode-video``):
    needs the optional ``av`` dependency and a local, already-downloaded dataset (v2.x or
    v3.0; see ``DatasetContext.video_root``), so ``ctx.video_root`` is ``None`` and this is
    a no-op for every other run, including the default one."""
    if ctx.video_root is None:
        return
    from demoqc import video

    for camera in ctx.camera_names:
        mean, _std = ep.camera_stats.get(camera, (1.0, 1.0))
        if mean <= cfg.camera_dark_mean_max:
            continue  # whole-episode dead camera; the cheaper `camera` check already flags it
        time_range = None
        if camera in ep.video_chunk_file:
            chunk_index, file_index = ep.video_chunk_file[camera]
            path = video.resolve_v3_video_path(
                ctx.video_root, ctx.video_path_template, chunk_index, file_index, camera
            )
            time_range = ep.video_spans.get(camera)
        else:
            path = video.resolve_v2_video_path(
                ctx.video_root, ctx.video_path_template, ctx.chunks_size, ep.index, camera
            )
        if not path.exists():
            continue
        samples = video.decode_samples(path, cfg.video_decode_max_samples, time_range=time_range)
        if not samples:
            out.flags.append(
                Flag("video_freeze", ERROR, f"{camera}: video file failed to decode", 40.0)
            )
            continue
        run = video.longest_dark_run(
            samples, cfg.camera_dark_mean_max, cfg.camera_dark_std_max, cfg.video_dark_run_min_frac
        )
        if run is not None:
            start_t, end_t = samples[run[0]].t, samples[run[1] - 1].t
            out.flags.append(
                Flag(
                    "video_freeze",
                    WARN,
                    f"{camera}: goes near-black from ~{start_t:.1f}s to ~{end_t:.1f}s "
                    "mid-episode (disconnected or occluded camera?)",
                    20.0,
                )
            )
            continue
        # A frozen-but-not-dark feed (stalled camera/recorder repeating the last frame) looks
        # just like a legitimately static scene -- e.g. the lead/trail idle time every episode
        # has -- unless the robot was actually moving while it happened. Only flag that case;
        # a frozen clip during real idle time isn't distinguishable from a fine, boring one.
        frozen = video.longest_frozen_run(
            samples, cfg.video_freeze_max_abs_diff, cfg.video_dark_run_min_frac
        )
        if frozen is not None:
            start_t, end_t = samples[frozen[0]].t, samples[frozen[1] - 1].t
            base = time_range[0] if time_range is not None else 0.0
            if _episode_moved(ep, ctx, start_t - base, end_t - base):
                out.flags.append(
                    Flag(
                        "video_freeze",
                        ERROR,
                        f"{camera}: frozen (no change) from ~{start_t:.1f}s to ~{end_t:.1f}s "
                        "while the robot kept moving (dropped frames or a stalled feed?)",
                        35.0,
                    )
                )


def _episode_moved(ep: Episode, ctx: DatasetContext, start_s: float, end_s: float) -> bool:
    """Whether the commanded action shows real motion for the *entire* ``[start_s, end_s)``
    window of ``ep`` (episode-relative seconds) -- the same "clearly moving" bar
    ``check_staleness`` uses, so a frozen camera during genuine idle time (common and
    harmless) isn't confused with one that stalled while the robot kept going (a real,
    missed-frame defect). Requires the *minimum* speed in the window, not just its max:
    a frozen-frame window is coarse (only a handful of sampled frames, seconds apart), and
    real validation found one spanning an episode's idle-to-moving transition -- almost
    entirely idle, but with the tail end just over the "moving" bar -- flagged by a max-based
    check even though the camera wasn't frozen while the robot was actually moving.
    """
    if ep.action is None or ctx.action_scale is None or ep.length < 3:
        return False
    speed = _speed(ep.action, ctx.action_scale, ctx.fps)
    lo = max(0, int(start_s * ctx.fps))
    hi = min(len(speed), int(end_s * ctx.fps) + 1)
    if hi <= lo:
        return False
    return bool(np.min(speed[lo:hi]) > max(ctx.idle_speed, 1e-9) * 5)


def check_idle(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    if ep.action is None or ctx.action_scale is None:
        return
    if ep.length < 3:
        # Too short to compute the smoothed idle/lead/trail profile below (needs at least
        # a couple of real transitions), but a 1- or 2-frame episode is the most degenerate
        # "no motion" case there is -- an aborted recording that barely started -- and the
        # absolute no-motion fallback further down still applies to it. Returning here
        # unconditionally (the old behaviour) silently skipped it instead: a real so100_stacking
        # episode with a single frame scored 90.0 with no `idle` flag at all, while a 14-frame
        # episode with the exact same bit-identical (zero-motion) action correctly scored 20.0
        # with an `idle: no motion detected` error -- the shortest, most broken recordings were
        # the only ones this check stayed silent on.
        speed = _speed(ep.action, ctx.action_scale, ctx.fps)
        if len(speed) == 0 or bool(np.all(speed < max(ctx.idle_speed, 1e-9))):
            out.metrics.update(idle_fraction=1.0, lead_idle_s=ep.length / ctx.fps, trail_idle_s=0.0)
            out.flags.append(Flag("idle", ERROR, "no motion detected in the whole episode", 60))
        return
    speed = _speed(ep.action, ctx.action_scale, ctx.fps)
    win = max(1, int(round(cfg.idle_smoothing_s * ctx.fps)))
    if win > 1 and len(speed) >= win:
        speed = np.convolve(speed, np.ones(win) / win, mode="same")
    # floored like check_staleness/_episode_moved: idle_speed is 0.1 * the dataset's own
    # p75 speed, which is exactly 0 when the dataset has (almost) no real motion anywhere
    # -- "speed < 0" can then never be true, so a completely dead episode would otherwise
    # never trip the "no motion detected" fallback below.
    idle = speed < max(ctx.idle_speed, 1e-9)
    fps = ctx.fps
    moving = np.flatnonzero(~idle)
    if len(moving) == 0:
        out.metrics.update(idle_fraction=1.0, lead_idle_s=ep.length / fps, trail_idle_s=0.0)
        out.flags.append(Flag("idle", ERROR, "no motion detected in the whole episode", 60))
        return

    lead, trail = int(moving[0]), int(len(idle) - 1 - moving[-1])
    interior = idle[moving[0] : moving[-1] + 1]
    longest_pause = max((e - s for s, e in _runs(interior)), default=0)
    out.metrics.update(
        idle_fraction=float(idle.mean()),
        lead_idle_s=lead / fps,
        trail_idle_s=trail / fps,
        longest_pause_s=longest_pause / fps,
    )

    trimmable = (lead + trail) / fps
    if trimmable >= cfg.min_trimmable_idle_s:
        pad = int(round(cfg.trim_pad_s * fps))
        start = max(0, lead - pad)
        end = min(ep.length, ep.length - trail + pad)
        out.trim = (start, end)
        out.flags.append(
            Flag(
                "idle",
                INFO,
                f"{trimmable:.1f}s idle at start/end (lead {lead / fps:.1f}s, "
                f"trail {trail / fps:.1f}s); trim to frames [{start}, {end})",
                min(10.0, 2 * trimmable),
            )
        )
    if out.metrics["idle_fraction"] > cfg.max_idle_fraction:
        frac = out.metrics["idle_fraction"]
        out.flags.append(
            Flag(
                "idle", WARN, f"idle {frac:.0%} of the episode", (frac - cfg.max_idle_fraction) * 50
            )
        )
    if longest_pause / fps > cfg.max_pause_s:
        out.flags.append(
            Flag("idle", WARN, f"operator paused {longest_pause / fps:.1f}s mid-episode", 5)
        )


def check_smoothness(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    if ep.action is None or ctx.action_scale is None or ep.length < 3:
        return
    corrected_action = _correct_quaternion_signs(ep.action, ctx.quaternion_groups)
    step = _angular_diff(corrected_action, ctx.angular_dims) / ctx.action_scale
    if ctx.half_quaternion_groups:
        step = _apply_half_quaternion_steps(step, corrected_action, ctx.half_quaternion_groups)
    limit = cfg.spike_factor * ctx.step_p99
    big = np.abs(step) > limit
    if ctx.angular_pairs:
        _suppress_gimbal_lock_pairs(ep.action, big, ctx.angular_pairs, cfg.angular_pair_cancel_frac)
    if ctx.rotation_vector_groups:
        _suppress_rotation_vector_flips(
            ep.action, big, ctx.rotation_vector_groups, cfg.rotvec_pi_tol, cfg.rotvec_cancel_frac
        )
    if ctx.start_transient_dims is not None and ctx.start_transient_dims.any():
        _suppress_start_transient(big, ctx.start_transient_dims, cfg.start_transient_window_frames)
    if ctx.start_frame_glitch:
        # The dataset-wide start-of-episode artifact this guards against isn't always a
        # one-sided jump at step-index 0 (raw frame 0 -> 1): on a real dataset
        # (unitreerobotics/G1_WBT_Inspire_Push_Wheelchair) it's a single corrupted sample
        # at raw frame 1 that reverts by raw frame 2 -- e.g. base_command.vx sits near 0,
        # spikes to -78..-112 for exactly one frame, then returns to its normal <3 range --
        # so step-index 0 and step-index 1 are both big, with opposite sign, on the same
        # dim: a reversal. Clearing big[0, :] alone leaves step-index 1 dangling once its
        # reversal partner at index 0 is gone, which the reversal/spike detection below
        # would otherwise have consumed as one spike; it instead surfaces as a brand-new
        # "abrupt action jump" on 8/15 episodes (none of them a real defect: the dataset's
        # own task motion is untouched, confirmed by the value settling back into the same
        # <3 range other episodes never leave). Clear index 1 too for any dim whose index-0/
        # index-1 steps already form this same-dim reversal, so the recurring artifact is
        # fully suppressed instead of leaving a residual jump.
        carryover_reversal = big[0] & big[1] & (np.sign(step[0]) != np.sign(step[1]))
        big[1, carryover_reversal] = False
        big[0, :] = False
    if ctx.end_frame_glitch:
        _suppress_end_frame_glitch(big, ep.timestamps, cfg.end_frame_glitch_tail_s)
    task_prefix_frames = ctx.shared_prefix_frames.get(ep.task)
    if task_prefix_frames is not None:
        _suppress_shared_value_prefix(big, task_prefix_frames)
    any_big = big.any(axis=1)
    # a glitch is a large step immediately reversed by a large step on the same dim. This
    # must run on the *un-bridged* big frames: bridging below fills in frames whose own
    # step is small (that's the point), and running reversal detection on those too would
    # read ordinary small-amplitude noise at a bridged frame as a brand-new spike that
    # didn't exist before bridging.
    reversal = big[:-1] & big[1:] & (np.sign(step[:-1]) != np.sign(step[1:]))
    frame_reversal = reversal.any(axis=1)
    spikes = int(frame_reversal.sum())
    # each spike's up/down pair of frames is consumed by that spike, not also counted as
    # a jump. Of what's left, a *sustained run* of consecutive big frames in the same
    # direction (e.g. a multi-fingered hand closing quickly: many frames in a row with a
    # step far above this dim's usual near-zero idle step, but each one continuing smoothly
    # from the last) is one continuous fast motion, not one "abrupt jump" per frame it
    # spans -- found on a real dataset (zekaiwang/trex_dataset) whose dexterous-hand finger
    # targets sit still almost the whole episode, so step_p99 for those dims is tiny, and a
    # single smooth, monotonic grasp closing over ~20 frames was reported as "20 abrupt
    # action jumps" even though none of those steps is actually discontinuous. A gap of a
    # frame or two below the big-step threshold, in the middle of an otherwise continuous,
    # same-direction run (ordinary measurement noise, not a pause), is bridged the same way
    # before counting runs (see ``_bridge_sustained_motion_gaps``).
    bridged = _bridge_sustained_motion_gaps(big, step, cfg.smoothness_ramp_gap_frames)
    any_bridged = bridged.any(axis=1)
    consumed = np.zeros_like(any_big)
    consumed[:-1] |= frame_reversal
    consumed[1:] |= frame_reversal
    jumps = len(_runs(any_bridged & ~consumed))
    out.metrics.update(spikes=spikes, jumps=jumps)
    if spikes:
        out.flags.append(
            Flag(
                "smoothness",
                WARN,
                f"{spikes} single-frame action spike(s) (sensor glitch?)",
                min(25.0, 8.0 * spikes),
            )
        )
    if jumps > 0:
        out.flags.append(
            Flag("smoothness", WARN, f"{jumps} abrupt action jump(s)", min(20.0, 5.0 * jumps))
        )

    start, end = out.trim or (0, ep.length)
    seg = corrected_action[start:end] / ctx.action_scale
    # A gripper dim's deliberate, near-instantaneous full-range snap during a grasp/release
    # dwarfs the jerk contribution of every genuinely continuous joint dim -- the same
    # near-binary-actuator pattern already excluded from jump/spike detection by
    # ``_exclude_gripper_dims``, just not yet extended to this check's LDLJ trajectory.
    # Found on the existing validation set itself (``shylee/so100_cube``): 8 episodes
    # carry a "much jerkier than peers" flag (smoothness z=-3.0 to -4.4) purely because
    # their single ``main_gripper`` dim closes/opens once more than most peers do, with
    # the arm joints (``main_shoulder_pan``..``main_wrist_roll``) just as smooth as every
    # other episode's; excluding the gripper dim drops every one of those 8 below the
    # z=-3.0 threshold (z=-0.58 to -2.62), confirmed by direct before/after comparison.
    ldlj_dims = np.isfinite(ctx.action_scale)
    if ctx.gripper_dims or ctx.velocity_dims:
        ldlj_dims = ldlj_dims.copy()
        ldlj_dims[ctx.gripper_dims] = False
        # a velocity command's instant start/stop step is just as dwarfing to the jerk
        # integral as a gripper's snap, for the same reason (see _exclude_velocity_dims).
        ldlj_dims[ctx.velocity_dims] = False
    seg = seg[:, ldlj_dims]
    if seg.shape[1] > 0 and len(seg) >= 10:
        out.metrics["ldlj"] = _ldlj(seg, ctx.fps)


def _ldlj(pos: np.ndarray, fps: float) -> float:
    """Log dimensionless jerk of a trajectory; higher (closer to 0) is smoother."""
    dt = 1.0 / fps
    vel = np.diff(pos, axis=0) / dt
    jerk = np.diff(pos, n=3, axis=0) / dt**3
    v_peak = float(np.linalg.norm(vel, axis=1).max())
    if v_peak < 1e-9:
        return float("nan")
    duration = len(pos) * dt
    integral = float((np.linalg.norm(jerk, axis=1) ** 2).sum() * dt)
    return float(-np.log(duration**3 / v_peak**2 * integral + 1e-12))


def _stale_mask(
    action: np.ndarray, state: np.ndarray, scale: np.ndarray, idle_speed: float, fps: float
) -> np.ndarray:
    """Per-transition mask: ``observation.state`` repeated bit-for-bit while ``action`` moves."""
    repeated = np.all(np.diff(state, axis=0) == 0, axis=1)
    moving = _speed(action, scale, fps) > max(idle_speed, 1e-9) * 5
    return repeated & moving


def check_staleness(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    """Observation repeated bit-for-bit while the commanded action moves: a stale read.

    Flags an episode only if its stale fraction materially *exceeds the dataset's own
    baseline* (``ctx.stale_state_baseline``), not a fixed absolute fraction. Found on a real
    Hub dataset (``RoboCOIN/Galbot_G1_bag_table_trash_1``, a wheeled-base humanoid): every one
    of its 15 episodes had `observation.state` bit-identical to the previous frame on a tight,
    consistent ~22% of moving frames (confirmed across every one of the 38 action/state dims,
    correlated together, not just the chassis/base dims) -- the state message is evidently
    published at a lower rate than the 30 fps logging rate and repeated to fill in-between
    frames, a hardware/recorder characteristic of this platform, not a localized sensor glitch.
    The old fixed `stale_state_max_fraction` (0.1) flagged every episode (mean score 77.3 on an
    otherwise-clean dataset) for exactly the same reason the `length`/`ldlj_z` checks already
    guard against a tiny-spread false positive, just via an absolute threshold instead of a
    MAD this time. A dataset with no such baseline (``ctx.stale_state_baseline`` near 0, true
    of every dataset in the existing validation set) makes this a no-op: ``excess`` reduces to
    the old ``frac`` and the comparison is unchanged.

    Skipped entirely when ``ctx.state_degenerate`` -- ``observation.state`` is an unpopulated
    placeholder, bit-identical across every frame of every episode in the dataset, rather than
    a real sensor reading. ``_stale_mask``'s bit-for-bit repeat test then trivially fires on
    *every* frame where the action happens to be moving, by construction, with nothing to do
    with the sensor actually stalling -- the same "the data never carried this signal" case
    already handled for ``check_idle`` (see ``Dataset``'s "never vary across any frame"
    warning), just not yet guarded here, since this check reads ``state`` bit-for-bit instead
    of through ``ctx.action_scale``.
    """
    if (
        ep.state is None
        or ep.action is None
        or ctx.action_scale is None
        or ep.length < 3
        or ctx.state_degenerate
    ):
        return
    stale = _stale_mask(ep.action, ep.state, ctx.action_scale, ctx.idle_speed, ctx.fps)
    frac = float(stale.mean())
    out.metrics["stale_state_fraction"] = frac
    excess = frac - ctx.stale_state_baseline
    if excess > cfg.stale_state_max_fraction:
        longest = max((e - s for s, e in _runs(stale)), default=0)
        baseline_note = (
            f"; dataset baseline {ctx.stale_state_baseline:.0%}"
            if ctx.stale_state_baseline > 1e-9
            else ""
        )
        out.flags.append(
            Flag(
                "stale_state",
                WARN,
                f"observation.state frozen on {frac:.0%} of moving frames "
                f"(longest run {longest} frames){baseline_note}",
                min(30.0, 100 * (excess - cfg.stale_state_max_fraction) + 10),
            )
        )


def _best_lag(a: np.ndarray, s: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag (in frames) and peak Pearson correlation that best aligns ``s[t + lag]`` with
    ``a[t]``, averaged over dims with enough variance in both signals. ``a`` and ``s`` are
    per-dim velocity series of equal length; a positive lag means ``s`` trails ``a``.

    Returns ``nan`` for the correlation when no lag in ``[-max_lag, max_lag]`` had enough
    overlapping samples to measure one at all (a very short episode, close to this
    function's own ``len(at) < 10`` floor, can fail that floor at *every* lag). Found on a
    real Hub dataset (``IPEC-COMMUNITY/kuka_lerobot``, 10 fps, many ~1s episodes): episodes
    right at `check_sync`'s own ``ep.length < 10`` minimum have a velocity series of only 9
    frames, shorter than 10 at every lag, so the loop below never updated the initial
    ``best_corr`` sentinel and it leaked out as the "measured" correlation -- an impossible
    value outside [-1, 1] (confirmed directly: `demoqc score` printed `r=-2.00` in a `sync`
    flag message). The same sentinel also polluted `_sync_corr_baseline`'s per-episode
    correlation list, dragging a dataset's median baseline down to near 0 and silently
    making the "weak correlation" check far too lenient dataset-wide once several episodes
    this short exist.
    """
    n = len(a)
    valid_a = a.std(axis=0) > 1e-9
    if not valid_a.any():
        return 0, 0.0
    best_lag, best_corr = 0, float("-inf")
    for lag in range(-max_lag, max_lag + 1):
        at, st = (a[: n - lag], s[lag:]) if lag >= 0 else (a[-lag:], s[: n + lag])
        if len(at) < 10:
            continue
        at, st = at[:, valid_a], st[:, valid_a]
        ok = st.std(axis=0) > 1e-9
        if not ok.any():
            continue
        at, st = at[:, ok] - at[:, ok].mean(axis=0), st[:, ok] - st[:, ok].mean(axis=0)
        num = (at * st).sum(axis=0)
        den = np.sqrt((at**2).sum(axis=0) * (st**2).sum(axis=0))
        avg_corr = float(np.mean(np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)))
        if avg_corr > best_corr:
            best_lag, best_corr = lag, avg_corr
    if best_corr == float("-inf"):
        return 0, float("nan")
    return best_lag, best_corr


def _sync_corr_baseline(
    episodes: list[Episode],
    sync_dims: tuple[list[int], list[int]] | None,
    max_lag_s: float,
    fps: float,
) -> float | None:
    """Dataset's own median per-episode sync peak correlation, or ``None`` below 5
    qualifying episodes (the same gate every other dataset-relative check uses).

    Found on real Hub datasets (``lerobot/LIBERO-Cosmos3``, ``lerobot/LIBERO_10-Cosmos3``):
    their ``action`` feature is an absolute target end-effector pose (position + a 6D
    rotation) in a different representation/frame than ``observation.state`` (position +
    axis-angle), rather than a direct per-joint command -- so even with no desync at all,
    the two streams' matched dims (position and a binary gripper) only ever reach a
    moderate correlation, confirmed directly: every one of 20 sampled episodes landed in a
    tight 0.30-0.53 band, with no separation between any "low" and "high" cluster, yet
    40-60% of episodes (whichever happened to fall under the fixed 0.4 cutoff) carried a
    "weak correlation" flag -- the exact fixed-absolute-threshold instability already fixed
    for ``stale_state``/``length``/``ldlj_z``, just not yet extended to this check.
    """
    if sync_dims is None:
        return None
    a_idx, s_idx = sync_dims
    max_lag = max(1, int(round(max_lag_s * fps)))
    corrs = []
    for ep in episodes:
        if ep.action is None or ep.state is None or ep.length < 10:
            continue
        if max(a_idx) >= ep.action.shape[1] or max(s_idx) >= ep.state.shape[1]:
            continue
        _, corr = _best_lag(
            np.diff(ep.action[:, a_idx], axis=0), np.diff(ep.state[:, s_idx], axis=0), max_lag
        )
        if not np.isnan(corr):
            corrs.append(corr)
    return float(np.median(corrs)) if len(corrs) >= 5 else None


def check_sync(ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult) -> None:
    """Estimate the lag between commanded ``action`` and observed ``observation.state``.

    A USB latency spike or a recorder bug desyncs the two streams for part of a recording
    session; that episode's best-fit lag will differ from its peers' even though each
    stream looks fine on its own.

    The "weak correlation" flag also requires a material drop from the dataset's own
    baseline correlation (``ctx.sync_corr_baseline``) once there's a reliable one -- some
    action encodings cap out at a moderate correlation for every episode with no desync at
    all; see ``_sync_corr_baseline``. A dataset with no such baseline (too few episodes, or
    unmatched/positionally-matched dims) falls back to the plain fixed cutoff, unchanged.
    """
    if ep.action is None or ep.state is None or ep.length < 10 or ctx.sync_dims is None:
        return
    a_idx, s_idx = ctx.sync_dims
    if max(a_idx) >= ep.action.shape[1] or max(s_idx) >= ep.state.shape[1]:
        return  # this episode's streams are narrower than the dataset's matched dims
    action, state = ep.action[:, a_idx], ep.state[:, s_idx]
    max_lag = max(1, int(round(cfg.sync_max_lag_s * ctx.fps)))
    lag, corr = _best_lag(np.diff(action, axis=0), np.diff(state, axis=0), max_lag)
    if np.isnan(corr):
        return  # too short, at every lag, to measure a correlation at all
    out.metrics.update(sync_lag_frames=float(lag), sync_lag_s=lag / ctx.fps, sync_peak_corr=corr)
    baseline = ctx.sync_corr_baseline
    if corr < cfg.sync_min_peak_corr and (
        baseline is None or baseline - corr > cfg.sync_corr_min_drop
    ):
        baseline_note = f" (dataset baseline r={baseline:.2f})" if baseline is not None else ""
        out.flags.append(
            Flag(
                "sync",
                WARN,
                f"action/observation.state correlation is weak (r={corr:.2f}); "
                f"lag estimate unreliable{baseline_note}",
                10,
            )
        )


def _hysteresis_state(pos: np.ndarray, mid: float, band: float) -> np.ndarray:
    """Binary open/closed state with hysteresis: only crosses when past ``mid +/- band``,
    so noise sitting near the midpoint doesn't register as a toggle."""
    state = np.empty(len(pos), dtype=bool)
    cur = bool(pos[0] > mid)
    for i, v in enumerate(pos):
        if v > mid + band:
            cur = True
        elif v < mid - band:
            cur = False
        state[i] = cur
    return state


def _max_in_window(times: np.ndarray, window_s: float) -> int:
    """Largest count of ``times`` falling within any ``window_s``-second span."""
    j, best = 0, 0
    for i in range(len(times)):
        while times[i] - times[j] > window_s:
            j += 1
        best = max(best, i - j + 1)
    return best


def _gripper_toggle_edges(pos: np.ndarray, scale: float, cfg: Config) -> np.ndarray | None:
    """Hysteresis-debounced open/close toggle edges (frame indices) for one gripper dim's
    episode trace, or ``None`` if the gripper barely moved this episode or its hysteresis
    band can't be trusted against the dim's own jitter -- see ``check_gripper_chatter``."""
    span = float(pos.max() - pos.min())
    if not np.isfinite(scale) or span < cfg.gripper_active_frac * scale:
        return None
    band = cfg.gripper_hysteresis_frac * span
    noise = float(np.median(np.abs(np.diff(pos))))
    if noise > 0 and band < cfg.gripper_chatter_band_noise_ratio * noise:
        return None
    mid = (float(pos.max()) + float(pos.min())) / 2
    state = _hysteresis_state(pos, mid, band)
    return np.flatnonzero(np.diff(state.astype(np.int8)) != 0) + 1


def _dataset_wide_gripper_release_tail_dims(
    episodes: list[Episode],
    gripper_chatter_dims: list[int],
    scale: np.ndarray,
    cfg: Config,
) -> frozenset[int]:
    """Gripper dims whose toggle edges cluster in the final ``gripper_chatter_tail_s``
    seconds of nearly every episode (``gripper_chatter_tail_min_frac``, min 5 qualifying
    episodes) -- a recorder's or task's own scripted release gesture at the end of every
    demo, not an idiosyncratic per-episode chatter burst.

    Found on a real Hub dataset beyond the existing validation set
    (``murobotics/handumi-towel-piper-562-640``, a bimanual towel-folding task, via
    ``list_datasets(filter="LeRobot", search="piper")``): 137/562 episodes carried a
    ``gripper_chatter`` flag on `right_gripper`` (mean score 96.9). Direct inspection of
    the raw dim found every episode makes the same two-stage open-close-open-close "fold
    the second corner, then put it down and let go" gesture a few seconds before the
    episode ends -- confirmed directly on a 10-episode sample (every one has >=1 toggle
    edge within ``gripper_chatter_tail_s`` of its own last frame) -- but only some
    episodes happen to have both sub-events land inside ``check_gripper_chatter``'s 1.0s
    counting window, purely from per-episode timing variance in exactly when that
    gesture starts. The rest of each episode (an earlier, genuine single grasp near the
    start) is unaffected, and a dim with no such dataset-wide tail pattern is unaffected
    entirely, so this is a no-op whenever a dataset's gripper simply opens/closes once
    and stays wherever the episode happens to end. ``gripper_chatter_tail_s`` (6.0s, well
    past this dataset's own 1-5s observed range) drops the flagged count to 9/562;
    the last few are a second, distinct recurring gesture around the episode's *middle*
    third rather than its tail, a known limitation of anchoring purely to the episode's
    last frame (see ROADMAP.md)."""
    tail_dims: set[int] = set()
    for dim in gripper_chatter_dims:
        total = 0
        tail_hits = 0
        for ep in episodes:
            if ep.action is None or ep.length < 5:
                continue
            edges = _gripper_toggle_edges(ep.action[:, dim], scale[dim], cfg)
            if edges is None:
                continue
            total += 1
            tail_start = ep.timestamps[-1] - cfg.gripper_chatter_tail_s
            if int(np.sum(ep.timestamps[edges] >= tail_start)) >= 2:
                tail_hits += 1
        if total >= 5 and tail_hits >= cfg.gripper_chatter_tail_min_frac * total:
            tail_dims.add(dim)
    return frozenset(tail_dims)


def check_gripper_chatter(
    ep: Episode, ctx: DatasetContext, cfg: Config, out: EpisodeResult
) -> None:
    """Rapid open/close toggling on a gripper dim: an anxious-squeeze teleop artifact, not
    a deliberate grasp. Gripper dims are found by feature name (``names`` in
    ``meta/info.json``); datasets without feature names skip this check. A VR-controller
    trigger/squeeze command axis is excluded when the dataset also logs the actual
    actuator position (see ``_gripper_chatter_dims``), since the command axis's own
    transmission noise doesn't reflect what the gripper actually did.

    A gripper dim belonging to an unused bimanual side (``_unused_side_dims``, e.g.
    ``left_gripper_open`` on a single-arm task on a dual-arm robot) is excluded from
    ``ctx.gripper_chatter_dims`` entirely (see ``DatasetContext.build``), not just given
    the usual per-episode "barely moved" pass below. Found on a real Hub dataset beyond
    the existing validation set (``RoboCOIN/AI2_Alphabot_2_pick_stirring_rod``, found via
    ``list_datasets(filter="LeRobot", sort="downloads")``): 13/20 episodes carried a
    `gripper_chatter` flag on `left_gripper_open`, a raw actuator-position reading that
    never leaves {1004, 1005} across all 20 episodes loaded (confirmed directly), while
    `right_gripper_open` -- the arm actually doing the pick -- ranges over 61-1004 with
    400+ distinct values. The per-episode "barely moved" exclusion just below compares
    each episode's own value span against ``ctx.action_scale[dim]``, a robust spread of
    *this same dim's own* dataset-wide values -- which degenerates for a dim that never
    does anything but jitter by its own sensor-quantization noise floor: the dataset-wide
    scale ends up on the same tiny order as that noise (confirmed: scale=0.102, computed
    as a raw-value std dominated entirely by the rare 1004/1005 flips), so any one
    episode's minimum-possible nonzero span (1.0, i.e. it contains at least one 1004 and
    one 1005 frame) always clears ``gripper_active_frac * scale`` -- there is no value of
    that fraction that fixes this, since the comparison is self-referential for a dim
    whose entire range *is* its own noise. `_unused_side_dims` already correctly flags
    this exact dim as unused (its dataset-wide scale sits 6800x below
    `right_gripper_open`'s, confirmed directly, same signature as the arm/eef dims it was
    built for), it just wasn't consulted here.

    The per-episode "barely moved" exclusion above still lets through a dim whose own
    span, though it clears that bar, is itself dominated by ordinary frame-to-frame sensor
    jitter rather than a deliberate open/close excursion -- found on a real Hub dataset
    (``unitreerobotics/G1_Dex3_Pouring_Dataset``, a dexterous bimanual hand): its
    ``kLeftHandMiddle0``/``kLeftHandIndex0`` per-finger joints (matched via the
    ``hand_middle``/``hand_index`` keywords) only ever move 0.01-0.04 rad within any one
    episode -- fine motor adjustment during the task, not a two-position snap -- so
    ``gripper_hysteresis_frac``'s 15%-of-span band (as little as ~0.002 rad) ends up no
    wider than the dim's own median per-frame step in that same episode (confirmed
    directly: band/median-step ratios of 2.4-6.8 on the four flagged episodes, vs. 20+ on
    every genuine gripper checked, including this file's own synthetic chatter fixtures),
    so ordinary jitter crosses the band back and forth repeatedly and reads as "chatter": 4/
    15 episodes flagged, none actually a deliberate open/close at all. A genuine two-
    position gripper holds steady near one setpoint for most of any one episode, so its
    frame-to-frame step is ~0 for the bulk of the episode regardless of how it's driven,
    giving an effectively infinite band/noise ratio; only a dim making continuous small
    adjustments has a non-trivial median step to compare against, so this needs no
    per-robot tuning. Median (not e.g. the 90th percentile) is used deliberately: a brief
    real chatter burst is a small fraction of a typical episode's frames, so the median
    stays pinned at the dim's steady-state noise floor even on the episode actually
    flagged, where a percentile closer to the tail could be pulled up by the chatter
    itself.

    A dim that clears every exclusion above can still have its toggle edges fall mostly
    within a dataset-wide scripted/habitual release gesture at the very end of the
    episode (``ctx.gripper_release_tail_dims``, see
    ``_dataset_wide_gripper_release_tail_dims``): those edges are dropped before counting
    toggles in the sliding window, since the same gesture recurring in nearly every
    episode is a property of the task/recorder, not this one demo's anxious squeeze."""
    if (
        not ctx.gripper_chatter_dims
        or ep.action is None
        or ctx.action_scale is None
        or ep.length < 5
    ):
        return
    worst_count, worst_dim = 0, None
    for dim in ctx.gripper_chatter_dims:
        pos = ep.action[:, dim]
        edges = _gripper_toggle_edges(pos, ctx.action_scale[dim], cfg)
        if edges is None:
            continue  # gripper barely moved, or its band is too tight to debounce reliably
        if dim in ctx.gripper_release_tail_dims:
            # a scripted/habitual release gesture at the end of nearly every episode of
            # this dataset, not this episode's own chatter -- see
            # _dataset_wide_gripper_release_tail_dims
            tail_start = ep.timestamps[-1] - cfg.gripper_chatter_tail_s
            edges = edges[ep.timestamps[edges] < tail_start]
        if len(edges) < cfg.gripper_chatter_min_toggles:
            continue
        count = _max_in_window(ep.timestamps[edges], cfg.gripper_chatter_window_s)
        if count > worst_count:
            worst_count, worst_dim = count, dim
    if worst_dim is None:
        return
    out.metrics["gripper_toggles_per_window"] = worst_count
    if worst_count >= cfg.gripper_chatter_min_toggles:
        out.flags.append(
            Flag(
                "gripper_chatter",
                WARN,
                f"gripper toggled {worst_count}x within {cfg.gripper_chatter_window_s:.1f}s "
                f"(dim {worst_dim}); chatter rather than a deliberate grasp?",
                min(20.0, 3.0 * worst_count),
            )
        )


def check_relative(
    results: list[EpisodeResult],
    ctx: DatasetContext,
    cfg: Config,
    disabled_checks: frozenset[str] = frozenset(),
) -> None:
    """Checks that compare an episode to its peers in the same dataset."""
    if len(results) < 5:
        return
    # Many recorders use a fixed episode duration, so compare active (trimmed) time and
    # require a material relative difference, not just a large z on a tiny spread.
    # Peers are grouped by ``Episode.task`` (one ``None`` group, i.e. the whole dataset,
    # when it carries no per-episode task string) the same way the LDLJ comparison below
    # already is: a multi-task dataset's own tasks can have systematically different
    # typical durations, not just episode-to-episode noise around one shared baseline.
    # Found on a real Hub dataset (villekuosmanen/move_objects_multitask, 58 tasks,
    # 140 episodes): a 3-episode "pick up the large pot with both hands and place it on
    # the shelf behind you" task (its own episodes 20.5-32.0s of active time) had its
    # longest episode flagged "unusually long" (z=4.4) purely because the other 57,
    # much quicker "pick up X and place it inside the cardboard box" tasks pull the
    # whole-dataset median down to 13.7s -- not a longer recording, that episode is the
    # longest of only 3 peers doing a task that's genuinely, consistently slower. A task
    # group smaller than ``min_length_peers`` gets no ``active_z`` and no flag at all,
    # the same "too few peers to know what's normal" fallback the LDLJ comparison below
    # already uses, since 2-4 peers' own median/MAD can't be trusted either way.
    if "length" not in disabled_checks:
        for r in results:
            r.metrics["active_s"] = _active_s(r)
        task_groups: dict[str | None, list[EpisodeResult]] = {}
        for r in results:
            task_groups.setdefault(r.task, []).append(r)
        for group in task_groups.values():
            if len(group) < cfg.min_length_peers:
                continue
            active = np.array([r.metrics["active_s"] for r in group])
            median = float(np.median(active))
            for r, value in zip(group, active, strict=True):
                z = _robust_z(value, active)
                r.metrics["active_z"] = z
                material = abs(value - median) > cfg.min_relative_length_diff * median
                if z < -cfg.outlier_z and material:
                    r.flags.append(
                        Flag(
                            "length",
                            WARN,
                            f"unusually short: {value:.1f}s of activity vs median "
                            f"{median:.1f}s (z={z:.1f}); aborted demo?",
                            10,
                        )
                    )
                elif z > cfg.outlier_z and material:
                    r.flags.append(
                        Flag(
                            "length",
                            INFO,
                            f"unusually long: {value:.1f}s of activity vs median "
                            f"{median:.1f}s (z={z:.1f})",
                            5,
                        )
                    )

    # LDLJ is a log, so a fixed gap in nats is a fixed *relative* change in the
    # underlying (always-positive) dimensionless jerk integral, regardless of this
    # dataset's own absolute LDLJ range -- unlike the length check above, there's no
    # natural "percent of the median" floor for a quantity that can be negative. A
    # task whose episodes are all a close variation on the same motion (most real
    # datasets) makes the *majority* cluster tightly, so the population MAD reflects
    # only that majority's tiny spread even when a handful of episodes sit well above
    # it (e.g. a few notably smoother demos) -- found on a real Hub dataset
    # (EPITECH-LILLE/eval_training): one episode (z=-3.6 on a 20-episode peer group)
    # had an LDLJ gap of only ~0.6 nats from the median, and the same episode, scored
    # against the full 40-episode dataset instead, had z=-0.68 (not flagged) for an
    # almost identical raw LDLJ -- the z-score, not the episode, had changed. Real
    # jerkier-than-peers episodes already in the validated benchmark set (e.g.
    # shylee/so100_cube, jccj/so100_block_in_cup) all have gaps of 1.4+ nats, well
    # clear of this floor.
    #
    # The ``min_ldlj_diff`` floor alone doesn't close this at the smallest peer
    # groups: found on a real Hub dataset (RoboCOIN/Galbot_G1_fold_clothes_1,
    # 20 episodes) scored with `--max-episodes 5` or `6` (the "quick preview of a
    # huge dataset" workflow this flag exists for) -- episode 0's LDLJ sits ~1.2-1.4
    # nats below the other 4-5 episodes' near-identical values, clearing both
    # ``jerk_z`` (z=-3.1 to -4.6) and ``min_ldlj_diff``, so it's flagged "much jerkier
    # than peers". Scored with 8+ episodes instead, several more episodes turn out to
    # share that same, ordinary LDLJ, and the larger population's own MAD makes the
    # z-score fall well short of the threshold -- the same "too few peers to know
    # what's normal" instability as the already-fixed EPITECH-LILLE case, just not
    # closed by a fixed nat floor alone when the tiny peer group's median/MAD fits
    # everything but the one episode being tested almost exactly.
    #
    # Peers are grouped by ``Episode.task`` (one ``None`` group, i.e. the whole
    # dataset, when it carries no per-episode task string) for the same reason
    # ``_dataset_wide_shared_value_prefix_frames`` already groups by task: a
    # multi-task dataset's own tasks can have systematically different jerk, not
    # just episode-to-episode noise around one shared baseline. Found on a real Hub
    # dataset (``villekuosmanen/kitchen_interactions``, 17 tasks): comparing a
    # single-arm "pick up the microwave lid" episode's LDLJ against a peer group
    # dominated by multi-step, bimanual "open the bin, place the item, close the
    # lid" episodes flagged 4/5 of that task's episodes "much jerkier than peers"
    # (z=-3.1 to -3.6) -- not a jerkier recording, just a shorter, simpler motion
    # scored against a baseline built from a different task's own typical jerk.
    task_groups: dict[str | None, list[EpisodeResult]] = {}
    for r in results:
        task_groups.setdefault(r.task, []).append(r)
    for group in task_groups.values():
        ldlj = np.array([r.metrics.get("ldlj", np.nan) for r in group])
        valid = ldlj[np.isfinite(ldlj)]
        if len(valid) < cfg.min_ldlj_peers:
            continue
        median_ldlj = float(np.median(valid))
        for r in group:
            value = r.metrics.get("ldlj")
            if value is None or not np.isfinite(value):
                continue
            z = _robust_z(value, valid)
            r.metrics["ldlj_z"] = z
            if z < cfg.jerk_z and median_ldlj - value > cfg.min_ldlj_diff:
                r.flags.append(
                    Flag(
                        "smoothness",
                        WARN,
                        f"much jerkier than peers (smoothness z={z:.1f})",
                        min(20.0, 4 * -z),
                    )
                )

    # only episodes whose own action/state correlation is trustworthy inform (and are
    # eligible for) the lag-outlier check; a low-corr episode is already flagged on its own
    confident = [
        r for r in results if r.metrics.get("sync_peak_corr", 0.0) >= cfg.sync_min_peak_corr
    ]
    if len(confident) < 5:
        return
    lags = np.array([r.metrics["sync_lag_frames"] for r in confident])
    median_lag = float(np.median(lags))
    for r in confident:
        lag = r.metrics["sync_lag_frames"]
        if abs(lag - median_lag) > cfg.sync_lag_outlier_frames:
            r.flags.append(
                Flag(
                    "sync",
                    WARN,
                    f"action/observation.state lag is {lag:.0f} frames vs dataset median "
                    f"{median_lag:.0f} (r={r.metrics['sync_peak_corr']:.2f}); possible bad sync",
                    min(25.0, 5 * abs(lag - median_lag)),
                )
            )


def _active_s(r: EpisodeResult) -> float:
    if "lead_idle_s" not in r.metrics:
        return r.duration_s
    return max(0.0, r.duration_s - r.metrics["lead_idle_s"] - r.metrics["trail_idle_s"])


EPISODE_CHECKS = [
    ("timing", check_timing),
    ("metadata", check_metadata),
    ("integrity", check_integrity),
    ("video_sync", check_video_sync),
    ("camera", check_camera),
    ("video_freeze", check_video_freeze),
    ("idle", check_idle),
    ("smoothness", check_smoothness),
    ("stale_state", check_staleness),
    ("sync", check_sync),
    ("gripper_chatter", check_gripper_chatter),
]

# Every name that can appear as a Flag.check, usable with --disable-check. "length" and
# "duplicate" aren't in EPISODE_CHECKS: "length" is only ever emitted by check_relative
# (no per-episode half to skip) and "duplicate" comes from dedupe.find_duplicates/
# flag_duplicates, run separately by the CLI.
CHECK_NAMES = tuple(name for name, _ in EPISODE_CHECKS) + ("length", "duplicate")


def evaluate(
    ds: Dataset,
    cfg: Config | None = None,
    disabled_checks: frozenset[str] = frozenset(),
    decode_video: bool = False,
) -> list[EpisodeResult]:
    cfg = cfg or Config()
    ctx = DatasetContext.build(ds, cfg, decode_video=decode_video)
    checks = [(name, fn) for name, fn in EPISODE_CHECKS if name not in disabled_checks]
    results = []
    for ep in ds.episodes:
        r = EpisodeResult(ep.index, ep.length, ep.length / ds.fps, ep.task)
        for _, check in checks:
            check(ep, ctx, cfg, r)
        results.append(r)
    check_relative(results, ctx, cfg, disabled_checks)
    return results
