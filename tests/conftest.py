"""Synthetic LeRobot datasets with controllable defects."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FPS = 30
DIMS = 6
GRIPPER_DIM = DIMS - 1
FEATURE_NAMES = [f"joint_{i}" for i in range(DIMS - 1)] + ["gripper"]


@dataclass
class EpisodeSpec:
    seconds: float = 8.0
    lead_idle_s: float = 0.0
    trail_idle_s: float = 0.0
    spikes_at: list[int] = field(default_factory=list)  # frame indices with a 1-frame glitch
    drop_frames: list[int] = field(default_factory=list)  # frames removed (timestamp gaps)
    stale_state_from: tuple[int, int] | None = None  # [start, end) frames state is frozen
    state_hold_every: int = 0  # if > 1, state repeats the previous frame's value every Nth
    # frame throughout the episode -- simulates a sensor/state publisher running slower than
    # the logging fps (uniform across the episode, unlike stale_state_from's one-off burst)
    video_span_s: float | None = None  # override video duration in episode metadata
    meta_length_delta: int = 0
    state_lag_frames: int = 1  # observation.state tracks action with this many frames' delay
    state_decorrelated: bool = False  # state is unrelated motion, not a delayed copy of action
    gripper_chatter_at: tuple[int, int] | None = None  # [start, end) frames of rapid toggling
    camera_dead: bool = False  # the episode's camera stats are near-black (disconnected?)
    camera2_dead: bool = False  # same, for the optional second camera (write_dataset's
    # ``second_camera=True``); lets a test make one camera dead dataset-wide while the
    # other stays healthy, or make both dead dataset-wide
    nan_action_at: list[int] = field(default_factory=list)  # frames with NaN in action[dim 0]
    nan_state_at: list[int] = field(default_factory=list)  # frames with NaN in state[dim 0]
    nan_gripper_at: list[int] = field(default_factory=list)  # frames with NaN in action[gripper]
    frozen_action: bool = False  # action (and state) are bit-identical for the whole episode
    degenerate_state: bool = False  # observation.state is a fixed constant for the whole
    # episode, independent of action -- unlike frozen_action, the action still moves normally;
    # simulates an unpopulated observation.state placeholder shipped as all-zero
    seed: int = 0


def make_episode(spec: EpisodeSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (timestamps, action, state) for one episode."""
    rng = np.random.default_rng(spec.seed)
    if spec.frozen_action:
        n = int(spec.seconds * FPS)
        action = np.tile(rng.uniform(-50.0, 50.0, DIMS), (n, 1))
        return np.arange(n) / FPS, action, action.copy()
    lead = int(spec.lead_idle_s * FPS)
    trail = int(spec.trail_idle_s * FPS)
    n_move = int(spec.seconds * FPS) - lead - trail
    t = np.linspace(0, 1, n_move)
    phases = rng.uniform(0, 2 * np.pi, DIMS)
    amps = rng.uniform(20, 60, DIMS)
    # smooth reach-and-return motion: zero velocity at both ends
    profile = (1 - np.cos(2 * np.pi * t))[:, None] / 2
    moving = amps * profile * np.sin(phases + 3 * t[:, None]) + 10 * np.arange(DIMS)
    start, end = moving[0], moving[-1]
    action = np.concatenate(
        [np.repeat(start[None], lead, 0), moving, np.repeat(end[None], trail, 0)]
    )
    action += rng.normal(0, 0.02, action.shape)  # encoder noise
    if spec.state_decorrelated:
        # a scrambled stream: same per-frame distribution, no temporal correspondence
        state = rng.permutation(action, axis=0)
    elif spec.state_lag_frames > 0:
        lag = spec.state_lag_frames
        state = np.vstack([np.repeat(action[:1], lag, 0), action[:-lag]])
    else:
        state = action.copy()
    if spec.degenerate_state:
        # same fixed value regardless of seed/episode, so it's constant dataset-wide too
        state = np.zeros_like(action)

    for i in spec.spikes_at:
        action[i] += 40.0
    if spec.gripper_chatter_at:
        s, e = spec.gripper_chatter_at
        toggle = np.where(np.arange(e - s) % 2 == 0, -40.0, 40.0)
        action[s:e, GRIPPER_DIM] = action[s, GRIPPER_DIM] + toggle
    if spec.stale_state_from:
        s, e = spec.stale_state_from
        state[s:e] = state[s - 1]
    if spec.state_hold_every > 1:
        for i in range(spec.state_hold_every - 1, len(state), spec.state_hold_every):
            state[i] = state[i - 1]
    for i in spec.nan_action_at:
        action[i, 0] = np.nan
    for i in spec.nan_state_at:
        state[i, 0] = np.nan
    for i in spec.nan_gripper_at:
        action[i, GRIPPER_DIM] = np.nan

    n = len(action)
    timestamps = np.arange(n) / FPS
    keep = np.setdiff1d(np.arange(n), spec.drop_frames)
    return timestamps[keep], action[keep], state[keep]


def _stats(x: np.ndarray) -> dict[str, list]:
    """LeRobot-style stats of an (n, d) matrix: per-dim min/max/mean/std and the row count."""
    x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    return {
        "min": x.min(0).tolist(),
        "max": x.max(0).tolist(),
        "mean": x.mean(0).tolist(),
        "std": x.std(0).tolist(),
        "count": [len(x)],
    }


def _image_stats(rng: np.random.Generator, count: int, dead: bool = False) -> dict[str, list]:
    """Per-episode video stats are (channels, 1, 1) nested lists; the values are arbitrary.

    ``dead`` mimics a disconnected camera or a lens cap: a near-zero mean and std, as if
    every frame of the episode were (almost) solid black.
    """
    if dead:
        mean = np.full(3, 0.005)
        std = np.full(3, 0.001)
    else:
        mean = rng.uniform(0.3, 0.7, 3)
        std = rng.uniform(0.05, 0.2, 3)
    return {
        "min": [[[0.0]]] * 3,
        "max": [[[float(m + (0.0 if dead else 0.2))]] for m in mean],
        "mean": [[[float(m)]] for m in mean],
        "std": [[[float(s)]] for s in std],
        "count": [count],
    }


def write_dataset(
    root: Path,
    specs: list[EpisodeSpec],
    version: str = "v3.0",
    data_files: int = 1,
    state_perm: list[int] | None = None,
    extra_action_dim: bool = False,
    grouped_names: bool = False,
    wrapped_names: bool = False,
    omit_action_state: bool = False,
    structured_action_state: bool = False,
    duplicate_structured_dim: bool = False,
    duplicate_literal_dim: bool = False,
    placeholder_duplicate_dim: bool = False,
    mixed_dtype_files: bool = False,
    second_camera: bool = False,
    stale_v2x_episode_index: dict[int, int] | None = None,
    truncated_names: bool = False,
    unnamed_literal_with_structured_fallback: bool = False,
    stray_data_file: bool = False,
) -> Path:
    """``data_files`` > 1 spreads the episodes over that many v3.0 data files.

    ``state_perm`` reorders observation.state's columns (and feature names) relative to
    action's, e.g. ``[1, 0, 2, 3, 4, 5]`` swaps the first two. ``extra_action_dim`` appends
    a constant action-only column (an unmatched extra sensor with no observation.state
    counterpart) named ``force_sensor``. ``grouped_names`` writes ``names`` as
    ``{"motors": [...]}`` instead of a flat list, matching real ALOHA-format datasets
    on the Hub (e.g. ``lerobot/aloha_static_cups_open``). ``wrapped_names`` writes ``names``
    as the flat list wrapped in an extra outer list (``[[...]]``), matching a real dataset
    on the Hub (``flex-pi/self_repair_gripper_dagger``). ``omit_action_state`` writes no
    ``action``/``observation.state`` columns or features at all, matching a real dataset
    (e.g. a driving dataset) that stores this data under structured per-key names like
    ``action.continuous``/``observation.state.vehicle`` instead of a single flat array.
    ``structured_action_state`` writes that structured representation for real (instead of
    just omitting the flat columns): ``action`` is split into ``action.part_a``/
    ``action.part_b`` (numeric, dims 0:3 / 3:6, so concatenating them back reconstructs the
    original action including the gripper dim at its usual position) and
    ``observation.state`` into ``observation.state.part_a``/``.label`` (a ``string`` dtype
    sub-feature, which should be skipped, not concatenated)/``.part_b``, matching the real
    ``yaak-ai/L2D`` dataset's shape (several numeric sub-features plus string ones).
    ``duplicate_structured_dim`` (needs ``structured_action_state``) adds one more numeric
    sub-feature, ``action.part_a_dup``, whose values are byte-identical to ``action.part_a``'s
    under different per-dim names, matching a real dataset
    (``unitreerobotics/G1_Dex1_Arrange_Surgical_Kits``) whose ``action.lower_body`` group and
    separate ``action.left_leg``/``action.right_leg`` groups report the same physical leg
    joints twice under different structured sub-feature keys.
    ``duplicate_literal_dim`` (ignored if ``structured_action_state`` or ``omit_action_state``
    is set) appends one more ``action``/``observation.state`` dim, named ``dup_joint_0``,
    whose values are byte-identical to ``joint_0``'s, matching a real dataset
    (``RoboCOIN/Galbot_G1_load_floor_trash_3``) whose single flat ``action``/
    ``observation.state`` feature names a mobile-base position dim and a separately-named
    "velocity" dim that carry the exact same values throughout -- the same defect as
    ``duplicate_structured_dim`` above, just within a single literal feature instead of split
    across structured sub-features.
    ``placeholder_duplicate_dim`` (ignored if ``structured_action_state`` or
    ``omit_action_state`` is set) appends two more ``action``/``observation.state`` dims,
    named ``unused_a`` and ``unused_b``, both held at a constant 0.0 for every frame, matching
    a real dataset (``Hannibal52Barca/icl-dataset-joint-space``) whose ``action.base_vel``
    (``vx``/``vy``/``omega``) and separate ``action.lift_cmd`` are four physically unrelated,
    never-populated placeholder dims (no wheeled base or lift mechanism) that all happen to
    sit at the same constant value -- a coincidence, not a duplicated signal under a second
    name like ``duplicate_literal_dim`` above.
    ``mixed_dtype_files`` (v3.0 only, needs ``data_files`` > 1) writes the first data file's
    ``action``/``observation.state`` columns as ``float64`` while every other data file keeps
    the usual ``float32``, matching a real dataset
    (``RoboCOIN/Agilex_Cobot_Magic_place_towel_flat``) whose parquet files disagree on the
    dtype of the same column across the dataset. ``second_camera`` adds a second camera
    (``observation.images.wrist``, controlled per-episode by ``EpisodeSpec.camera2_dead``)
    alongside the usual ``observation.images.top``, so a test can make one camera
    dataset-wide dead while the other stays healthy. ``stale_v2x_episode_index`` (v2.x only)
    maps an episode's file-position index to a different value to write into that file's own
    ``episode_index`` column, matching a real dataset
    (``jchandru08/so100_press_red_button``) whose recording tool deleted some bad takes and
    renumbered the remaining files/``episodes.jsonl`` entries contiguously, without rewriting
    the stale, pre-deletion ``episode_index`` values baked into each file's own rows.
    ``truncated_names`` writes ``action``/``observation.state``'s ``names`` as a 2-element
    list that doesn't cover their declared ``shape`` at all (not real per-dim names, just too
    short), matching a real dataset (``Voxel51/tavis-head-gr1t2-800ep``) whose
    ``meta/info.json`` declares ``action`` shape ``[19]`` with ``names: ["env", "actions"]``
    and ``observation.state`` shape ``[44]`` with ``names: ["height", "width", "channels"]``.
    ``unnamed_literal_with_structured_fallback`` writes the usual literal ``action``/
    ``observation.state`` columns but with unusable ``names`` (a bare per-dim index, like
    ``truncated_names``' real dataset but shaped ``[0, 1, ..., N-1]`` instead), while *also*
    declaring named structured sub-features (``action.part_a``/``action.part_b``, same split
    as ``structured_action_state``) that reproduce the literal data exactly, plus one more,
    ``action.extra_pose``, interleaved between them with unrelated data no slice of the
    literal column matches -- matching a real Hub dataset
    (``lookas/astra_grab_floor_toys_base_cmd_pos``) whose literal ``action`` feature's own
    ``names`` are ``[0, 1, ..., 17]`` (unusable) while its structured sub-features
    (``action.arm_l``, ``action.gripper_r``, ...) carry the real per-limb names and, in
    total, a wider declared order than the literal column because two of them
    (``action.eef_l``/``action.eef_r``, a redundant forward-kinematics pose) were never
    folded into it at all.
    ``stray_data_file`` writes one extra ``.parquet`` file directly under ``data/`` (not in
    a ``chunk-000`` subdirectory, so it never matches this dataset's own ``data_path``
    naming convention) with a phantom episode (an ``episode_index`` beyond every real one,
    and an all-NaN ``task_index`` column), matching a real dataset (``jackvial/koch_test``)
    whose repo carries a stray ``data/train-00000-of-00001.parquet`` left behind by an
    older upload/export alongside its real ``data/chunk-000/episode_*.parquet`` files.
    """
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    frames, episodes, episode_stats = [], [], []
    index = 0
    rng = np.random.default_rng(123)
    boundary = 3  # split point for structured_action_state's two numeric sub-features
    for ep, spec in enumerate(specs):
        ts, action, state = make_episode(spec)
        if state_perm is not None:
            state = state[:, state_perm]
        if extra_action_dim:
            extra = np.full((len(action), 1), 1.0) + rng.normal(0, 1e-4, (len(action), 1))
            action = np.hstack([action, extra])
        if duplicate_literal_dim and not omit_action_state and not structured_action_state:
            action = np.hstack([action, action[:, :1]])
            state = np.hstack([state, state[:, :1]])
        if placeholder_duplicate_dim and not omit_action_state and not structured_action_state:
            zeros = np.zeros((len(action), 2))
            action = np.hstack([action, zeros])
            state = np.hstack([state, zeros])
        n = len(ts)
        file_episode_index = stale_v2x_episode_index.get(ep, ep) if stale_v2x_episode_index else ep
        frame_cols = {
            "timestamp": ts.astype(np.float32),
            "frame_index": np.arange(n),
            "episode_index": file_episode_index,
            "index": np.arange(index, index + n),
            "task_index": 0,
        }
        if not omit_action_state and not structured_action_state:
            frame_cols["action"] = list(action.astype(np.float32))
            frame_cols["observation.state"] = list(state.astype(np.float32))
            if unnamed_literal_with_structured_fallback:
                frame_cols["action.part_a"] = list(action[:, :boundary].astype(np.float32))
                extra_rng = np.random.default_rng(999 + ep)
                frame_cols["action.extra_pose"] = list(
                    extra_rng.uniform(-1.0, 1.0, (n, boundary)).astype(np.float32)
                )
                frame_cols["action.part_b"] = list(action[:, boundary:].astype(np.float32))
                frame_cols["observation.state.part_a"] = list(
                    state[:, :boundary].astype(np.float32)
                )
                frame_cols["observation.state.part_b"] = list(
                    state[:, boundary:].astype(np.float32)
                )
        elif structured_action_state:
            frame_cols["action.part_a"] = list(action[:, :boundary].astype(np.float32))
            frame_cols["action.part_b"] = list(action[:, boundary:].astype(np.float32))
            if duplicate_structured_dim:
                frame_cols["action.part_a_dup"] = list(action[:, :boundary].astype(np.float32))
            frame_cols["observation.state.part_a"] = list(state[:, :boundary].astype(np.float32))
            frame_cols["observation.state.label"] = ["dry"] * n
            frame_cols["observation.state.part_b"] = list(state[:, boundary:].astype(np.float32))
        frames.append(pd.DataFrame(frame_cols))
        span = spec.video_span_s if spec.video_span_s is not None else n / FPS
        stats = {
            "index": _stats(np.arange(index, index + n)),
            "episode_index": _stats(np.full(n, ep)),
            "observation.images.top": _image_stats(rng, n, dead=spec.camera_dead),
        }
        if second_camera:
            stats["observation.images.wrist"] = _image_stats(rng, n, dead=spec.camera2_dead)
        if not omit_action_state and not structured_action_state:
            stats["action"] = _stats(action)
            stats["observation.state"] = _stats(state)
        episode_stats.append(stats)
        episodes.append(
            {
                "episode_index": ep,
                "data/chunk_index": 0,
                "data/file_index": ep * data_files // len(specs),
                "videos/observation.images.top/chunk_index": 0,
                "videos/observation.images.top/file_index": 0,
                **(
                    {
                        "videos/observation.images.wrist/chunk_index": 0,
                        "videos/observation.images.wrist/file_index": 0,
                    }
                    if second_camera
                    else {}
                ),
                **{f"stats/{f}/{k}": v for f, st in stats.items() for k, v in st.items()},
                "tasks": ["pick the cube"],
                "length": n + spec.meta_length_delta,
                "dataset_from_index": index,
                "dataset_to_index": index + n,
                "videos/observation.images.top/from_timestamp": 100.0,
                "videos/observation.images.top/to_timestamp": 100.0 + span,
                **(
                    {
                        "videos/observation.images.wrist/from_timestamp": 100.0,
                        "videos/observation.images.wrist/to_timestamp": 100.0 + span,
                    }
                    if second_camera
                    else {}
                ),
            }
        )
        index += n

    info = {
        "codebase_version": version,
        "robot_type": "so101_follower",
        "fps": FPS,
        "total_episodes": len(specs),
        "total_frames": index,
    }
    info["splits"] = {"train": f"0:{len(specs)}"}
    scalar = {"shape": [1], "names": None}
    action_names = FEATURE_NAMES + ["force_sensor"] if extra_action_dim else FEATURE_NAMES
    if state_perm is not None:
        state_names = [FEATURE_NAMES[i] for i in state_perm]
    else:
        state_names = FEATURE_NAMES
    if duplicate_literal_dim and not omit_action_state and not structured_action_state:
        action_names = action_names + ["dup_joint_0"]
        state_names = state_names + ["dup_joint_0"]
    if placeholder_duplicate_dim and not omit_action_state and not structured_action_state:
        action_names = action_names + ["unused_a", "unused_b"]
        state_names = state_names + ["unused_a", "unused_b"]
    if grouped_names:
        action_names_out: object = {"motors": action_names}
        state_names_out: object = {"motors": state_names}
    elif wrapped_names:
        action_names_out = [action_names]
        state_names_out = [state_names]
    elif truncated_names:
        action_names_out = action_names[:2]
        state_names_out = state_names[:2]
    elif unnamed_literal_with_structured_fallback:
        action_names_out = list(range(len(action_names)))
        state_names_out = list(range(len(state_names)))
    else:
        action_names_out = action_names
        state_names_out = state_names
    info["features"] = {
        "observation.images.top": {"dtype": "video", "shape": [480, 640, 3], "names": None},
        **(
            {
                "observation.images.wrist": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "names": None,
                }
            }
            if second_camera
            else {}
        ),
        "timestamp": {"dtype": "float32", **scalar},
        "frame_index": {"dtype": "int64", **scalar},
        "episode_index": {"dtype": "int64", **scalar},
        "index": {"dtype": "int64", **scalar},
        "task_index": {"dtype": "int64", **scalar},
    }
    if not omit_action_state and not structured_action_state:
        info["features"]["action"] = {
            "dtype": "float32",
            "shape": [len(action_names)],
            "names": action_names_out,
        }
        info["features"]["observation.state"] = {
            "dtype": "float32",
            "shape": [len(state_names)],
            "names": state_names_out,
        }
        if unnamed_literal_with_structured_fallback:
            info["features"]["action.part_a"] = {
                "dtype": "float32",
                "shape": [boundary],
                "names": action_names[:boundary],
            }
            info["features"]["action.extra_pose"] = {
                "dtype": "float32",
                "shape": [boundary],
                "names": [f"extra_pose_{i}" for i in range(boundary)],
            }
            info["features"]["action.part_b"] = {
                "dtype": "float32",
                "shape": [len(action_names) - boundary],
                "names": action_names[boundary:],
            }
            info["features"]["observation.state.part_a"] = {
                "dtype": "float32",
                "shape": [boundary],
                "names": state_names[:boundary],
            }
            info["features"]["observation.state.part_b"] = {
                "dtype": "float32",
                "shape": [len(state_names) - boundary],
                "names": state_names[boundary:],
            }
    elif structured_action_state:
        info["features"]["action.part_a"] = {
            "dtype": "float32",
            "shape": [boundary],
            "names": action_names[:boundary],
        }
        info["features"]["action.part_b"] = {
            "dtype": "float32",
            "shape": [len(action_names) - boundary],
            "names": action_names[boundary:],
        }
        if duplicate_structured_dim:
            info["features"]["action.part_a_dup"] = {
                "dtype": "float32",
                "shape": [boundary],
                "names": [f"dup_{n}" for n in action_names[:boundary]],
            }
        info["features"]["observation.state.part_a"] = {
            "dtype": "float32",
            "shape": [boundary],
            "names": state_names[:boundary],
        }
        info["features"]["observation.state.label"] = {
            "dtype": "string",
            "shape": [1],
            "names": None,
        }
        info["features"]["observation.state.part_b"] = {
            "dtype": "float32",
            "shape": [len(state_names) - boundary],
            "names": state_names[boundary:],
        }
    info["total_tasks"] = 1
    info["chunks_size"] = 1000
    if version.startswith("v3"):
        info["data_path"] = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    else:
        # real v2.x convention: one data/video file per episode, named by episode_index
        info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        info["video_path"] = (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        )
        info["total_chunks"] = 1
        info["total_videos"] = len(specs)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    all_frames = pd.concat(frames)
    dataset_stats = {
        "index": _stats(all_frames["index"].to_numpy()),
        "episode_index": _stats(all_frames["episode_index"].to_numpy()),
        "observation.images.top": _image_stats(rng, index),
    }
    if second_camera:
        dataset_stats["observation.images.wrist"] = _image_stats(rng, index)
    if not omit_action_state and not structured_action_state:
        dataset_stats["action"] = _stats(np.stack(all_frames["action"]))
        dataset_stats["observation.state"] = _stats(np.stack(all_frames["observation.state"]))
    (root / "meta" / "stats.json").write_text(json.dumps(dataset_stats))

    if version.startswith("v3"):
        for k in range(data_files):
            part = [f for ep, f in enumerate(frames) if ep * data_files // len(specs) == k]
            part_df = pd.concat(part, ignore_index=True)
            if mixed_dtype_files and k == 0:
                for col in ("action", "observation.state"):
                    if col in part_df:
                        part_df[col] = part_df[col].apply(lambda a: a.astype(np.float64))
            part_df.to_parquet(root / "data" / "chunk-000" / f"file-{k:03d}.parquet", index=False)
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
        pd.DataFrame(episodes).to_parquet(
            root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
        )
        pd.DataFrame({"task_index": [0]}, index=["pick the cube"]).to_parquet(
            root / "meta" / "tasks.parquet"
        )
    else:
        for ep, df in enumerate(frames):
            df.to_parquet(root / "data" / "chunk-000" / f"episode_{ep:06d}.parquet")
        with (root / "meta" / "episodes.jsonl").open("w") as fh:
            for e in episodes:
                fh.write(json.dumps({k: e[k] for k in ("episode_index", "tasks", "length")}) + "\n")
        (root / "meta" / "tasks.jsonl").write_text(
            json.dumps({"task_index": 0, "task": "pick the cube"}) + "\n"
        )
        with (root / "meta" / "episodes_stats.jsonl").open("w") as fh:
            for ep, stats in enumerate(episode_stats):
                fh.write(json.dumps({"episode_index": ep, "stats": stats}) + "\n")
    if stray_data_file:
        phantom_episode = len(specs)
        n = 5
        stray = pd.DataFrame(
            {
                "timestamp": np.arange(n, dtype=np.float32) / FPS,
                "frame_index": np.arange(n),
                "episode_index": phantom_episode,
                "index": np.arange(n),
                "task_index": np.full(n, np.nan),
                "action": list(np.zeros((n, len(action_names)), dtype=np.float32)),
                "observation.state": list(np.zeros((n, len(state_names)), dtype=np.float32)),
            }
        )
        stray.to_parquet(root / "data" / "train-00000-of-00001.parquet")
    return root


def clean_specs(n: int = 12) -> list[EpisodeSpec]:
    return [EpisodeSpec(seconds=8.0 + 0.3 * (i % 4), seed=i) for i in range(n)]


@pytest.fixture
def make_dataset(tmp_path):
    def _make(
        specs: list[EpisodeSpec],
        version: str = "v3.0",
        data_files: int = 1,
        state_perm: list[int] | None = None,
        extra_action_dim: bool = False,
        grouped_names: bool = False,
        wrapped_names: bool = False,
        omit_action_state: bool = False,
        structured_action_state: bool = False,
        duplicate_structured_dim: bool = False,
        duplicate_literal_dim: bool = False,
        placeholder_duplicate_dim: bool = False,
        mixed_dtype_files: bool = False,
        second_camera: bool = False,
        stale_v2x_episode_index: dict[int, int] | None = None,
        truncated_names: bool = False,
        unnamed_literal_with_structured_fallback: bool = False,
        stray_data_file: bool = False,
    ) -> Path:
        return write_dataset(
            tmp_path / f"ds-{version}",
            specs,
            version,
            data_files,
            state_perm,
            extra_action_dim,
            grouped_names,
            wrapped_names,
            omit_action_state,
            structured_action_state,
            duplicate_structured_dim,
            duplicate_literal_dim,
            placeholder_duplicate_dim,
            mixed_dtype_files,
            second_camera,
            stale_v2x_episode_index,
            truncated_names,
            unnamed_literal_with_structured_fallback,
            stray_data_file,
        )

    return _make
