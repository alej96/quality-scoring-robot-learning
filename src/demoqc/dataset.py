"""Loading LeRobot-format datasets (local directories or Hugging Face Hub repos).

Only tabular data and metadata are read; videos are never downloaded. The loader is
format-agnostic across LeRobot v2.x (one parquet per episode, ``meta/episodes.jsonl``)
and v3.0 (many episodes per parquet, ``meta/episodes/*.parquet``) because it groups
frames by ``episode_index`` instead of relying on file layout.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HUB_PATTERNS = ["meta/*", "meta/**", "data/*", "data/**"]
_FRAME_COLUMNS = ["episode_index", "frame_index", "timestamp", "action", "observation.state"]


def _read_json(path: Path) -> dict:
    """``json.loads`` with the file's path folded into any parse error.

    A real community dataset can ship a hand-edited or truncated metadata file (e.g. a
    ``meta/info.json`` missing a comma between two keys) that's invalid JSON outright.
    ``json.JSONDecodeError`` on its own reads as ``Expecting ',' delimiter: line 4 column 5``
    with no indication of which file, or even which dataset, it came from -- the one thing
    a user would need to go fix or report it. ``json.JSONDecodeError`` is already a
    ``ValueError`` subclass, so this still surfaces through the same one-line
    ``demoqc: ...`` error path as every other load failure; only the message gains context.
    """
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc


def _read_jsonl(path: Path) -> list[dict]:
    """Like ``_read_json``, for a ``.jsonl`` file: one JSON object per non-blank line."""
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc


def _read_parquet_schema(path: Path) -> set[str]:
    """Like ``_read_json``, for a Parquet file's column names (``pq.read_schema``).

    A real community dataset's own metadata Parquet file (``meta/episodes/*.parquet``,
    ``meta/tasks.parquet``) can be truncated or otherwise corrupted on the Hub itself --
    found on a real Hub dataset (``bangboomtata/humanoid-pick-cube``): its
    ``meta/episodes/chunk-000/file-000.parquet`` starts with the correct Parquet magic
    bytes but is missing the trailing footer magic (confirmed directly: the file's own
    last 4 bytes aren't ``PAR1``), so the file is genuinely broken as stored, not a bug in
    how this loader reads it. ``pyarrow``'s own error for this (``ArrowInvalid: Could not
    open Parquet input source '<Buffer>': ...``) names neither the file nor the dataset --
    the one thing a user would need to go report or work around. ``ArrowInvalid`` is a
    ``ValueError`` subclass, so this already surfaced as a one-line ``demoqc: ...`` error
    rather than a raw traceback, just without the file-path context every other load error
    already has; folding the path in here, once, fixes every call site.
    """
    try:
        return set(pq.read_schema(path).names)
    except pa.ArrowException as exc:
        raise ValueError(f"{path}: invalid Parquet file ({exc})") from exc


def _read_parquet_table(path: Path, columns: list[str] | None = None) -> pa.Table:
    """Like ``_read_parquet_schema``, for a Parquet file's data (``pq.read_table``)."""
    try:
        return pq.read_table(path, columns=columns)
    except pa.ArrowException as exc:
        raise ValueError(f"{path}: invalid Parquet file ({exc})") from exc


def _flatten_feature_names(names: object) -> list[str] | None:
    """Normalize a ``meta/info.json`` feature's ``names`` into a flat, per-dim list.

    LeRobot writes this field as a flat list of strings for most robots (e.g. SO-100/101:
    ``["shoulder_pan.pos", ..., "gripper.pos"]``), but as a dict grouping dims under a
    motor-group key for others, notably ALOHA (``{"motors": ["left_waist", ...,
    "right_gripper"]}``). Reading the dict case as-is (e.g. ``enumerate(names)`` or ``name
    in names``) silently iterates its *keys* instead of its per-dim values -- "gripper" in
    "motors" is ``False``, so ``gripper_chatter``'s name-based gripper lookup finds nothing,
    and ``_match_sync_dims`` ends up "matching" the single key as if it were dim 0, pairing
    away everything else -- so every grouped-feature dataset silently lost both gripper
    detection and all but one sync dim with no visible symptom. Flattening dict values (in
    their stored order) in here, once, fixes both call sites.

    A real dataset (``flex-pi/self_repair_gripper_dagger``, a bimanual arm+gripper teleop
    dataset) writes a third shape: the flat per-dim list wrapped in an extra, redundant
    outer list (``[["left_pos_x", ..., "right_joint_5"]]``, one element, itself a list, not
    a dict). Reading that as-is (the old ``isinstance(names, list): return names`` branch)
    made every per-dim name consumer below iterate a single "dim" whose "name" is the whole
    32-element list, crashing the very first ``name.lower()`` call in ``gripper_dims``
    (``AttributeError: 'list' object has no attribute 'lower'``) before any check ever ran.
    A list whose elements aren't all strings is therefore flattened the same way a dict's
    *values* are, rather than returned as-is.
    """
    if isinstance(names, dict):
        flat: list[str] = []
        for group in names.values():
            if not isinstance(group, list):
                return None  # unrecognised shape; don't guess
            flat.extend(group)
        return flat
    if isinstance(names, list):
        if all(isinstance(n, str) for n in names):
            return names
        flat = []
        for group in names:
            if not isinstance(group, list):
                return None  # unrecognised shape; don't guess
            flat.extend(group)
        return flat
    return None


def _structured_subfeatures(features: dict, prefix: str) -> list[str]:
    """Dotted structured sub-feature keys for ``prefix`` (``"action"`` or
    ``"observation.state"``).

    A dataset with a mixed continuous/discrete action space or a structured per-signal
    state (e.g. a car-driving dataset) can store this data under per-key feature names
    instead of a single flat ``action``/``observation.state`` feature: ``action.continuous``,
    ``action.discrete``, ``observation.state.vehicle``, ``observation.state.waypoints``, etc.
    Returns the matching keys in ``meta/info.json``'s own feature order, limited to numeric
    ones -- a string-typed sub-feature (e.g. a categorical road-surface label) can't be
    concatenated into a numeric action/state array and carries no signal any check reads.
    """
    want = f"{prefix}."
    return [
        key
        for key, feat in features.items()
        if key.startswith(want)
        and isinstance(feat, dict)
        and feat.get("dtype") not in ("string", "video")
    ]


def _structured_subfeature_names(features: dict, subkeys: list[str]) -> list[str] | None:
    """Per-dim names for the concatenation of ``subkeys`` (see ``_structured_subfeatures``),
    each prefixed by its own sub-feature's suffix (e.g. ``"continuous.gas_pedal_normalized"``)
    so dims from different sub-features never collide. Falls back to a numbered name for a
    sub-feature whose declared ``names`` don't cover its declared ``shape`` (e.g. names
    one per logical group rather than one per flattened scalar, as in a ``[10, 2]``
    waypoints array named ``["way", "point"]``)."""
    if not subkeys:
        return None
    out: list[str] = []
    for key in subkeys:
        feat = features.get(key, {})
        suffix = key.rsplit(".", 1)[-1]
        shape = feat.get("shape")
        width = None
        if isinstance(shape, list) and shape:
            width = 1
            for d in shape:
                width *= int(d)
        sub_names = _flatten_feature_names(feat.get("names"))
        if sub_names is None or (width is not None and len(sub_names) != width):
            sub_names = [str(i) for i in range(width)] if width is not None else [suffix]
        out.extend(f"{suffix}.{n}" for n in sub_names)
    return out


def _stack_structured_subfeature(frames: pd.DataFrame, key: str) -> np.ndarray | None:
    """``(n_frames, width)`` float array for one dotted sub-feature column, or ``None`` if
    it can't be read as a consistent fixed-width numeric array for every row.

    A sub-feature's declared ``shape`` in ``meta/info.json`` doesn't always hold: a real
    dataset (``yaak-ai/L2D``) declares ``observation.state.waypoints`` as ``[10, 2]`` but
    stores it as an Arrow variable-length nested list, which round-trips as a *ragged*
    per-row array (a trailing waypoint dropped near an episode's end, say) that can't be
    reshaped into one fixed width at all. Skipping just that one sub-feature instead of
    failing the whole concatenation keeps every other, well-formed sub-feature readable.
    """
    try:
        rows = [np.asarray(v, dtype=np.float64).reshape(-1) for v in frames[key].to_numpy()]
    except (TypeError, ValueError):
        return None
    if not rows or any(r.shape != rows[0].shape for r in rows):
        return None
    return np.stack(rows)


def _concat_structured_columns(
    frames: pd.DataFrame, subkeys: list[str]
) -> tuple[list[np.ndarray], list[str]]:
    """One concatenated 1-D float array per row from several dotted sub-feature columns, in
    ``subkeys`` order -- the structured equivalent of a single flat ``action``/
    ``observation.state`` column. Returns the per-row arrays plus the subset of ``subkeys``
    actually used (see ``_stack_structured_subfeature``); empty/empty if none could be read.
    """
    parts: list[np.ndarray] = []
    used: list[str] = []
    for key in subkeys:
        arr = _stack_structured_subfeature(frames, key)
        if arr is not None:
            parts.append(arr)
            used.append(key)
    if not parts:
        return [], []
    return list(np.concatenate(parts, axis=1)), used


def _match_structured_subfeatures_to_literal(
    frames: pd.DataFrame, features: dict, subkeys: list[str], literal_matrix: np.ndarray
) -> list[str] | None:
    """Recover per-dim names for ``literal_matrix`` (an already-loaded literal ``action``/
    ``observation.state`` column whose own declared ``names`` are unusable) from the
    dataset's named structured sub-features, when those sub-features' data actually
    reproduces it.

    Walks ``subkeys`` in ``meta/info.json``'s own declared order, consuming one only once
    its own data is byte-for-byte equal to the *next* slice of the literal matrix's
    columns -- a real Hub dataset (``lookas/astra_grab_floor_toys_base_cmd_pos``) declares
    structured sub-features (``action.arm_l``, ``action.gripper_l``, ..., ``action.head``)
    whose combined width (32) exceeds the literal column's own width (18): two of them
    (``action.eef_l``/``action.eef_r``, a forward-kinematics-derived end-effector pose, 14
    dims) are a separate, redundant representation never folded into the literal column at
    all, interleaved between the sub-features that *are* (``action.base`` and
    ``action.head``) in declared order. Concatenating every sub-feature unconditionally
    (as ``_concat_structured_columns`` does for a dataset with no literal column) would
    produce the wrong width here and match nothing; skipping a sub-feature whose data
    doesn't fit at the current position, rather than giving up outright, still finds the
    real 18-dim composition. Returns ``None`` (nothing is guessed) unless every column of
    ``literal_matrix`` ends up accounted for.
    """
    pos = 0
    width = literal_matrix.shape[1]
    names: list[str] = []
    for key in subkeys:
        if pos >= width:
            break
        arr = _stack_structured_subfeature(frames, key)
        if arr is None or pos + arr.shape[1] > width:
            continue
        if not np.array_equal(arr, literal_matrix[:, pos : pos + arr.shape[1]]):
            continue
        sub_names = _structured_subfeature_names(features, [key])
        if sub_names is None:
            continue
        names.extend(sub_names)
        pos += arr.shape[1]
    return names if pos == width else None


def _dedupe_duplicate_columns(
    matrix: np.ndarray, names: list[str]
) -> tuple[np.ndarray, list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Drop any column of ``matrix`` that's an exact, byte-for-byte duplicate of an earlier
    one, keeping the first occurrence (``meta/info.json``'s own feature order).

    A dataset can declare the same physical signal twice under two different per-dim names,
    either split across several dotted structured sub-features (see
    ``_structured_subfeatures``) or, found later, right there in a single literal ``action``/
    ``observation.state`` feature's own flat ``names`` list. The structured case: a real Hub
    dataset (``unitreerobotics/G1_Dex1_...``, a Unitree G1 humanoid)'s ``action.lower_body``
    group (hip/knee/ankle joints for both legs plus the waist) and its separate
    ``action.left_leg``/``action.right_leg`` groups carry byte-identical values for all 12
    shared leg joints (confirmed directly: ``action.lower_body``'s ``left_hip_pitch`` and
    ``action.left_leg``'s ``hip_pitch`` are ``np.array_equal`` across the whole dataset). The
    literal case: a real Hub dataset (``RoboCOIN/Galbot_G1_load_floor_trash_3``, a wheeled-base
    humanoid)'s single flat ``action``/``observation.state`` feature names a mobile-base
    position dim and a separately-named "velocity" dim (``base_pos_x_m``/``base_vel_x_m_s``,
    ``base_pos_y_m``/``base_vel_y_m_s``, ``base_orient_quat_z``/``base_vel_angular_z_rad_s``)
    that turn out to carry the exact same recorded values throughout, not an independent
    measurement or its derivative -- an apparent recorder/export bug that duplicated a column
    under a second, mislabeled name. Either way, concatenating/reading every declared dim
    unconditionally counts each duplicated signal twice: a genuine jump on one of those dims
    gets reported as two separate ``smoothness`` flags (double the penalty for one real
    event), and ``check_idle``/``check_length``'s RMS speed over all action dims over-weights
    the duplicated signal relative to every non-duplicated dim.

    A dim that never varies at all (every value in the whole loaded dataset is identical --
    almost always 0) trivially "matches" any other dim that never varies, with no real signal
    behind the coincidence: a real Hub dataset (``Hannibal52Barca/icl-dataset-joint-space``, a
    bimanual arm with no wheeled base or lift mechanism) declares ``action.base_vel``'s
    ``vx``/``vy``/``omega`` and a separate ``action.lift_cmd`` -- four physically unrelated,
    always-unpopulated placeholder dims that all happen to sit at the same constant 0.0
    throughout. Reporting that as "dim X duplicates dim Y" implies the same
    mislabeled/duplicated-signal defect as the two real cases above, which is the wrong story
    here: there's no duplicated measurement to blame, just several independently unused dims
    that coincide at a shared placeholder value. These are still dropped the same way (an
    inert, always-constant dim adds nothing to keep around), but reported separately as
    unused placeholders instead of duplicates. Returns the deduplicated matrix, its matching
    per-dim names, the ``(dropped, kept)`` name pairs removed because both genuinely carry the
    same varying signal, and the ones removed because the dropped dim (and its match) never
    varies at all.
    """
    keep: list[int] = []
    duplicates: list[tuple[str, str]] = []
    placeholders: list[tuple[str, str]] = []
    for j in range(matrix.shape[1]):
        dup_of = next((i for i in keep if np.array_equal(matrix[:, i], matrix[:, j])), None)
        if dup_of is None:
            keep.append(j)
        elif np.ptp(matrix[:, j]) == 0:
            placeholders.append((names[j], names[dup_of]))
        else:
            duplicates.append((names[j], names[dup_of]))
    return matrix[:, keep], [names[i] for i in keep], duplicates, placeholders


def _dedupe_warnings(
    col: str, kind: str, duplicates: list[tuple[str, str]], placeholders: list[tuple[str, str]]
) -> list[str]:
    """Build the warning(s) for dims ``_dedupe_duplicate_columns`` dropped from ``col``,
    naming genuine duplicates and unused placeholders separately so the message matches what
    actually happened in the data (see ``_dedupe_duplicate_columns``'s docstring).
    """
    warnings = []
    if duplicates:
        examples = ", ".join(f"{d} same as {k}" for d, k in duplicates[:5])
        more = f", +{len(duplicates) - 5} more" if len(duplicates) > 5 else ""
        warnings.append(
            f"{col}: {len(duplicates)} {kind} duplicate another dim's values and were "
            f"dropped ({examples}{more})"
        )
    if placeholders:
        bare = [d for d, _ in placeholders]
        examples = ", ".join(bare[:5])
        more = f", +{len(placeholders) - 5} more" if len(placeholders) > 5 else ""
        warnings.append(
            f"{col}: {len(placeholders)} {kind} never vary and were dropped as unused "
            f"placeholders ({examples}{more})"
        )
    return warnings


@dataclass
class Episode:
    index: int
    timestamps: np.ndarray
    frame_index: np.ndarray
    action: np.ndarray | None
    state: np.ndarray | None
    task: str | None = None
    meta_length: int | None = None
    # camera key -> (from_timestamp, to_timestamp) in seconds, v3.0 only
    video_spans: dict[str, tuple[float, float]] = field(default_factory=dict)
    # camera key -> (pixel mean, pixel std) over the whole episode, from LeRobot's own
    # per-episode video stats (meta/episodes on v3.0, meta/episodes_stats.jsonl on v2.x)
    camera_stats: dict[str, tuple[float, float]] = field(default_factory=dict)
    # camera key -> (chunk_index, file_index) of the video file holding this episode's
    # footage, v3.0 only -- a v3.0 video file is shared by several episodes, so resolving
    # it (unlike v2.x, where the episode index names the file directly) needs this lookup.
    video_chunk_file: dict[str, tuple[int, int]] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.timestamps)


@dataclass
class Dataset:
    root: Path
    fps: float
    codebase_version: str
    robot_type: str | None
    episodes: list[Episode]
    repo_id: str | None = None
    action_names: list[str] | None = None  # per-dim feature names, e.g. "gripper.pos"
    state_names: list[str] | None = None  # observation.state per-dim feature names
    camera_names: list[str] = field(default_factory=list)  # video-dtype feature names
    video_path_template: str | None = None  # info.json's "video_path", v2.x layout
    chunks_size: int = 1000  # info.json's "chunks_size", for v2.x episode_chunk math
    warnings: list[str] = field(default_factory=list)  # data problems that aren't a load error

    @property
    def total_frames(self) -> int:
        return sum(e.length for e in self.episodes)


def load_dataset(
    source: str | Path,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    episodes: Iterable[int] | None = None,
    max_episodes: int | None = None,
) -> Dataset:
    """Load a dataset from a local LeRobot directory or a Hub repo id like ``lerobot/pusht``.

    ``episodes`` and/or ``max_episodes`` restrict which episodes are loaded, useful for a
    huge dataset (e.g. DROID-scale) where loading everything isn't practical. From the Hub,
    only the data file(s) that actually contain the requested episodes are downloaded
    (metadata is always small and downloaded in full); locally, data files that contain none
    of the requested episodes are never opened. The narrowing is best-effort: if a dataset's
    layout can't be mapped from metadata alone, it falls back to reading everything, still
    correct but without the savings.
    """
    path = Path(source).expanduser()
    repo_id = None
    narrowing = episodes is not None or max_episodes is not None
    if not path.exists():
        repo_id = str(source)
        path = _download(repo_id, revision, cache_dir, ["meta/*", "meta/**"] if narrowing else None)

    info_path = path / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"{info_path} not found; is this a LeRobot dataset?")
    info = _read_json(info_path)

    camera_names = sorted(
        name
        for name, feat in info.get("features", {}).items()
        if isinstance(feat, dict) and feat.get("dtype") == "video"
    )
    episode_meta, duplicate_episodes = _read_episode_meta(path, camera_names)
    want = _resolve_episodes(episode_meta, episodes, max_episodes, duplicate_episodes)

    if repo_id is not None and narrowing:
        names = _needed_data_filenames(path, info, want) if want is not None else None
        patterns = None
        if names is not None:
            patterns = [f"data/*/{n}" for n in sorted(names)] + ["meta/*", "meta/**"]
        path = _download(repo_id, revision, cache_dir, patterns)

    features = info.get("features", {})
    structured_subkeys: dict[str, list[str]] = {}
    literal_names: dict[str, list[str] | None] = {}
    # A real Hub dataset (lookas/astra_grab_floor_toys_base_cmd_pos) declares a literal
    # `action`/`observation.state` feature whose own `names` are a bare per-dim index
    # (`[0, 1, ..., 17]`, which `_flatten_feature_names` already treats as unusable, same
    # as no `names` at all) -- but *also* declares the exact same data split across named
    # structured sub-features (`action.arm_l`, `action.gripper_l`, `action.gripper_r`, ...,
    # the robot's own per-limb command groups), concatenated in meta/info.json's own
    # feature order into precisely the literal column's data (confirmed byte-for-byte on
    # this dataset). With no usable name anywhere, every name-based check (`gripper_dims`,
    # `_match_sync_dims`, ...) saw an unnamed dim, so `gripper_r` -- the one dim that
    # actually opens/closes -- stayed in spike/jump detection like an ordinary joint: 14/15
    # episodes of `lookas/astra_grab_floor_toys_base_cmd_pos` carried a spurious `smoothness`
    # "abrupt action jump(s)" flag (mean score 79.7) from its own ordinary, if coarsely
    # time-sampled, open/close motion. Collected here so a later step (once the data is
    # read) can recover real names for the literal column, but only once that structured
    # concatenation is confirmed to actually match it -- never guessed from name alone.
    name_fallback_subkeys: dict[str, list[str]] = {}
    for col in ("action", "observation.state"):
        if col not in features:
            subkeys = _structured_subfeatures(features, col)
            if subkeys:
                structured_subkeys[col] = subkeys
        else:
            literal_names[col] = _flatten_feature_names(features[col].get("names"))
            if not literal_names[col]:
                subkeys = _structured_subfeatures(features, col)
                if subkeys:
                    name_fallback_subkeys[col] = subkeys
    extra_columns = [k for subkeys in structured_subkeys.values() for k in subkeys]
    extra_columns += [
        k for subkeys in name_fallback_subkeys.values() for k in subkeys if k not in extra_columns
    ]

    frames, stale_episode_index_files, skipped_data_files = _read_frames(
        path, want, info, extra_columns
    )
    tasks = _read_tasks(path)

    warnings: list[str] = []
    structured_names: dict[str, list[str]] = {}
    for col, subkeys in list(structured_subkeys.items()):
        values, used = (
            _concat_structured_columns(frames, subkeys)
            if all(k in frames.columns for k in subkeys)
            else ([], [])
        )
        if used:
            names = _structured_subfeature_names(features, used)
            matrix, names, duplicates, placeholders = _dedupe_duplicate_columns(
                np.stack(values), names
            )
            warnings.extend(
                _dedupe_warnings(col, "structured sub-feature dim(s)", duplicates, placeholders)
            )
            frames[col] = list(matrix)
            structured_subkeys[col] = used  # only the sub-features actually concatenated
            structured_names[col] = names
        else:
            # declared in meta/info.json but missing from the actual data schema, or none
            # of it could be read as a consistent numeric array; nothing to synthesize,
            # fall through to the "no action/state feature" warning below
            del structured_subkeys[col]

    for col, names in literal_names.items():
        if not names or col not in frames.columns:
            continue
        arr = _stack(frames, col)
        if arr is None or arr.shape[1] != len(names):
            # names length disagrees with the actual data (e.g. meta/info.json's own
            # `names` list is shorter than its declared `shape`, as on a real dataset --
            # Voxel51/tavis-head-gr1t2-800ep declares action shape [19] but names
            # ["env", "actions"], and observation.state shape [44] but names ["height",
            # "width", "channels"], neither a real per-dim names list). Leaving the
            # mismatched `names` in place here (the old behaviour) fed it straight into
            # `action_names`/`state_names` below with no further length check, so every
            # name-based lookup in checks.py (`gripper_dims`, `_match_sync_dims`,
            # `_angular_pair_axes`, `_quaternion_action_groups`, `_unused_side_dims`, ...)
            # silently zipped a few real-looking-but-wrong names against the *first* few
            # dims of a wider array instead of leaving every dim unnamed -- the same
            # misalignment risk `_structured_subfeature_names` already guards against for
            # a structured sub-feature's own `names`. Clearing it to `None` here instead
            # makes every one of those name-based lookups degrade the same way they
            # already do for a dataset with no `names` metadata at all, rather than guess.
            literal_names[col] = None
            continue
        matrix, deduped_names, duplicates, placeholders = _dedupe_duplicate_columns(arr, names)
        dim_warnings = _dedupe_warnings(col, "dim(s)", duplicates, placeholders)
        if not dim_warnings:
            continue
        warnings.extend(dim_warnings)
        frames[col] = list(matrix)
        literal_names[col] = deduped_names

    for col, subkeys in name_fallback_subkeys.items():
        if col not in frames.columns:
            continue
        literal_matrix = _stack(frames, col)
        if literal_matrix is None:
            continue
        names = _match_structured_subfeatures_to_literal(frames, features, subkeys, literal_matrix)
        if names is None:
            # the structured sub-features don't actually reproduce this literal column
            # (different order, scaling, or genuinely unrelated data) -- leave it unnamed
            # rather than guess.
            continue
        matrix, deduped_names, duplicates, placeholders = _dedupe_duplicate_columns(
            literal_matrix, names
        )
        warnings.extend(
            _dedupe_warnings(col, "structured sub-feature dim(s)", duplicates, placeholders)
        )
        frames[col] = list(matrix)
        literal_names[col] = deduped_names

    if stale_episode_index_files:
        warnings.append(
            f"{len(stale_episode_index_files)} data file(s) had an episode_index column "
            f"that disagreed with their own filename (likely stale metadata left behind by "
            f"a deleted/renumbered episode); the filename was used instead: "
            f"{stale_episode_index_files}"
        )
    if skipped_data_files:
        warnings.append(
            f"{len(skipped_data_files)} file(s) under data/ don't match this dataset's own "
            f"data_path naming convention and were skipped (likely a stray file left behind "
            f"by a different upload or export, not real episode data): {skipped_data_files}"
        )
    if duplicate_episodes:
        # The dataset's own metadata assigns this episode_index to more than one recording
        # (e.g. two upload/recording sessions that each started numbering from where an
        # earlier, since-edited version of the dataset left off). Grouping frames by
        # episode_index alone -- the whole point of being format-agnostic across v2.x/v3.0
        # layouts -- would silently concatenate two unrelated recordings into one nonsense
        # "episode" (wrong length, non-monotonic timestamps, bogus flags on every check).
        # There's no way to tell which recording is the real one, so both are dropped
        # rather than guessing.
        frames = frames[~frames["episode_index"].isin(duplicate_episodes)]
        warnings.append(
            f"{len(duplicate_episodes)} episode index(es) appear more than once in this "
            f"dataset's own metadata, so their frames were excluded (there's no way to tell "
            f"which recording is the real one): {duplicate_episodes}"
        )

    missing_cols = [
        c
        for c in ("action", "observation.state")
        if c not in features and c not in structured_subkeys
    ]
    if missing_cols:
        # some datasets store action/state under structured per-key feature names instead
        # (e.g. "action.continuous"/"observation.state.vehicle"), reconstructed above when
        # every sub-feature is numeric and actually present in the data; this warns only
        # when that reconstruction found nothing to work with (no literal column and no
        # numeric structured sub-features either), so every episode loads with none of this
        # data and most checks (and duplicate detection) have nothing to score.
        warnings.append(
            f"no {' or '.join(missing_cols)} feature in meta/info.json; most checks and "
            f"duplicate detection need this data and found none for any episode"
        )

    degenerate_cols = []
    for col in ("action", "observation.state"):
        if col in missing_cols or col not in frames.columns:
            continue
        arr = _stack(frames, col)
        if (
            arr is not None
            and arr.shape[0] > 1
            and np.isfinite(arr).all()
            and np.all(arr == arr[0])
        ):
            degenerate_cols.append(col)
    if degenerate_cols:
        # the feature is declared and present (unlike the missing-feature case above) but
        # never actually varies anywhere in the dataset -- e.g. an unpopulated placeholder
        # column shipped as all-zero. DatasetContext.build already reduces such a column's
        # per-dim scale to NaN and check_idle's "no motion detected" fallback correctly fires
        # on every episode as a result (a real zero speed, not an unknown one), but without
        # this warning that reads as every single demo independently failing, rather than the
        # actual cause: this data never carried any signal to begin with.
        warnings.append(
            f"{' and '.join(degenerate_cols)} never vary across any frame in this dataset "
            f"(every value is identical, e.g. an unpopulated placeholder); checks that read "
            f"{'it' if len(degenerate_cols) == 1 else 'them'} will flag every episode as "
            f"having no motion, which reflects the data, not a per-episode defect"
        )

    episodes_out = []
    for ep_idx, group in frames.groupby("episode_index", sort=True):
        group = group.sort_values("frame_index", kind="stable")
        meta = episode_meta.get(int(ep_idx), {})
        task = meta.get("task")
        if task is None and "task_index" in group and len(tasks):
            task = tasks.get(int(group["task_index"].iloc[0]))
        episodes_out.append(
            Episode(
                index=int(ep_idx),
                timestamps=group["timestamp"].to_numpy(dtype=np.float64),
                frame_index=group["frame_index"].to_numpy(dtype=np.int64),
                action=_stack(group, "action"),
                state=_stack(group, "observation.state"),
                task=task,
                meta_length=meta.get("length"),
                video_spans=meta.get("video_spans", {}),
                camera_stats=meta.get("camera_stats", {}),
                video_chunk_file=meta.get("video_chunk_file", {}),
            )
        )

    return Dataset(
        root=path,
        fps=float(info["fps"]),
        codebase_version=str(info.get("codebase_version", "unknown")),
        robot_type=info.get("robot_type"),
        episodes=episodes_out,
        repo_id=repo_id,
        action_names=literal_names["action"]
        if "action" in literal_names
        else structured_names.get("action"),
        state_names=literal_names["observation.state"]
        if "observation.state" in literal_names
        else structured_names.get("observation.state"),
        camera_names=camera_names,
        video_path_template=info.get("video_path"),
        chunks_size=int(info.get("chunks_size", 1000)),
        warnings=warnings,
    )


def _resolve_episodes(
    episode_meta: dict[int, dict],
    episodes: Iterable[int] | None,
    max_episodes: int | None,
    duplicate_episodes: list[int] = (),
) -> frozenset[int] | None:
    """The concrete set of episode indices to load, or ``None`` for "all of them"."""
    if episodes is None and max_episodes is None:
        return None
    existing = sorted(episode_meta)
    if episodes is not None:
        want = sorted({int(e) for e in episodes})
        unknown = sorted(set(want) - set(existing))
        if unknown:
            dup_hit = sorted(set(unknown) & set(duplicate_episodes))
            if dup_hit:
                raise ValueError(
                    f"episode(s) {dup_hit} appear more than once in this dataset's own "
                    "metadata (two unrelated recordings share the same episode_index) and "
                    "were excluded; fix the source dataset before requesting them"
                )
            raise ValueError(f"episode(s) not in the dataset: {unknown}")
    else:
        want = existing
    if max_episodes is not None:
        want = want[:max_episodes]
    if not want:
        raise ValueError("no episodes selected")
    return frozenset(want)


def _needed_data_filenames(root: Path, info: dict, want: frozenset[int]) -> set[str] | None:
    """Basenames of the data files that contain any of ``want``'s episodes.

    Returns ``None`` when metadata alone can't narrow it down (an unrecognised layout), so
    the caller falls back to reading/downloading everything.
    """
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v3"):
        # v2.x: one episode per file, named episode_<index>.parquet regardless of chunk dir
        return {f"episode_{idx:06d}.parquet" for idx in want}

    template = info.get("data_path")
    episode_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not template or not episode_files:
        return None
    cols = ["episode_index", "data/chunk_index", "data/file_index"]
    frames = []
    for f in episode_files:
        if not set(cols).issubset(_read_parquet_schema(f)):
            return None
        frames.append(_read_parquet_table(f, columns=cols).to_pandas())
    df = pd.concat(frames, ignore_index=True)
    hit = df[df["episode_index"].isin(want)]
    pairs = hit[["data/chunk_index", "data/file_index"]].drop_duplicates()
    return {
        Path(template.format(chunk_index=int(c), file_index=int(fi))).name
        for c, fi in pairs.itertuples(index=False)
    }


def _download(
    repo_id: str, revision: str | None, cache_dir: str | Path | None, patterns: list[str] | None
) -> Path:
    from huggingface_hub import snapshot_download

    try:
        local = snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=patterns or HUB_PATTERNS,
            cache_dir=cache_dir,
        )
    except OSError as exc:
        # huggingface_hub raises a variety of HfHubHTTPError subclasses for a mistyped
        # repo id, a private/gated repo with no token, or an unreachable Hub (all of
        # which, like a plain requests connection error, are OSError subclasses) -- with
        # a long, HTTP-flavored message but no demoqc context, and with nothing catching
        # it, a user hitting any of these got a raw multi-frame Python traceback instead
        # of the one-line "demoqc: ..." every other load error already prints.
        raise FileNotFoundError(
            f"could not load {repo_id!r} from the Hugging Face Hub: {exc}"
        ) from exc
    return Path(local)


_V2X_EPISODE_FILENAME = re.compile(r"episode_(\d+)\.parquet$")
_DATA_PATH_PLACEHOLDER = re.compile(r"\{[a-zA-Z_]+(?::[^}]*)?\}")


def _data_filename_pattern(info: dict) -> re.Pattern | None:
    """Regex matching just the basename of a genuine data file, derived from
    ``info["data_path"]``'s own template (e.g. ``data/chunk-{chunk_index:03d}/
    file-{file_index:03d}.parquet`` -> files named ``file-<digits>.parquet``).

    A real dataset's ``data/`` directory can hold more than the LeRobot-format data files
    it declares -- e.g. a stray ``data/train-00000-of-00001.parquet`` left behind by an
    older upload or by the Hub's own dataset-viewer/export tooling, sitting alongside the
    real ``data/chunk-000/episode_*.parquet`` files. Blindly globbing every ``*.parquet``
    under ``data/`` (the old behaviour) reads that file's own, unrelated rows as if they
    were real episode data: its ``episode_index``/``task_index`` values are whatever the
    stray file happens to carry, not a real recording at all -- found on a real Hub dataset
    (``jackvial/koch_test``, a 2-episode/596-frame-each koch-arm dataset): the stray
    ``data/train-00000-of-00001.parquet`` added 297 bogus frames under a phantom
    ``episode_index=2`` (never declared in ``meta/episodes.jsonl``) with an all-NaN
    ``task_index`` column, crashing the loader outright (``int(nan)``) once grouped by
    episode. Returns ``None`` if ``data_path`` is missing (an unrecognised/old metadata
    shape), so the caller falls back to the old, unfiltered behaviour rather than guessing.
    """
    template = info.get("data_path")
    if not template:
        return None
    basename = str(template).rsplit("/", 1)[-1]
    parts = [re.escape(p) for p in _DATA_PATH_PLACEHOLDER.split(basename)]
    return re.compile("^" + r"\d+".join(parts) + "$")


def _read_frames(
    root: Path, want: frozenset[int] | None, info: dict, extra_columns: list[str] = ()
) -> tuple[pd.DataFrame, list[int], list[str]]:
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    skipped_files: list[str] = []
    pattern = _data_filename_pattern(info)
    if pattern is not None:
        matched = [f for f in files if pattern.match(f.name)]
        if matched:
            skipped_files = sorted(f.name for f in files if f not in matched)
            files = matched
    if want is not None:
        names = _needed_data_filenames(root, info, want)
        if names is not None:
            narrowed = [f for f in files if f.name in names]
            if narrowed:
                files = narrowed
    is_v2x = not str(info.get("codebase_version", "")).startswith("v3")
    wanted_columns = _FRAME_COLUMNS + ["task_index"] + list(extra_columns)
    tables = []
    stale_episode_index_files: list[int] = []
    for f in files:
        names = _read_parquet_schema(f)
        table = _read_parquet_table(f, columns=[c for c in wanted_columns if c in names])
        # v2.x is one episode per file, named by that episode's index (the ``data_path``
        # template in meta/info.json embeds it directly, and meta/episodes.jsonl's own
        # ``episode_index`` already assumes the filename is authoritative -- see
        # ``_needed_data_filenames`` below). A real dataset can still disagree: e.g. a
        # recording tool that deletes a bad take and renumbers the remaining files/
        # episodes.jsonl entries contiguously, but never rewrites the stale, pre-deletion
        # ``episode_index`` values baked into each file's own rows. Grouping by that stale
        # column instead of the (correct) filename then merges/misattributes whole files'
        # worth of frames under the wrong episode -- confirmed on a real Hub dataset
        # (jchandru08/so100_press_red_button): several files' internal episode_index was
        # offset from their filename by 2-3, so frames from file 14 (named episode_000014,
        # but internally tagged episode_index=16) landed in the group for episode 16 while
        # the frames rightfully at position 14/15 vanished from ``want`` filtering and the
        # "no such episode" count was silently off. Filename wins: it's what every other
        # piece of metadata (episodes.jsonl, episode-stats, video paths) is keyed on.
        if is_v2x and "episode_index" in table.schema.names:
            m = _V2X_EPISODE_FILENAME.search(f.name)
            if m:
                file_episode_index = int(m.group(1))
                col = table.column("episode_index")
                if col.to_pylist() != [file_episode_index] * table.num_rows:
                    stale_episode_index_files.append(file_episode_index)
                    fixed = pa.array([file_episode_index] * table.num_rows, type=col.type)
                    table = table.set_column(
                        table.schema.get_field_index("episode_index"), "episode_index", fixed
                    )
        tables.append(table)
    # "permissive" (not "default") is required here: some real datasets' per-episode/file
    # parquet files disagree on the dtype of the same column (e.g. float32 vs float64 for
    # `action`), and "default" raises instead of unifying to the common wider type.
    table = pa.concat_tables(tables, promote_options="permissive")
    df = table.to_pandas()
    for required in ("episode_index", "frame_index", "timestamp"):
        if required not in df:
            raise ValueError(f"dataset frames are missing the '{required}' column")
    if want is not None:
        df = df[df["episode_index"].isin(want)]
    return df, sorted(stale_episode_index_files), skipped_files


def _stack(group: pd.DataFrame, column: str) -> np.ndarray | None:
    if column not in group:
        return None
    values = group[column].to_numpy()
    if len(values) == 0:
        return np.zeros((0, 0))
    arr = np.stack(values).astype(np.float64)
    return arr.reshape(len(values), -1)


def _flatten_numbers(value: object, out: list[float]) -> None:
    if value is None:
        return
    if isinstance(value, list | tuple | np.ndarray):
        for v in value:
            _flatten_numbers(v, out)
        return
    with contextlib.suppress(TypeError, ValueError):
        out.append(float(value))


def _image_stat_scalar(value: object) -> float | None:
    """Collapse a nested per-channel video stat (e.g. ``[[[0.58]], [[0.61]], [[0.55]]]``)
    to a single scalar by averaging across channels and any other nesting. Parquet round-
    trips these as ragged (non-rectangular) arrays, so this walks them recursively instead
    of relying on ``np.asarray`` to infer a uniform shape."""
    out: list[float] = []
    _flatten_numbers(value, out)
    if not out:
        return None
    arr = np.array(out, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    return float(arr.mean())


def _read_episode_meta(
    root: Path, camera_names: list[str] = ()
) -> tuple[dict[int, dict], list[int]]:
    """Per-episode metadata: task, declared length, (v3.0) video time spans, and each
    camera's whole-episode pixel mean/std from LeRobot's own per-episode video stats.

    Also returns any episode indices that appear more than once across the dataset's own
    metadata files (e.g. two recording/upload sessions that each numbered episodes from
    the same starting point) -- these are excluded from ``meta`` since there's no way to
    tell which occurrence is the real one.
    """
    meta: dict[int, dict] = {}
    v3_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if v3_files:
        df = pd.concat([_read_parquet_table(f).to_pandas() for f in v3_files], ignore_index=True)
        counts = df["episode_index"].value_counts()
        duplicate_indices = sorted(int(i) for i in counts[counts > 1].index)
        dup_set = set(duplicate_indices)
        cameras = sorted(
            {
                c.split("/")[1]
                for c in df.columns
                if c.startswith("videos/") and c.endswith("/from_timestamp")
            }
        )
        stat_cams = [
            cam
            for cam in camera_names
            if f"stats/{cam}/mean" in df.columns and f"stats/{cam}/std" in df.columns
        ]
        for row in df.to_dict("records"):
            ep_idx = int(row["episode_index"])
            if ep_idx in dup_set:
                continue
            spans = {
                cam: (
                    float(row[f"videos/{cam}/from_timestamp"]),
                    float(row[f"videos/{cam}/to_timestamp"]),
                )
                for cam in cameras
                if pd.notna(row.get(f"videos/{cam}/from_timestamp"))
            }
            chunk_file = {
                cam: (int(row[f"videos/{cam}/chunk_index"]), int(row[f"videos/{cam}/file_index"]))
                for cam in cameras
                if f"videos/{cam}/chunk_index" in df.columns
                and f"videos/{cam}/file_index" in df.columns
                and pd.notna(row.get(f"videos/{cam}/chunk_index"))
                and pd.notna(row.get(f"videos/{cam}/file_index"))
            }
            camera_stats = {}
            for cam in stat_cams:
                mean = _image_stat_scalar(row.get(f"stats/{cam}/mean"))
                std = _image_stat_scalar(row.get(f"stats/{cam}/std"))
                if mean is not None and std is not None:
                    camera_stats[cam] = (mean, std)
            meta[ep_idx] = {
                "length": int(row["length"]) if "length" in row else None,
                "task": _first_task(row.get("tasks")),
                "video_spans": spans,
                "camera_stats": camera_stats,
                "video_chunk_file": chunk_file,
            }
        return meta, duplicate_indices

    episode_stats = _read_v2_episode_stats(root, camera_names)
    jsonl = root / "meta" / "episodes.jsonl"
    duplicate_indices: list[int] = []
    if jsonl.exists():
        rows = _read_jsonl(jsonl)
        counts = Counter(int(row["episode_index"]) for row in rows)
        duplicate_indices = sorted(idx for idx, n in counts.items() if n > 1)
        dup_set = set(duplicate_indices)
        for row in rows:
            ep_idx = int(row["episode_index"])
            if ep_idx in dup_set:
                continue
            meta[ep_idx] = {
                "length": row.get("length"),
                "task": _first_task(row.get("tasks")),
                "camera_stats": episode_stats.get(ep_idx, {}),
            }
    return meta, duplicate_indices


def _read_v2_episode_stats(
    root: Path, camera_names: list[str]
) -> dict[int, dict[str, tuple[float, float]]]:
    """v2.x per-episode video stats from ``meta/episodes_stats.jsonl``: camera -> (pixel
    mean, pixel std) over the whole episode."""
    out: dict[int, dict[str, tuple[float, float]]] = {}
    jsonl = root / "meta" / "episodes_stats.jsonl"
    if not camera_names or not jsonl.exists():
        return out
    for row in _read_jsonl(jsonl):
        stats = row.get("stats") or {}
        cams = {}
        for cam in camera_names:
            s = stats.get(cam)
            if not s:
                continue
            mean = _image_stat_scalar(s.get("mean"))
            std = _image_stat_scalar(s.get("std"))
            if mean is not None and std is not None:
                cams[cam] = (mean, std)
        out[int(row["episode_index"])] = cams
    return out


def _read_tasks(root: Path) -> dict[int, str]:
    parquet = root / "meta" / "tasks.parquet"
    if parquet.exists():
        df = _read_parquet_table(parquet).to_pandas()
        # v3.0 stores the task string as the index and task_index as a column
        return {int(i): str(t) for t, i in zip(df.index, df["task_index"], strict=True)}
    jsonl = root / "meta" / "tasks.jsonl"
    if jsonl.exists():
        rows = _read_jsonl(jsonl)
        return {int(r["task_index"]): str(r["task"]) for r in rows}
    return {}


def _first_task(tasks) -> str | None:
    if tasks is None:
        return None
    if isinstance(tasks, str):
        return tasks
    tasks = list(tasks)
    return str(tasks[0]) if tasks else None
