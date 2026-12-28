import json

import numpy as np
import pandas as pd
import pytest

from demoqc.dataset import load_dataset
from tests.conftest import FEATURE_NAMES, FPS, EpisodeSpec, clean_specs, make_episode


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_loads_both_layouts(make_dataset, version):
    specs = clean_specs(4)
    ds = load_dataset(make_dataset(specs, version))

    assert ds.fps == FPS
    assert ds.codebase_version == version
    assert [e.index for e in ds.episodes] == [0, 1, 2, 3]
    for ep, spec in zip(ds.episodes, specs, strict=True):
        assert ep.length == int(spec.seconds * FPS)
        assert ep.meta_length == ep.length
        assert ep.task == "pick the cube"
        assert ep.action.shape == (ep.length, 6)
        assert ep.state.shape == (ep.length, 6)
        assert np.all(np.diff(ep.frame_index) == 1)


def test_grouped_feature_names_are_flattened(make_dataset):
    # Found scoring real ALOHA-format Hub datasets (e.g. lerobot/aloha_static_cups_open):
    # their meta/info.json stores action/observation.state "names" as a dict grouping all
    # dims under a single motor-group key ({"motors": ["left_waist", ..., "right_gripper"]})
    # instead of a flat list. Reading that dict as-is made `gripper_dims` search its *keys*
    # ("motors") for "gripper" (never found) and `_match_sync_dims` pair the single key as
    # if it were dim 0 (pairing away all 13 other dims) -- both completely silent, no error,
    # just a disabled check and a wrong one. ds.action_names/state_names must come out as
    # the flat per-dim list either way.
    ds = load_dataset(make_dataset(clean_specs(2), grouped_names=True))
    from tests.conftest import FEATURE_NAMES

    assert ds.action_names == FEATURE_NAMES
    assert ds.state_names == FEATURE_NAMES


def test_wrapped_feature_names_are_flattened(make_dataset):
    # Found scoring a real Hub dataset (flex-pi/self_repair_gripper_dagger, a bimanual
    # arm+gripper teleop dataset): its meta/info.json stores action/observation.state
    # "names" as the flat per-dim list wrapped in an extra, redundant outer list
    # ([[...]], one element, itself a list) instead of the flat list itself. Reading that
    # as-is made every per-dim name consumer (gripper_dims, _match_sync_dims) iterate a
    # single "dim" whose "name" is the whole list, crashing on the first `name.lower()`
    # call (AttributeError: 'list' object has no attribute 'lower') before any check ran.
    # ds.action_names/state_names must come out as the flat per-dim list either way.
    ds = load_dataset(make_dataset(clean_specs(2), wrapped_names=True))

    assert ds.action_names == FEATURE_NAMES
    assert ds.state_names == FEATURE_NAMES


def test_mismatched_length_feature_names_are_dropped_not_misaligned(make_dataset):
    # Found scoring a real Hub dataset (Voxel51/tavis-head-gr1t2-800ep): its meta/info.json
    # declares action shape [19] with names ["env", "actions"] (2 entries, not a real per-dim
    # names list at all) and observation.state shape [44] with names ["height", "width",
    # "channels"] (likewise). `_dedupe_duplicate_columns`'s own length check already skips
    # *dedup* when names and shape disagree ("don't guess"), but left the mismatched names
    # list in place for the final ds.action_names/state_names assignment -- so every
    # name-based lookup downstream (gripper_dims, _match_sync_dims, _angular_pair_axes,
    # _quaternion_action_groups, _unused_side_dims, ...) silently zipped these few
    # wrong-but-real-looking names against only the *first* couple of a much wider action/
    # state array, instead of treating the dataset as having no per-dim names at all (the
    # same safe fallback _structured_subfeature_names already uses for a structured
    # sub-feature's own length-mismatched names). ds.action_names/state_names must come out
    # as None, not a truncated/misaligned 2-element list.
    ds = load_dataset(make_dataset(clean_specs(2), truncated_names=True))

    assert ds.action_names is None
    assert ds.state_names is None
    assert ds.episodes[0].action.shape == (ds.episodes[0].length, 6)


def test_stale_v2x_episode_index_uses_the_filename_instead(make_dataset):
    # Found scoring a real Hub dataset (jchandru08/so100_press_red_button): its recording
    # tool deleted some bad takes and renumbered the remaining per-episode files and
    # meta/episodes.jsonl entries contiguously (0..28), but never rewrote the stale,
    # pre-deletion episode_index values baked into each file's own rows -- so file
    # "episode_000014.parquet" (meta/episodes.jsonl says episode_index=14, length=594)
    # actually carried episode_index=16 in every one of its rows. Grouping by that stale
    # column instead of the filename merged/misattributed whole files' worth of frames
    # under the wrong episode: some episodes vanished (none of their real frames matched
    # any requested index) while others silently gained another file's frames, producing
    # bogus "metadata says N frames, data has M" errors and losing episodes outright when
    # narrowed with --max-episodes. Every one of the 5 episodes must load intact, keyed by
    # its filename position, with its own real length and no cross-episode contamination.
    specs = clean_specs(5)
    ds = load_dataset(make_dataset(specs, "v2.1", stale_v2x_episode_index={3: 7, 4: 8}))

    assert [e.index for e in ds.episodes] == [0, 1, 2, 3, 4]
    for ep, spec in zip(ds.episodes, specs, strict=True):
        assert ep.length == int(spec.seconds * FPS)
        assert ep.meta_length == ep.length
    assert ds.warnings == [
        "2 data file(s) had an episode_index column that disagreed with their own "
        "filename (likely stale metadata left behind by a deleted/renumbered episode); "
        "the filename was used instead: [3, 4]"
    ]


def test_stray_data_file_is_skipped_not_loaded_as_an_episode(make_dataset):
    # Found scoring a real Hub dataset (jackvial/koch_test, a 2-episode/596-frame-each
    # koch-arm dataset): its repo carries a stray data/train-00000-of-00001.parquet (left
    # behind by an older upload/export) alongside the real data/chunk-000/episode_*.parquet
    # files. The old code globbed every *.parquet under data/ with no filtering, so this
    # file's own unrelated rows -- a phantom episode_index never declared in
    # meta/episodes.jsonl, with an all-NaN task_index column -- were read as real episode
    # data, crashing the loader outright with "ValueError: cannot convert float NaN to
    # integer" once grouped by episode and the task-index fallback ran int() on it. Loading
    # must succeed, keep exactly the real episodes (not the phantom one), and warn that a
    # file was skipped.
    specs = clean_specs(2)
    ds = load_dataset(make_dataset(specs, "v2.1", stray_data_file=True))

    assert [e.index for e in ds.episodes] == [0, 1]
    for ep, spec in zip(ds.episodes, specs, strict=True):
        assert ep.length == int(spec.seconds * FPS)
    assert ds.warnings == [
        "1 file(s) under data/ don't match this dataset's own data_path naming convention "
        "and were skipped (likely a stray file left behind by a different upload or "
        "export, not real episode data): ['train-00000-of-00001.parquet']"
    ]


def test_loads_dataset_with_mixed_dtype_across_data_files(make_dataset):
    # Found scoring a real Hub dataset (RoboCOIN/Agilex_Cobot_Magic_place_towel_flat):
    # scoring the whole dataset crashed with pyarrow.lib.ArrowTypeError ("Unable to merge:
    # Field action has incompatible types: list<element: double> vs list<element: float>")
    # in _read_frames's pa.concat_tables, because only some of the dataset's v3.0 data files
    # had action/observation.state written as float64 while the rest used the usual
    # float32. Loading must succeed and the data must come out as real float64, not raise.
    ds = load_dataset(make_dataset(clean_specs(4), "v3.0", data_files=2, mixed_dtype_files=True))

    assert [e.index for e in ds.episodes] == [0, 1, 2, 3]
    for ep in ds.episodes:
        assert ep.action.shape == (ep.length, 6)
        assert ep.state.shape == (ep.length, 6)


def test_structured_action_state_names_load_as_missing_with_a_warning(make_dataset):
    # Found scoring a real Hub dataset (a driving dataset) whose meta/info.json has no
    # literal "action"/"observation.state" feature at all -- it stores this data under
    # structured per-key names instead (e.g. "action.continuous", "observation.state.vehicle"),
    # a representation demoqc doesn't read. Every episode must load with action/state as
    # None (not silently substitute something else), and the dataset should say why instead
    # of leaving every check mysteriously empty with no explanation.
    ds = load_dataset(make_dataset(clean_specs(3), omit_action_state=True))

    for ep in ds.episodes:
        assert ep.action is None
        assert ep.state is None
    assert ds.warnings == [
        "no action or observation.state feature in meta/info.json; most checks and "
        "duplicate detection need this data and found none for any episode"
    ]


def test_dataset_wide_constant_action_and_state_gets_a_warning(make_dataset):
    # Found scoring a real Hub dataset (wake-inc/wake-egocentric-10h-sample, an egocentric
    # hand-tracking dataset): meta/info.json declares a real action/observation.state
    # feature with real per-dim names (u, v, d, qx, qy, qz, qw, grip), and it loads fine
    # (ep.action/ep.state are not None, unlike the structured-subfeature case above) -- but
    # every single value in both columns, across every episode, is bit-identical (an
    # unpopulated placeholder shipped as all zero, confirmed directly against the real
    # dataset). This is exactly the dataset-wide-frozen-action scenario check_idle's
    # absolute "no motion detected" fallback is already designed to flag (see
    # test_checks.py::test_frozen_action_whole_dataset_flags_no_motion): every episode
    # correctly gets that ERROR (mean score 33.3, 15/15 episodes flagged on the real
    # dataset), but with nothing anywhere explaining that the cause is placeholder data
    # with no signal at all, rather than every demo independently failing to move.
    specs = [EpisodeSpec(seconds=4.0, frozen_action=True, seed=0) for _ in range(3)]
    ds = load_dataset(make_dataset(specs))

    assert ds.warnings == [
        "action and observation.state never vary across any frame in this dataset "
        "(every value is identical, e.g. an unpopulated placeholder); checks that read "
        "them will flag every episode as having no motion, which reflects the data, not "
        "a per-episode defect"
    ]


def test_structured_action_state_is_concatenated_from_numeric_subfeatures(make_dataset):
    # Follow-up to the test above (see also the yaak-ai/L2D entry in ROADMAP.md's Log): a
    # dataset with no literal action/observation.state feature isn't necessarily
    # unreadable -- the real dataset stores action/state in a structured, per-key form
    # instead ("action.continuous"/"action.discrete", "observation.state.vehicle"/
    # "observation.state.road"/..., with several "string"-dtype sub-features mixed in
    # among numeric ones). demoqc should reconstruct the numeric sub-features into a flat
    # action/state array (skipping the string ones, which can't be concatenated into a
    # numeric array and carry no signal any check reads) instead of giving up, so every
    # check -- not just the already-fixed false exact-duplicate one -- gets real signal.
    specs = clean_specs(3)
    ds = load_dataset(make_dataset(specs, structured_action_state=True))

    assert ds.warnings == []
    for ep, spec in zip(ds.episodes, specs, strict=True):
        _, orig_action, orig_state = make_episode(spec)
        want_action = orig_action.astype(np.float32).astype(np.float64)
        want_state = orig_state.astype(np.float32).astype(np.float64)
        np.testing.assert_allclose(ep.action, want_action)
        np.testing.assert_allclose(ep.state, want_state)
    want_names = [f"part_a.{n}" for n in FEATURE_NAMES[:3]] + [
        f"part_b.{n}" for n in FEATURE_NAMES[3:]
    ]
    assert ds.action_names == want_names
    assert ds.state_names == want_names


def test_duplicate_structured_subfeature_dims_are_dropped_with_a_warning(make_dataset):
    # Found scoring a real Hub dataset (unitreerobotics/G1_Dex1_Arrange_Surgical_Kits, a
    # Unitree G1 humanoid): its meta/info.json has no literal action/observation.state
    # feature, just dotted structured sub-features (see the test above), and two of those
    # groups -- action.lower_body (hip/knee/ankle joints for both legs plus the waist) and
    # the separate action.left_leg/action.right_leg -- report the exact same 12 physical leg
    # joints twice under different sub-feature keys (confirmed directly: byte-identical
    # across the whole dataset). Concatenating every numeric sub-feature unconditionally
    # (the 2026-11-14 fix) counts each duplicated joint twice in the reconstructed action
    # array: a genuine jump on one of those joints would be reported as two separate
    # smoothness flags instead of one, and check_idle/check_length's RMS speed over all
    # action dims over-weights the duplicated legs relative to every non-duplicated joint.
    # demoqc should drop the later duplicate columns (keeping the first, by meta/info.json's
    # own feature order) and say so, instead of silently double-counting them.
    specs = clean_specs(3)
    ds = load_dataset(
        make_dataset(specs, structured_action_state=True, duplicate_structured_dim=True)
    )

    want_names = [f"part_a.{n}" for n in FEATURE_NAMES[:3]] + [
        f"part_b.{n}" for n in FEATURE_NAMES[3:]
    ]
    assert ds.action_names == want_names  # the 3 "part_a_dup" dims are gone, not appended
    assert ds.state_names == want_names
    for ep, spec in zip(ds.episodes, specs, strict=True):
        _, orig_action, orig_state = make_episode(spec)
        want_action = orig_action.astype(np.float32).astype(np.float64)
        np.testing.assert_allclose(ep.action, want_action)
        assert ep.action.shape[1] == len(want_names)
    assert ds.warnings == [
        "action: 3 structured sub-feature dim(s) duplicate another dim's values and were "
        "dropped (part_a_dup.dup_joint_0 same as part_a.joint_0, "
        "part_a_dup.dup_joint_1 same as part_a.joint_1, "
        "part_a_dup.dup_joint_2 same as part_a.joint_2)"
    ]


def test_structured_subfeatures_recover_names_for_an_unnamed_literal_action_state(make_dataset):
    # Found scoring a real Hub dataset (lookas/astra_grab_floor_toys_base_cmd_pos): its
    # meta/info.json declares a literal action/observation.state feature (the one actually
    # read) whose own "names" are a bare per-dim index ([0, 1, ..., 17]) -- unusable, same
    # as no names at all -- while *also* declaring named structured sub-features
    # (action.arm_l, action.gripper_l, action.arm_r, action.gripper_r, action.base,
    # action.head) that, concatenated in meta/info.json's own order, reproduce the literal
    # column's data exactly. With no usable name anywhere, every name-based check
    # (gripper_dims, ...) saw an unnamed dim, so the one dim that actually opens/closes
    # (gripper_r) stayed in spike/jump detection like an ordinary joint: 14/15 episodes
    # carried a spurious smoothness "abrupt action jump(s)" flag from its own ordinary,
    # coarsely time-sampled open/close motion (mean score 79.7 -> 86.3 once named and
    # excluded like any other recognized gripper). The real dataset's structured
    # sub-features also declare two more (action.eef_l/action.eef_r, a forward-kinematics-
    # derived pose) sandwiched in between that are *not* part of the literal column at all
    # -- demoqc must skip those rather than give up, since every other sub-feature still
    # reproduces the literal data exactly once they're skipped.
    specs = clean_specs(3)
    ds = load_dataset(make_dataset(specs, unnamed_literal_with_structured_fallback=True))

    want_names = [f"part_a.{n}" for n in FEATURE_NAMES[:3]] + [
        f"part_b.{n}" for n in FEATURE_NAMES[3:]
    ]
    assert ds.action_names == want_names  # "extra_pose" is skipped, not folded in
    assert ds.state_names == want_names
    for ep, spec in zip(ds.episodes, specs, strict=True):
        _, orig_action, orig_state = make_episode(spec)
        want_action = orig_action.astype(np.float32).astype(np.float64)
        want_state = orig_state.astype(np.float32).astype(np.float64)
        np.testing.assert_allclose(ep.action, want_action)
        np.testing.assert_allclose(ep.state, want_state)
    assert ds.warnings == []


def test_duplicate_literal_dim_is_dropped_with_a_warning(make_dataset):
    # Found scoring a real Hub dataset (RoboCOIN/Galbot_G1_load_floor_trash_3, a wheeled-base
    # humanoid): unlike the structured-sub-feature case above, this dataset has a literal,
    # single flat action/observation.state feature -- but its own meta/info.json names list
    # declares a mobile-base position dim (base_pos_x_m) and a separately-named "velocity" dim
    # (base_vel_x_m_s) that turn out to carry the exact same recorded values throughout, not an
    # independent measurement or its derivative (confirmed directly: np.array_equal across the
    # whole dataset, for both action and observation.state, on 3 separate dim pairs). The
    # structured-sub-feature dedup fix never runs on a literal feature's own names list, so
    # these duplicates loaded unnoticed: a genuine jump on one of them would be reported as two
    # separate smoothness flags instead of one, and check_idle/check_length's RMS speed over
    # all action dims over-weights the duplicated dim relative to every non-duplicated one.
    # demoqc should drop the later duplicate dim (keeping the first) and say so, the same as it
    # already does for the structured case.
    specs = clean_specs(3)
    ds = load_dataset(make_dataset(specs, duplicate_literal_dim=True))

    assert ds.action_names == FEATURE_NAMES  # the "dup_joint_0" dim is gone, not appended
    assert ds.state_names == FEATURE_NAMES
    for ep, spec in zip(ds.episodes, specs, strict=True):
        _, orig_action, orig_state = make_episode(spec)
        want_action = orig_action.astype(np.float32).astype(np.float64)
        want_state = orig_state.astype(np.float32).astype(np.float64)
        np.testing.assert_allclose(ep.action, want_action)
        np.testing.assert_allclose(ep.state, want_state)
        assert ep.action.shape[1] == len(FEATURE_NAMES)
    assert ds.warnings == [
        "action: 1 dim(s) duplicate another dim's values and were dropped "
        "(dup_joint_0 same as joint_0)",
        "observation.state: 1 dim(s) duplicate another dim's values and were dropped "
        "(dup_joint_0 same as joint_0)",
    ]


def test_placeholder_duplicate_dims_are_dropped_as_unused_not_duplicates(make_dataset):
    # Found scoring a real Hub dataset (Hannibal52Barca/icl-dataset-joint-space, a bimanual
    # arm with no wheeled base or lift mechanism): its literal action feature declares
    # base_vel.vx/vy/omega and a separate lift_cmd.lift_cmd, all of which are confirmed
    # (directly, across every loaded frame) to sit at a constant 0.0 -- four physically
    # unrelated, never-populated placeholder dims, not a signal duplicated under a second
    # name. The existing duplicate-dim dedup (built for RoboCOIN/Galbot_G1_load_floor_trash_3,
    # see test_duplicate_literal_dim_is_dropped_with_a_warning above) can't tell the two cases
    # apart: it reported "vy same as vx", "omega same as vx", implying the same
    # mislabeled/duplicated-signal defect as the real Galbot case, which is the wrong story for
    # a coincidence between several independently unused dims. demoqc should still drop these
    # inert, always-constant dims (an unused placeholder adds nothing to keep around), but
    # report them separately as unused placeholders rather than duplicates.
    specs = clean_specs(3)
    ds = load_dataset(make_dataset(specs, placeholder_duplicate_dim=True))

    # "unused_b" is dropped as a duplicate of "unused_a" (both constant 0.0); "unused_a"
    # itself is the first occurrence, so it's kept, same as any other dedup survivor.
    want_names = FEATURE_NAMES + ["unused_a"]
    assert ds.action_names == want_names
    assert ds.state_names == want_names
    for ep, spec in zip(ds.episodes, specs, strict=True):
        _, orig_action, orig_state = make_episode(spec)
        want_action = orig_action.astype(np.float32).astype(np.float64)
        want_state = orig_state.astype(np.float32).astype(np.float64)
        np.testing.assert_allclose(ep.action[:, : len(FEATURE_NAMES)], want_action)
        np.testing.assert_allclose(ep.state[:, : len(FEATURE_NAMES)], want_state)
        assert np.all(ep.action[:, -1] == 0.0)
        assert ep.action.shape[1] == len(want_names)
    assert ds.warnings == [
        "action: 1 dim(s) never vary and were dropped as unused placeholders (unused_b)",
        "observation.state: 1 dim(s) never vary and were dropped as unused placeholders (unused_b)",
    ]


def test_v3_video_spans(make_dataset):
    ds = load_dataset(make_dataset(clean_specs(2)))
    start, end = ds.episodes[0].video_spans["observation.images.top"]
    assert end - start == pytest.approx(ds.episodes[0].length / FPS)


def test_missing_info_json(tmp_path):
    with pytest.raises(FileNotFoundError, match="info.json"):
        load_dataset(tmp_path)


def test_episodes_filter_v3_skips_other_data_files(make_dataset):
    # 6 episodes over 3 files: file-000 has 0-1, file-001 has 2-3, file-002 has 4-5
    root = make_dataset(clean_specs(6), "v3.0", data_files=3)
    data_dir = root / "data" / "chunk-000"
    files = sorted(data_dir.glob("*.parquet"))
    assert len(files) == 3
    for f in files[1:]:  # corrupt the files episodes 0-1 don't need
        f.write_bytes(b"not a parquet file")

    ds = load_dataset(root, episodes=[0, 1])
    assert [e.index for e in ds.episodes] == [0, 1]


def test_episodes_filter_v2_skips_other_episode_files(make_dataset):
    root = make_dataset(clean_specs(4), "v2.1")
    data_dir = root / "data" / "chunk-000"
    for f in sorted(data_dir.glob("*.parquet")):
        if f.name != "episode_000002.parquet":
            f.write_bytes(b"not a parquet file")

    ds = load_dataset(root, episodes=[2])
    assert [e.index for e in ds.episodes] == [2]


def test_episodes_filter_matches_full_load(make_dataset):
    root = make_dataset(clean_specs(6), "v3.0", data_files=3)
    full = load_dataset(root)
    filtered = load_dataset(root, episodes=[1, 4])
    assert [e.index for e in filtered.episodes] == [1, 4]
    for i in (1, 4):
        full_ep = next(e for e in full.episodes if e.index == i)
        filt_ep = next(e for e in filtered.episodes if e.index == i)
        np.testing.assert_array_equal(full_ep.action, filt_ep.action)
        np.testing.assert_array_equal(full_ep.timestamps, filt_ep.timestamps)


def test_unknown_episode_raises(make_dataset):
    root = make_dataset(clean_specs(3))
    with pytest.raises(ValueError, match=r"\[99\]"):
        load_dataset(root, episodes=[99])


def test_max_episodes(make_dataset):
    root = make_dataset(clean_specs(6))
    ds = load_dataset(root, max_episodes=3)
    assert [e.index for e in ds.episodes] == [0, 1, 2]


def test_episodes_and_max_episodes_combine(make_dataset):
    root = make_dataset(clean_specs(6))
    ds = load_dataset(root, episodes=[4, 1, 5], max_episodes=2)
    assert [e.index for e in ds.episodes] == [1, 4]


def test_duplicate_episode_index_v3_is_excluded_not_merged(make_dataset):
    """A real community dataset (kmg0620/so101_bomb_pick_place_v1) had two batches of
    episodes uploaded under overlapping episode_index values (a second recording session
    that renumbered from 0 instead of continuing the first). Grouping frames by
    episode_index -- the whole point of being format-agnostic across data file layouts --
    silently concatenated the two unrelated recordings into one nonsense "episode": wrong
    length, a pile of non-increasing timestamp steps, and a cascade of bogus flags on every
    other check. There's no way to tell which recording is the real one, so both must be
    dropped instead of merged or arbitrarily picked.
    """
    root = make_dataset(clean_specs(4), "v3.0", data_files=2)  # file-000: ep 0,1; file-001: ep 2,3
    meta_dir = root / "meta" / "episodes" / "chunk-000"
    meta_df = pd.read_parquet(meta_dir / "file-000.parquet")
    dup_meta = meta_df[meta_df["episode_index"] == 1].copy()
    dup_meta["data/file_index"] = 2
    dup_meta.to_parquet(meta_dir / "file-001b.parquet")

    data_df = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    ep1 = data_df[data_df["episode_index"] == 1]
    dup_data = ep1.iloc[: len(ep1) // 2].copy()  # a second, unrelated "episode 1" recording
    dup_data.to_parquet(root / "data" / "chunk-000" / "file-002.parquet")

    ds = load_dataset(root)

    assert [e.index for e in ds.episodes] == [0, 2, 3]
    assert ds.warnings == [
        "1 episode index(es) appear more than once in this dataset's own metadata, so "
        "their frames were excluded (there's no way to tell which recording is the real "
        "one): [1]"
    ]


def test_duplicate_episode_index_v2_is_excluded_not_merged(make_dataset):
    root = make_dataset(clean_specs(3), "v2.1")
    jsonl = root / "meta" / "episodes.jsonl"
    lines = [json.loads(line) for line in jsonl.read_text().splitlines()]
    lines.append(lines[1])  # a second episodes.jsonl entry for episode_index 1
    jsonl.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

    ds = load_dataset(root)

    assert [e.index for e in ds.episodes] == [0, 2]
    assert ds.warnings == [
        "1 episode index(es) appear more than once in this dataset's own metadata, so "
        "their frames were excluded (there's no way to tell which recording is the real "
        "one): [1]"
    ]


def test_requesting_a_duplicate_episode_index_raises_a_specific_error(make_dataset):
    root = make_dataset(clean_specs(3), "v2.1")
    jsonl = root / "meta" / "episodes.jsonl"
    lines = [json.loads(line) for line in jsonl.read_text().splitlines()]
    lines.append(lines[1])
    jsonl.write_text("\n".join(json.dumps(line) for line in lines) + "\n")

    with pytest.raises(ValueError, match="appear more than once"):
        load_dataset(root, episodes=[1])


def test_hub_download_failure_raises_a_clean_error_not_a_raw_hub_exception(monkeypatch):
    """A mistyped repo id, a private/gated repo with no token, or an unreachable Hub all
    surface from huggingface_hub as some OSError subclass (e.g. RepositoryNotFoundError,
    GatedRepoError, or a plain connection error) with a long HTTP-flavored message and no
    demoqc context. Before this fix, nothing caught it, so `load_dataset` (and every CLI
    command built on it) let the raw exception propagate as an unhandled multi-frame
    traceback instead of the one-line error every other load failure already gets."""

    def fake_snapshot_download(*args, **kwargs):
        raise OSError("401 Client Error: Repository Not Found for url: https://...")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    with pytest.raises(FileNotFoundError, match="could not load 'someone/nonexistent'"):
        load_dataset("someone/nonexistent")


def test_malformed_info_json_names_the_file(make_dataset):
    """Found scoring a real Hub dataset (TrossenRoboticsCommunity/trossen_ai_stationary_
    handover_cube): its meta/info.json was missing a comma between two keys -- invalid
    JSON outright. json.loads on its own raised 'Expecting \\',\\' delimiter: line 4 column
    5', a bare parser error with no indication of which file, or even which dataset, it
    came from; a user hitting this had nothing to go debug or report with."""
    root = make_dataset(clean_specs(2))
    info_path = root / "meta" / "info.json"
    text = info_path.read_text()
    broken = text.replace('"codebase_version"', '"extra_field": 1\n    "codebase_version"', 1)
    assert broken != text
    info_path.write_text(broken)

    with pytest.raises(ValueError, match=r"info\.json: invalid JSON"):
        load_dataset(root)


def test_malformed_v2x_episodes_jsonl_names_the_file(make_dataset):
    root = make_dataset(clean_specs(2), "v2.1")
    jsonl_path = root / "meta" / "episodes.jsonl"
    lines = jsonl_path.read_text().splitlines()
    jsonl_path.write_text(lines[0][:-1] + "\n" + "\n".join(lines[1:]))

    with pytest.raises(ValueError, match=r"episodes\.jsonl: invalid JSON"):
        load_dataset(root)


def test_malformed_v2x_episodes_stats_jsonl_names_the_file(make_dataset):
    root = make_dataset(clean_specs(2), "v2.1")
    jsonl_path = root / "meta" / "episodes_stats.jsonl"
    lines = jsonl_path.read_text().splitlines()
    jsonl_path.write_text(lines[0][:-1] + "\n" + "\n".join(lines[1:]))

    with pytest.raises(ValueError, match=r"episodes_stats\.jsonl: invalid JSON"):
        load_dataset(root)


def test_malformed_v2x_tasks_jsonl_names_the_file(make_dataset):
    root = make_dataset(clean_specs(2), "v2.1")
    jsonl_path = root / "meta" / "tasks.jsonl"
    text = jsonl_path.read_text()
    assert text.rstrip().endswith("}")
    jsonl_path.write_text(text.rstrip()[:-1] + "\n")

    with pytest.raises(ValueError, match=r"tasks\.jsonl: invalid JSON"):
        load_dataset(root)


def test_corrupted_v3_episodes_parquet_names_the_file(make_dataset):
    """Found scoring a real Hub dataset (bangboomtata/humanoid-pick-cube): its
    meta/episodes/chunk-000/file-000.parquet starts with the correct Parquet magic bytes
    but is missing the trailing footer magic (confirmed directly: the file's own last 4
    bytes aren't 'PAR1'), so the file is genuinely truncated as stored, not a bug in how
    this loader reads it -- but pyarrow's own error for this
    ('ArrowInvalid: Could not open Parquet input source \\'<Buffer>\\': ...') names neither
    the file nor the dataset. It happens to already be caught as a ValueError (ArrowInvalid
    is one) and printed as a one-line 'demoqc: ...' error rather than a raw traceback, but
    with none of the context every other load error already names."""
    root = make_dataset(clean_specs(2))
    parquet_path = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    data = bytearray(parquet_path.read_bytes())
    assert bytes(data[-4:]) == b"PAR1"
    data[-4:] = b"\x00\x00\x00\x00"
    parquet_path.write_bytes(data)

    with pytest.raises(ValueError, match=r"file-000\.parquet: invalid Parquet file"):
        load_dataset(root)


def test_corrupted_tasks_parquet_names_the_file(make_dataset):
    root = make_dataset(clean_specs(2))
    parquet_path = root / "meta" / "tasks.parquet"
    data = bytearray(parquet_path.read_bytes())
    assert bytes(data[-4:]) == b"PAR1"
    data[-4:] = b"\x00\x00\x00\x00"
    parquet_path.write_bytes(data)

    with pytest.raises(ValueError, match=r"tasks\.parquet: invalid Parquet file"):
        load_dataset(root)
