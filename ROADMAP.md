# Roadmap

The objective: the tool a LeRobot user runs before training. It should **score, trim,
flag and dedupe** teleoperation episodes, export a cleaned dataset, and integrate with the
Hugging Face Hub. Every item must solve a real problem in real community datasets.

Work top-down through **Next up**. Each item should ship in one focused session
(implementation, tests and docs). Split big items into slices that are useful on their own.

## Next up

- [x] **Fix `_dataset_wide_start_frame_glitch`'s suppression leaving a residual "abrupt
      action jump" when the artifact is a same-dim reversal spanning step-index 0 and 1,
      not a one-sided jump at step-index 0 alone.** Found scanning real Hub datasets
      beyond the existing validation set (`list_datasets(filter="LeRobot",
      search="warehouse"/"wheelchair"/"mobile base"/...)`, scoring ~15 with `demoqc score
      --max-episodes 15`): `unitreerobotics/G1_WBT_Inspire_Push_Wheelchair` (a wheeled-base
      humanoid) carried a `smoothness` "1 abrupt action jump(s)" flag on 8/15 episodes
      (mean score 94.1). Direct inspection found `base_command.vx` sits in its ordinary
      <3 range for the whole episode except for exactly one frame near the very start (raw
      frame 1), where it spikes to -78..-112 and reverts to normal by raw frame 2 -- the
      same "recorder/controller hasn't settled in the first couple of samples" artifact
      `_dataset_wide_start_frame_glitch` already exists to suppress, just shaped as a
      reversal instead of a one-sided jump. The existing fix clears `big[0, :]` (the
      frame-0-to-1 step) unconditionally once enough episodes show a big step there, which
      is exactly this reversal's first half -- but its second half (the frame-1-to-2 step
      back to normal, equally big and opposite-signed) is a *separate* step the clearing
      never touches, and with its reversal partner now gone, the spike/reversal detection
      downstream no longer pairs them up: the second half survives as a brand-new, residual
      "abrupt action jump" instead of being consumed as a spike (or suppressed outright,
      like the first half). Fixed by detecting, before clearing `big[0, :]`, any dim whose
      step-index 0 and step-index 1 already form a same-dim, opposite-signed reversal, and
      clearing step-index 1 too for those dims specifically -- every other dim (a lone jump
      at step-index 0 with no reversal, the original shape this suppression was built for)
      is unaffected. New
      `tests/test_checks.py::test_smoothness_ignores_a_start_frame_glitch_that_reverts_by_frame_2`
      (the existing `_redundant_pose_start_glitch_dataset` shape, but the injected glitch
      lands on raw frame 1 instead of frame 0 and reverts on its own by raw frame 2) fails
      without this change (confirmed via `git stash` on just `src/demoqc/checks.py`: 15/19
      episodes carry a residual jump) and passes with it; a genuine jump well after the
      episode has settled is still caught. Validated on the real dataset: `demoqc score
      unitreerobotics/G1_WBT_Inspire_Push_Wheelchair --max-episodes 15` went from mean 94.1
      (`smoothness` x9) to mean 96.7 (`smoothness` x2 -- confirmed directly these are
      genuine, unrelated mid-episode jumps on episodes 0 and 6, nowhere near frame 0/1).
      Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20`:
      byte-identical scores and flags before/after this change on every one (97.0 / 94.6 /
      89.3 / 99.9 / 95.9), confirming this is a no-op whenever a dataset carries no such
      start-of-episode reversal. `pytest -m network` passes.
      Follow-up: none known -- every other dataset scanned this session
      (`TrossenRoboticsCommunity/aloha_static_peg_insertion` -- not a LeRobot dataset,
      correctly rejected; `lerobot/unitreeh1_warehouse` -- genuine sensor glitches, correctly
      flagged; `garySue/pouring`, `cortx-labs/bimanual-surface-wiping`,
      `dragon-95/so100_sorting`, `pranavsaroha/bimanual_laundry_so101`,
      `hacks101/pick-a-bolts-300`, `thomas0829/bimanual-so101-stacking-blocks`) scored
      cleanly with only ordinary idle/smoothness/gripper_chatter flags.

- [x] **Exclude a dim whose step is big somewhere in the final few seconds of nearly every
      episode, the mirror image of the existing start-of-episode transient exclusion.**
      Found scanning real Hub datasets beyond the existing validation set
      (`list_datasets(filter="LeRobot", search="VR teleop"/"quest"/"webxr"/...)`, scoring
      ~20 with `demoqc score --max-episodes 15`): `etince11e/bi_arx5_quest_webxr_test` (a
      bimanual arm teleoperated via a VR/WebXR headset, with a 6D continuous-rotation
      `*_tcp.r1`..`r6` action representation per end-effector) carried an "abrupt action
      jump(s)" `smoothness` flag on all 15/15 loaded episodes (mean score 88.4). Direct
      inspection found the biggest step of literally every episode lands within 0.6-3.1s of
      that episode's own last frame -- a different absolute frame index each time since
      episode lengths vary (753-1125 frames across the 15 loaded), consistent with the
      end-effector's commanded pose snapping back toward a near-upright orientation the
      instant the VR controller is released, still inside the recorded episode, not an
      individual demo's own jerky ending. The existing `_dataset_wide_start_transient_dims`
      fix for the equivalent *start*-of-episode pattern doesn't generalize here two ways:
      it anchors to a fixed small frame count (a scripted controller's reset-and-snap takes
      the same few control steps regardless of episode length), which this variable-length
      ending doesn't fit, and it requires one specific dim to recur -- but here the glitch
      scattered across a different, inconsistent subset of the six rotation dims each time
      (confirmed directly: `right_tcp.r2`/`r4`/`r6` on one episode, `left_tcp.r4`/`r5` on
      another), the same "different dim each time" shape `_dataset_wide_start_frame_glitch`
      already handles for the start, just not anchored to a time window at the end. Fixed
      by adding `_dataset_wide_end_frame_glitch` (mirrors `_dataset_wide_start_frame_glitch`
      but checks a `end_frame_glitch_tail_s`-second time window ending at the episode's own
      last timestamp, instead of step-index 0 only) and `_suppress_end_frame_glitch` (clears
      every dim's big-step flag in that same tail window once the dataset-wide pattern is
      confirmed). New
      `tests/test_checks.py::test_smoothness_ignores_an_end_frame_glitch_that_lands_on_a_different_dim_each_time`
      (four dims, three of them redundant restatements of the same motion, with a
      same-direction 2-frame ramp landing on a rotating one of the three about 2s before
      each of 20 episodes' own last frame, episode lengths varying 300-395 frames so a
      fixed-frame-count window couldn't catch all of them) fails without this change
      (confirmed via `git stash` on just `src/demoqc/checks.py`: every episode gets 1
      "abrupt action jump(s)") and passes with it; a genuine, unrelated jump well before the
      tail window is still caught. New
      `tests/test_checks.py::test_smoothness_keeps_an_inconsistent_end_jump_flagged` (only
      20% of episodes have the end jump, well under `end_frame_glitch_min_frac`) confirms a
      real teleop dataset where a recording genuinely ends mid-motion on just some episodes
      still flags those. Validated on the real dataset: `demoqc score
      etince11e/bi_arx5_quest_webxr_test --max-episodes 15` went from mean 88.4
      (`smoothness` x15, the false positive, every episode below 100) to mean 93.4
      (`smoothness` x1 -- confirmed directly this is a genuine, unrelated jump roughly 20-24s
      before episode 10's own end, nowhere near its tail window). Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20`: byte-identical
      scores and flags before/after this change on every one (97.0 / 94.6 / 89.3 / 99.9 /
      95.9), confirming this is a no-op whenever a dataset carries no such end-of-recording
      glitch. `pytest -m network` passes.
      Follow-up: none known -- the Hub was reachable this session; no other VR/quest/webxr
      teleop dataset scanned showed the same pattern (most score cleanly either way).

- [x] **Scope `check_relative`'s "unusually short/long" `length` comparison by task, the
      same way its LDLJ comparison already is.** This is the follow-up noted on the LDLJ
      per-task fix below: "the `length` check ... compares the same way, dataset-wide
      regardless of task, and could have the same systematic-bias failure mode on a
      multi-task dataset whose tasks have different typical durations; no real false
      positive found there yet (deferred rather than guessed at)." Found scanning real
      Hub datasets beyond the existing validation set (`list_datasets(filter="LeRobot",
      search="multi-task"/"multitask"/"household"/...)`, scoring ~10 with `demoqc score
      --max-episodes 15`): `villekuosmanen/move_objects_multitask` (140 episodes, 58
      distinct tasks of wildly different complexity, from "slide the coffee cup to the
      right" to "pick up the large pot with both hands and place it on the shelf behind
      you") had its one 3-episode "pick up the large pot..." task's longest episode
      (32.0s of active time) flagged "unusually long" (z=4.4) purely because the other
      57 tasks are much quicker "pick up X and place it inside the cardboard box" demos
      that pull the whole-dataset median down to 13.7s. Direct inspection confirmed this
      episode is the longest of only 3 peers doing a task that's genuinely, consistently
      slower (peers: 24.16s, 20.52s, 32.0s) -- not a worse recording, the same
      "comparing across tasks produces a systematic bias, not per-episode noise" failure
      mode already fixed for the LDLJ comparison and `_dataset_wide_shared_value_prefix_
      frames`. Fixed by grouping `results` by `EpisodeResult.task` before computing the
      active-duration median/z for the `length` check too, mirroring the LDLJ grouping
      immediately below it in `check_relative`; a task group smaller than the new
      `min_length_peers` (5, matching the pre-existing overall `len(results) < 5` gate)
      gets no `active_z` and no flag at all, the same "too few peers to know what's
      normal" fallback. New `tests/test_checks.py::test_length_outlier_scoped_per_task`
      (a 26-episode "quick task" with one real abort, a 6-episode "slow task" cluster
      with one genuinely longer episode, and a 3-episode "tiny task" too small to judge)
      fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py`: every one of the 5 ordinary "slow task" episodes gets
      "unusually long" at z=21.3 against the "quick task" majority) and passes with it --
      the genuine abort and the genuine overrun are still caught, and the too-small
      "tiny task" group gets no flag rather than a wrong one. Validated on the real
      dataset: `demoqc score villekuosmanen/move_objects_multitask` (full 140 episodes)
      went from mean 98.1 (`length` x1, the false positive) to mean 98.0 (`length` x3 --
      confirmed directly these are genuine within-task outliers: episode 113 at 17.0s vs
      its "laser pointer" task peers' 9.3-11.4s, episode 127 at 10.2s vs its "USB drive"
      task peers' 13.2-14.7s, episode 139 at 19.2s vs its "tape roll" task peers' mostly
      8-12s -- real aborted/overrun demos the old dataset-wide comparison was masking,
      not just a false-positive removal). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) at
      `--max-episodes 20`: byte-identical scores and flags before/after this change on
      every one (97.0 / 94.6 / 89.3 / 99.9 / 95.9, no `length` flags on any of them
      either way), confirming this is a no-op whenever a dataset carries no per-episode
      task string (the common case, where every episode falls into the single `None`
      group exactly as before). `pytest -m network` passes.
      Follow-up: none known -- every other multi-task dataset scanned this session
      (beyond the one above: `lerobot/aloha_mobile_cabinet`/`_chair`/`_shrimp`,
      `lerobot/unitreeh1_rearrange_objects`/`_warehouse`/`_two_robot_greeting`,
      `unitreerobotics/G1_Dex3_BlockStacking_Dataset`/`_CameraPackaging_Dataset`) either
      has no per-episode task string or scored cleanly with no `length` flag either way.

- [x] **Scope `check_smoothness`'s "jerkier than peers" (LDLJ) peer comparison by task,
      instead of across the whole dataset.** Found scanning real Hub datasets beyond the
      existing validation set (`list_datasets(filter="LeRobot", search="kitchen"/"dual
      arm"/"assembly"/...)`, scoring ~15 with `demoqc score --max-episodes 15`):
      `villekuosmanen/kitchen_interactions` (a bimanual arx5, 17 different kitchen tasks)
      carried a `smoothness` "much jerkier than peers" flag on 4/15 episodes (z=-3.1 to
      -3.6, mean score 95.8). Direct inspection found every flagged episode belongs to the
      same task ("Pick up the plastic microwave lid from the shelf, then place it on the
      counter next to you"), a single-arm pick-and-place, while the rest of the loaded
      episodes belong to a different, multi-step bimanual task ("First open the recycling
      bin's lid, then pick <item> and place it inside the bin before closing the lid").
      Recomputing each flagged episode's own raw LDLJ confirmed it's no worse than its own
      4 task-mates' (all within ~1.5 nats of each other); the flag only appears because
      `check_relative` computed one dataset-wide median/MAD from all 15 loaded episodes
      regardless of task, and the microwave-lid task's simpler, shorter, single-arm motion
      is systematically (not individually) jerkier than the recycling-bin task's -- the
      exact same "comparing across tasks produces a systematic bias, not per-episode noise"
      failure mode `_dataset_wide_shared_value_prefix_frames` already guards against for a
      different part of this check. Fixed by grouping `results` by `EpisodeResult.task`
      before computing the LDLJ median/MAD and applying `min_ldlj_peers`/`min_ldlj_diff`,
      so each task's own peer group gets its own baseline (one `None` group, i.e. the whole
      dataset, for a dataset with no per-episode task string -- a no-op for the common
      case). A task group with fewer than `min_ldlj_peers` episodes gets no `ldlj_z` and no
      flag at all, the same "too few peers to know what's normal" fallback already used for
      the single-group case. New
      `tests/test_checks.py::test_smoothness_jerkier_than_peers_scoped_per_task` (two
      synthetic tasks: a 20-episode tight cluster plus one genuinely, drastically jerkier
      episode of the same task, and a 9-episode tight cluster of a different, inherently
      jerkier motion) fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py`: every one of the second task's 9 episodes gets "much jerkier
      than peers", z=-10.3 to -11.9) and passes with it -- the genuinely jerkier episode is
      still caught, and the smaller task (9 < `min_ldlj_peers`) gets no flag rather than a
      wrong one. Validated on the real dataset: `demoqc score villekuosmanen/
      kitchen_interactions --max-episodes 15` went from mean 95.8 (`smoothness` x4) to mean
      99.4 (0 `smoothness` flags); re-ran at `--max-episodes 20/25/30/40` (all previously
      false-positive, per the real dataset's 17-task mix of group sizes) and all now score
      99.3-99.8 with 0 `smoothness` flags; the full 50-episode run was already 0 flags
      before this fix (the false positive needs a `--max-episodes` slice landing on an
      unbalanced subset of tasks, a documented, real workflow for large datasets). Re-ran
      the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20`: unchanged
      scores and flags on every one (none of their episodes carry a per-episode task
      string, so each falls into the single `None` group, identical to the old behavior).
      `pytest -m network` passes.
      Follow-up: the `length` check (`check_relative`'s "unusually long/short" active-
      duration z-score) compares the same way, dataset-wide regardless of task, and could
      have the same systematic-bias failure mode on a multi-task dataset whose tasks have
      different typical durations; no real false positive found there yet (deferred rather
      than guessed at).

- [x] **Name the file when a corrupted Parquet file crashes (opaquely) `demoqc score`/
      `dedupe`/`export`/`push-report`.** Found scanning real Hub datasets beyond the
      existing validation set (`list_datasets(filter="LeRobot", search="humanoid"/"drone"/
      "tactile"/"spacemouse"/...)`, scoring ~25 with `demoqc score --max-episodes 15`):
      `bangboomtata/humanoid-pick-cube` crashed with `demoqc: Could not open Parquet input
      source '<Buffer>': Parquet magic bytes not found in footer. Either the file is
      corrupted or this is not a parquet file.` -- a bare `pyarrow.lib.ArrowInvalid`
      message with no indication of which file, or even which dataset, it came from.
      Direct inspection (downloading the repo's files and comparing against
      `HfApi.dataset_info`'s reported size) confirmed the file is genuinely broken as
      stored on the Hub, not a download or path-resolution bug in this loader:
      `meta/episodes/chunk-000/file-000.parquet` is exactly the size the Hub reports
      (56588 bytes, so not truncated by `demoqc`'s own download), starts with the correct
      Parquet magic bytes (`PAR1`), but its own last 4 bytes aren't the trailing footer
      magic a valid Parquet file ends with -- someone's upload was itself cut short.
      `pyarrow.lib.ArrowInvalid` is already a `ValueError` subclass, so this didn't crash
      with a raw Python traceback -- `demoqc` already exits with a one-line `demoqc: ...`
      message and code 2 -- it just wasn't a *useful* one, unlike every other load error
      this tool already wraps with the file's own path (see the invalid-JSON entry below).
      Fixed by adding `dataset._read_parquet_schema`/`_read_parquet_table`, thin wrappers
      around `pq.read_schema`/`pq.read_table` that catch `pyarrow.ArrowException` and
      re-raise a `ValueError` naming the exact path, the same pattern `_read_json`/
      `_read_jsonl` already use for a malformed metadata file; every direct Parquet read
      in `dataset.py` (`_needed_data_filenames`, `_read_frames`, `_read_episode_meta`,
      `_read_tasks`) now goes through one of these two instead of calling `pyarrow`/
      `pandas` directly. New `tests/test_dataset.py::test_corrupted_v3_episodes_parquet_
      names_the_file` and `test_corrupted_tasks_parquet_names_the_file` (flip the last 4
      bytes of a real, freshly-written test dataset's own `meta/episodes/chunk-000/
      file-000.parquet`/`meta/tasks.parquet` from the valid footer magic to zero bytes,
      reproducing the real dataset's exact corruption) fail without this change (confirmed:
      the same bare, pathless `ArrowInvalid` message) and pass with it. Validated on the
      real dataset: `demoqc score bangboomtata/humanoid-pick-cube --max-episodes 15` now
      prints `demoqc: <path>/meta/episodes/chunk-000/file-000.parquet: invalid Parquet
      file (...)`, naming the exact file, instead of the bare pyarrow message (this is a
      genuinely broken upload, not a dataset `demoqc` can score either way -- the fix is
      entirely about the error message, not recovering any data). Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_
      simple`, `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) at
      `--max-episodes 20` and confirmed byte-identical scores before/after on
      `lerobot/svla_so101_pickplace` via `git stash` on just `src/demoqc/dataset.py` (mean
      97.0 both times), since every call site's successful-read behavior is unchanged --
      only the exception path gained the file's own context. `pytest -m network` passes.
      Follow-up: the same bare-`pyarrow`-error gap exists in `export.py`'s own direct
      `pq.read_table` calls (re-reading already-validated source files during export); no
      real dataset has shown a corrupted file surviving past the initial `load_dataset`
      call to reach one of those, so this is deferred rather than guessed at.

- [x] **Fix `check_staleness` flagging nearly every moving frame as a "stale read" when
      `observation.state` is a dataset-wide-constant placeholder.** Found scanning real
      Hub datasets beyond the existing validation set (`list_datasets(filter="LeRobot",
      search="franka"/"ur5"/"xarm"/...)`, scoring ~20 with `demoqc score --max-episodes 15`):
      `lerobot/cmu_franka_exploration_dataset` carried a `stale_state` flag on 89/199
      episodes (several down to score 70.0), alongside a warning this tool already prints
      ("observation.state never vary across any frame in this dataset ... an unpopulated
      placeholder"). Direct inspection confirmed the cause: `_stale_mask`'s bit-for-bit
      repeat test (`np.all(np.diff(state, axis=0) == 0, axis=1)`) trivially returns `True`
      for *every* transition when `state` never varies anywhere in the dataset, so
      `stale_frac` reduces to exactly the fraction of frames the action happens to be
      moving -- nothing to do with a sensor actually holding a stale value. This is the
      same "the data never carried this signal" case already handled for `check_idle`
      (`DatasetContext.build` NaNs out a constant *action* column's scale, so `check_idle`'s
      own fallback fires correctly and the warning explains why) -- just not yet guarded
      for a constant *state* column, since `check_staleness` reads `state` bit-for-bit
      instead of through a scale. Fixed by computing a new `DatasetContext.state_degenerate`
      (mirrors the same dataset-wide "every value identical" test `dataset.py`'s warning
      already runs, from the loaded episodes' concatenated `state` matrix) and returning
      early from `check_staleness` when it's set. New
      `tests/test_checks.py::test_stale_state_ignores_a_dataset_wide_degenerate_state`
      (a new `degenerate_state` flag on `tests/conftest.py`'s `EpisodeSpec`/`make_episode`
      makes `state` a fixed all-zero constant, independent of `action`, across every
      episode) fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py`: 6/12 episodes carry a spurious `stale_state` flag, e.g.
      "frozen on 88% of moving frames ... dataset baseline 46%") and passes with it.
      Validated on the real dataset: `demoqc score lerobot/cmu_franka_exploration_dataset`
      (full 199 episodes) went from mean 89.3 (`stale_state` x89) to mean 100.0 (0 flags,
      the two shortest episodes' only remaining flag is an ordinary `idle` one). Re-ran the
      full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20`:
      byte-identical scores and flags before/after this change on every one (confirmed via
      `git stash` on just `src/demoqc/checks.py`), since none of their `observation.state`
      columns are dataset-wide constant. `pytest -m network` passes.
      Follow-up: none known -- every other real dataset scanned this session (20 beyond the
      validation set, including several `unitreerobotics`/`Unitree_Z1_Dual` humanoids and
      `ishika/realworld_franka`, which has no action/state feature at all) scored cleanly
      with no crash and no other miscalibration found.

- [x] **Fix the loader crashing (and silently inflating frame counts) on a stray
      non-LeRobot `.parquet` file sitting under `data/`.** Found scanning real Hub datasets
      beyond the existing validation set (`list_datasets(filter="LeRobot", search="koch")`,
      scoring ~15 with `demoqc score`): `jackvial/koch_test` (declared `total_episodes: 2`,
      `total_frames: 1192` in `meta/info.json`) crashed `demoqc score` outright with
      `ValueError: cannot convert float NaN to integer`. Direct inspection of the repo's
      file list found a stray `data/train-00000-of-00001.parquet` at the repo root --
      alongside the real `data/chunk-000/episode_000000.parquet`/`episode_000001.parquet`
      -- left behind by an older upload/export, with its own unrelated schema: an
      `episode_index=2` never declared anywhere in `meta/episodes.jsonl`, and an all-NaN
      `task_index` column. `_read_frames` globbed every `*.parquet` under `data/` with no
      filtering (`(root / "data").rglob("*.parquet")`), so this file's 297 rows were
      concatenated in as if they were real episode data: confirmed by instrumenting the
      loader directly, episodes 0 and 1 came out with 885/890 rows each instead of the
      declared 596 (the stray file also carried duplicate rows for episode_index 0/1), and
      the phantom episode 2 crashed the per-episode task-index fallback once grouped,
      since `tasks.get(int(nan))` raises before the dict lookup even runs. Fixed by adding
      `_data_filename_pattern`, which derives a regex from `meta/info.json`'s own
      `data_path` template (e.g. `data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet`
      -> files named `file-<digits>.parquet`) and filters the globbed file list down to
      only files matching it -- falling back to the old, unfiltered behavior if `data_path`
      is missing or if *no* file matches (an unrecognised layout), so this never drops real
      data it can't positively identify. Skipped files are named in a new warning rather
      than silently dropped. New
      `tests/test_dataset.py::test_stray_data_file_is_skipped_not_loaded_as_an_episode`
      (a new `stray_data_file` flag on `tests/conftest.py`'s `write_dataset` writes a
      phantom-episode parquet file directly under `data/`, matching the real dataset's
      shape) fails without this change (`ValueError: cannot convert float NaN to integer`,
      confirmed via `git stash` on just `src/demoqc/dataset.py`) and passes with it,
      asserting the real two episodes load intact and a warning names the skipped file.
      Validated on the real dataset: `demoqc score jackvial/koch_test` now loads 2
      episodes, 1192 frames (matching `meta/info.json` exactly, previously crashed) with a
      warning naming `train-00000-of-00001.parquet` as skipped, mean score 92.9. Re-ran the
      full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20`: byte-identical
      scores and flags before/after this change on every one (confirmed via `git stash` on
      just `src/demoqc/dataset.py`), since every file in each of their `data/` directories
      already matches its own `data_path` convention. `pytest -m network` passes.
      Follow-up: none known -- every other real dataset scanned this session had a clean
      `data/` directory.

- [x] **Recover per-dim names for a literal `action`/`observation.state` feature from its own
      structured sub-features, when its own declared `names` are unusable.** Found scanning
      real Hub datasets beyond the existing validation set (`list_datasets(filter="LeRobot",
      search="mobile"/"base"/...)`, scoring ~10 with `demoqc score --max-episodes 15`):
      `lookas/astra_grab_floor_toys_base_cmd_pos` carried a `smoothness` "abrupt action
      jump(s)" flag on 14/15 episodes (mean score 79.7). Direct inspection found its literal
      `action` feature's own `names` are a bare per-dim index (`[0, 1, ..., 17]`) --
      `_flatten_feature_names` already treats that the same as no `names` at all, so
      `ds.action_names` came out `None` and every name-based check (`gripper_dims`, ...) saw
      an unnamed dim. The dim actually responsible (confirmed directly: its raw values sit
      in `[0, 0.055]`, a classic parallel-gripper width in meters, held constant ~98% of
      frames then ramping smoothly through its own range) is `action.gripper_r`, one of six
      named structured sub-features (`action.arm_l`, `action.gripper_l`, `action.arm_r`,
      `action.gripper_r`, `action.base`, `action.head`) the same `meta/info.json` declares
      and that, concatenated in its own order, reproduce the literal column's data exactly
      (confirmed byte-for-byte) -- the loader only ever looks at structured sub-features when
      the literal feature is *missing* (`_structured_subfeatures` was called from the `else`
      branch of `if col not in features`), so a dataset with an unusably-named literal
      feature and real structured names side by side got neither. With no usable name
      anywhere, `gripper_r` stayed in `smoothness` spike/jump detection like an ordinary
      joint, since gripper exclusion is name-based; its own coarse (~2% of frames change at
      all) but otherwise ordinary open/close ramp produced a tiny `step_p99` baseline,
      making every real step through it look "abrupt" by comparison. Fixed by collecting a
      literal column's own structured sub-feature keys whenever its declared `names` turn
      out unusable, and (once the data is loaded) a new `_match_structured_subfeatures_to_
      literal` that walks them in declared order, consuming one only once its own data is
      byte-for-byte equal to the *next* slice of the literal column -- needed because this
      dataset's structured sub-features total more width (32, with two redundant
      forward-kinematics-derived `action.eef_l`/`action.eef_r` pose groups sandwiched between
      `action.base` and `action.head`) than the literal column itself (18): the two extra
      groups are skipped rather than breaking a straight concatenation. New
      `tests/test_dataset.py::test_structured_subfeatures_recover_names_for_an_unnamed_
      literal_action_state` (literal action/state with bare-index names, plus
      part_a/part_b structured sub-features and a decoy `extra_pose` sandwiched between them
      that must be skipped) fails without this change (`ds.action_names` comes out `None`)
      and passes with it. Validated on the real dataset: `demoqc score
      lookas/astra_grab_floor_toys_base_cmd_pos` (full 50 episodes) went from mean 80.2
      (`smoothness` x50) to mean 90.8 (`smoothness` x48, the remainder now genuine small
      single-frame jumps on arm joint dims -- confirmed directly these are real, unrelated
      flags, not gripper). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) at
      `--max-episodes 20`: byte-identical scores and flags before/after on every one,
      confirming this is a no-op whenever a dataset's literal feature already has usable
      names (the common case). `pytest -m network` passes.
      Follow-up: none known -- every other real dataset scanned this session either had a
      literal feature with real names already, or (correctly) no literal feature at all.

- [x] **Fix `check_smoothness` flagging a Unitree G1's plainly-numbered `hand_cmd` dexterous-
      hand command as an abrupt action jump.** Found by scanning real Hub datasets beyond the
      existing validation set (`list_datasets(filter="LeRobot", search="g1")` plus a scan of
      `humanoid`/`bimanual`/`dex`/`wbt`/`whole_body` across LeRobot datasets, scoring ~20 with
      `demoqc score --max-episodes 15`): `unitreerobotics/G1_WBT_Inspire_Take_Plates_Into_Dishwasher`
      (a Unitree G1 with an Inspire dexterous hand) carried a `smoothness` "abrupt action
      jump(s)" flag on every one of its first 15 episodes (mean score 83.5), with up to 17
      jumps in a single episode. Direct inspection of the flagged dim/frame found most of
      them on a structured `hand_cmd` action sub-feature numbered plainly
      (`hand_cmd.hand_cmd_0`..`hand_cmd_11`, 12 dims for a 2-hand, 6-actuator-per-hand grip),
      with no "finger"/"fig6d"/per-finger-name word anywhere in the name -- `gripper_dims`
      matched none of the existing keywords (`gripper`/`trigger`/`squeeze`/`hand_joint`/
      `finger`/`fig6d`/`hand_thumb`/etc.), so these dims stayed in spike/jump detection like
      an ordinary continuous joint, even though each sits mostly still and snaps through its
      own range in 1-2 frames during a deliberate grasp, exactly the already-handled
      dexterous-hand pattern under a fourth naming convention. Fixed by adding `hand_cmd` to
      `_GRIPPER_NAME_KEYWORDS`. New
      `tests/test_checks.py::test_gripper_dims_matches_hand_cmd_names` and
      `::test_smoothness_ignores_hand_cmd_snap` (a synthetic `hand_cmd.hand_cmd_3` dim with
      the same steady-setpoint-then-snap shape as the other dexterous-hand tests) fail
      without this change and pass with it, still catching a genuine, unrelated jump on a
      normal joint dim. Validated on the real dataset: `demoqc score
      unitreerobotics/G1_WBT_Inspire_Take_Plates_Into_Dishwasher` (full 300 episodes) went
      from mean 80.5 (`smoothness` x302, 1 episode below 70) to mean 95.9 (`smoothness` x164,
      plus 3 new, genuine `gripper_chatter` flags now that these dims are recognized as a
      gripper for that check too -- confirmed directly these are real rapid toggles, not an
      artifact). The remaining 164 `smoothness` flags are on a separate, unnamed
      `robot_q_desired` action sub-feature (36 dims, no per-joint names at all) and are not
      understood well enough to fix with confidence this session -- left as a follow-up.
      Also found and fixed the same defect, at smaller scale, on
      `unitreerobotics/G1_WBT_Dex1_Put_Clothes_into_Washing_Machine` (a 2-dim `hand_cmd`
      sub-feature, one dim per hand): this one resolved itself once scored at the dataset's
      full 155 episodes rather than a 15-episode `--max-episodes` sample (the dim's own
      `step_p99` baseline already includes the snap once the sample is large enough), but the
      keyword fix makes `demoqc` correct at any sample size rather than by accident. Re-ran
      the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20`: byte-identical
      scores and flags before/after on every one, confirming this is a no-op on a dataset
      with no `hand_cmd`-named dim. `pytest -m network` passes.
      Follow-up: investigate `unitreerobotics/G1_WBT_Inspire_Take_Plates_Into_Dishwasher`'s
      remaining `robot_q_desired` flags (a 36-dim, unnamed whole-body joint vector) -- several
      episodes show the same dim jumping repeatedly across many frames each in a consistent
      direction before reversing, which may be a sustained-motion-bridging gap rather than a
      naming issue; needs more direct inspection of what physical joints those dim indices
      correspond to before changing any behavior.

- [x] **Fix `check_smoothness` flagging a single-frame, first-sample glitch at the start
      of nearly every episode as an "abrupt action jump," when it lands on a different
      action dim each time.** Found by scanning real Hub datasets beyond the existing
      validation set (`list_datasets(filter="LeRobot", search="g1 ...")` plus a scan of
      `pick`/`fold`/`insert`/`stack`/`pour`/`sort`/`wipe`/`drawer`/`block` across LeRobot
      datasets, scoring ~25 with `demoqc score --max-episodes 15`):
      `unitreerobotics/G1_WBT_Inspire_Sort_Fruit` (a bimanual whole-body-tracking humanoid
      whose 78-dim action space reports the same handful of physical joints a second and
      third time as forward-kinematics-derived end-effector/torso/camera poses in two
      reference frames) carried a `smoothness` "1 abrupt action jump(s)" flag on 10/15
      episodes (mean score 96.3), always at step-index 0, but on a different, essentially
      random subset of the redundant pose dims each time (confirmed directly: dims
      34/46/70 flagged on one episode, dims 37/47/61/71 on another, no two episodes
      sharing the same flagged set). Direct inspection found frame 0's own raw value is an
      outlier relative to the rest of that same episode -- e.g. one dim's frame-1 value
      clusters 0.13-0.21 across every episode of the dataset, while its frame-0 value
      ranges -0.10 to 0.49 -- consistent with the state estimator/forward-kinematics
      pipeline behind these derived poses not having converged yet at the very first
      logged sample. The existing `_dataset_wide_start_transient_dims` fix (same "scripted
      reset" signature, added for `lerobot/aloha_sim_insertion_scripted`) requires the
      *same* dim to recur across `start_transient_min_frac` (0.9) of episodes, so it never
      fires here: no individual dim is hit on more than 5/15 (33%) episodes even though
      virtually every episode shows this exact single-frame glitch somewhere. Fixed by
      adding `_dataset_wide_start_frame_glitch`: if at least `start_frame_glitch_min_frac`
      (0.5, deliberately lower than the per-dim test's 0.9, since no individual dim's own
      count would ever clear that bar for this defect) of episodes have a big step on
      *any* action dim at step-index 0 (not a window -- only the very first step, the one
      sample an unconverged estimator would specifically produce), that first step is
      suppressed dataset-wide for every dim, every episode. New
      `tests/test_checks.py::test_smoothness_ignores_a_start_frame_glitch_that_lands_on_a_different_dim_each_time`
      (3 redundant dims, the glitch rotating between them across 75% of episodes, well
      under the per-dim 0.9 bar for any one of them) fails without this change (confirmed:
      episode 1 wrongly flagged) and passes with it, still catching a genuine mid-episode
      jump on the one episode that has one. Validated on the real dataset: `demoqc score
      unitreerobotics/G1_WBT_Inspire_Sort_Fruit` (full 200 episodes) went from mean 96.5
      (`smoothness` x130, nearly all "abrupt action jump(s)" at step-index 0) to mean 99.7
      (`smoothness` x8, the remainder now at mid-episode frames 188-1173, 2 of them "much
      jerkier than peers" rather than a jump -- confirmed directly these are genuine,
      unrelated flags, not the start-frame artifact). Re-ran the full existing validation
      set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and six prior real smoothness/
      gripper_chatter validation datasets (`unitreerobotics/G1_Dex3_Pouring_Dataset`,
      `RoboCOIN/AI2_Alphabot_2_pick_stirring_rod`,
      `PraneethSomisetty1/bimanual-widowxai-handover-cube1`,
      `ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam`,
      `BitRobot/HIW-500-LeRobot`, `lerobot/aloha_sim_insertion_scripted`) at
      `--max-episodes 20`: byte-identical scores and flags before/after on every one,
      confirming this is a no-op whenever a dataset has no dataset-wide first-sample
      glitch scattered across several dims. `pytest -m network` passes.
      Follow-up: while scanning for this, also found
      `unitreerobotics/G1_Dex1_Insert_Electronic_Components` carries `smoothness` "abrupt
      action jump(s)" on 13/15 episodes (mean 90.3), but from a different cause: its
      lower-body/waist/torso-balance dims (a whole-body humanoid's stance, not the
      teleoperated arms) have tiny but real, continuous motion whose step size is itself
      physically tiny (confirmed: flagged steps are 0.003-0.005 rad, under a third of a
      degree) -- too small to look like a defect to a human, but not a clean dataset-wide
      outlier either of `_exclude_noise_dominated_dims`/`_exclude_scale_outlier_dims`'s
      robust z-score tests, since this dataset's ~30 redundant leg/waist/torso/camera-pose
      dims are themselves similarly small-scale and form too large a cluster for the
      z-score to see any one of them as an outlier (the same "large minority shifts the
      median" problem `_unused_side_dims` was built to fix for a frozen bimanual side, but
      here the cluster isn't frozen, just quasi-static balance noise, so that exact fix
      doesn't apply either). Needs a calibration dataset beyond this one humanoid to find
      the right general signal rather than hard-coding this robot's own dim names.

- [x] **Fix `check_gripper_chatter` flagging a bimanual gripper's own scripted
      end-of-episode release gesture, present in nearly every episode of a real dataset,
      as per-episode chatter.** Found by scanning real Hub datasets beyond the existing
      validation set (`list_datasets(filter="LeRobot", search="piper")`, then `demoqc
      score --max-episodes 10` on each): `murobotics/handumi-towel-piper-562-640` (a
      bimanual towel-folding task) carried a `gripper_chatter` flag on 137/562 episodes
      (mean score 96.9), all on `right_gripper`/`left_gripper` (dims 13/6). Direct
      inspection of the raw dim found every episode makes the same two-stage
      open-close-open-close gesture ("fold the second corner, then put it down and let
      go") a few seconds before the episode ends -- confirmed directly (every episode
      has >=1 hysteresis-debounced toggle edge within a few seconds of its own last
      frame) -- but only some episodes happen to have both sub-events land inside
      `check_gripper_chatter`'s 1.0s counting window, purely from per-episode timing
      variance in exactly when that gesture starts. `check_gripper_chatter` had no
      concept of "this exact toggle pattern recurs across (nearly) every episode of the
      dataset" -- the same distinguishing signal already used for a scripted/simulated
      policy's start-of-episode reset (`_dataset_wide_start_transient_dims`) and its
      shared leading value run (`_dataset_wide_shared_value_prefix_frames`), just never
      applied to gripper toggling or to the end of an episode. Fixed by adding
      `_dataset_wide_gripper_release_tail_dims`: for each `gripper_chatter_dims` member,
      if at least `gripper_chatter_tail_min_frac` (90%, min 5 qualifying episodes) of the
      dataset's episodes have 2+ toggle edges within the final `gripper_chatter_tail_s`
      (6.0s) of their own last frame, that trailing cluster is excluded from
      `check_gripper_chatter`'s sliding-window toggle count dataset-wide, not just for
      the episodes that happened to cross the threshold. New
      `tests/test_checks.py::test_gripper_chatter_ignores_a_shared_scripted_release_gesture_but_still_catches_real_chatter`
      (12 synthetic episodes sharing the same tail gesture, one with its own unrelated,
      non-recurring chatter burst) fails without this change (confirmed: the shared-tail
      episodes are wrongly flagged alongside the genuine one) and passes with it, still
      catching the one real, non-recurring burst. Validated on the real dataset: `demoqc
      score murobotics/handumi-towel-piper-562-640` (full 562 episodes) went from mean
      96.9 (`gripper_chatter` x137) to mean 99.8 (`gripper_chatter` x1 -- the one
      remaining episode, `ep 366`, also carries a genuine `idle` "operator paused" flag;
      see Follow-up). Re-ran the full existing validation set at `--max-episodes 20`
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and every
      prior real gripper_chatter validation dataset
      (`unitreerobotics/G1_Dex3_Pouring_Dataset`,
      `RoboCOIN/AI2_Alphabot_2_pick_stirring_rod`, `PraneethSomisetty1/bimanual-widowxai-
      handover-cube1`, `ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam`,
      `BitRobot/HIW-500-LeRobot`): all unchanged from their last documented scores/flags
      (modulo ordinary dataset drift already noted in prior entries), confirming genuine
      gripper_chatter (`BitRobot/HIW-500-LeRobot`'s 6 real flags) is still caught and
      this is a no-op whenever a dataset has no such recurring tail pattern. `pytest -m
      network` passes.
      Follow-up: `murobotics/handumi-towel-piper-562-640` also makes a second,
      similarly scripted-looking open-close-open-close gesture around the episode's
      *middle* third (a second fold-corner grasp), which this fix's purely
      last-frame-anchored window doesn't reliably cover -- `ep 366`'s remaining flag is
      this gesture landing just outside the 6.0s tail window after an unrelated
      mid-episode operator pause stretched the episode. Detecting "this toggle pattern
      recurs at roughly the same *fraction* of every episode" generally (not just
      anchored at the very end) would close this gap but needs more real multi-gesture
      datasets to calibrate against than this session found.

- [x] **Fix `check_gripper_chatter` flagging a dexterous hand's finger joint whose
      per-episode open/close span is itself dominated by ordinary sensor jitter, not a
      deliberate two-position snap.** Found by scanning real Hub datasets beyond the
      existing validation set (`list_datasets(filter="LeRobot", search="g1")`, then
      `demoqc score --max-episodes 15` on each): `unitreerobotics/G1_Dex3_Pouring_Dataset`
      (a bimanual dexterous-hand humanoid) carried a `gripper_chatter` flag on 4/15
      episodes, on its `kLeftHandMiddle0`/`kLeftHandIndex0` per-finger joints (matched via
      the existing `hand_middle`/`hand_index` keywords, CamelCase-normalised). Direct
      inspection of the raw values found these dims never move more than ~0.01-0.04 rad
      within any one episode -- continuous fine grip adjustment during a pouring task, not
      a two-position open/close snap -- while `check_gripper_chatter`'s hysteresis band
      (`gripper_hysteresis_frac`, 15% of the episode's own span) is derived from that same
      tiny span, so it ends up no wider than the dim's own ordinary frame-to-frame sensor
      noise: confirmed directly, the band/median-step ratio on the 4 flagged episodes is
      2.4-6.8, against 20+ on this same dataset's other, genuinely still-between-grasps
      frames and on every real gripper in the existing validation set and prior
      gripper_chatter fixes (`shylee/so100_cube`'s `main_gripper`, the numbered-joint
      OpenArm fixture, `unitreerobotics/G1_Dex1_Assembling_Motor`'s
      `left_gripper.gripper_pos`/`right_gripper.gripper_pos` -- every episode checked on
      all of them). The existing per-episode "barely moved" exclusion
      (`gripper_active_frac * ctx.action_scale[dim]`) doesn't catch this: it compares the
      episode's span against the dim's *dataset-wide* scale, and this dim's dataset-wide
      scale is itself small (it never does anything but make small adjustments anywhere in
      the dataset), so the comparison passes. Fixed by comparing the band directly against
      this episode's own median absolute frame-to-frame step for that dim
      (`gripper_chatter_band_noise_ratio`, 8x): a genuine two-position gripper holds
      steady near one setpoint for most of any episode regardless of how it's driven, so
      its median step is ~0 (an effectively infinite ratio) -- confirmed directly, every
      episode of every gripper dim in the validation set and prior fixes clears 20x, none
      falls under 20x -- while a dim making continuous small adjustments has a non-trivial
      median to compare against. Median (not e.g. the 90th percentile) is used
      deliberately: a brief real chatter burst is a small fraction of a typical episode's
      frames, so the median stays pinned at the steady-state noise floor even on an episode
      that actually has real chatter, where a percentile nearer the tail could be pulled up
      by the chatter itself. New
      `tests/test_checks.py::test_gripper_chatter_ignores_a_dexterous_finger_dominated_by_its_own_jitter`
      (a synthetic `hand_index0` dim making a small continuous oscillation, reproducing the
      real dataset's band/noise ratio) fails without this change (confirmed: 13 toggles,
      flagged) and passes with it. Validated on the real dataset: `demoqc score
      unitreerobotics/G1_Dex3_Pouring_Dataset --max-episodes 15` went from mean 98.0
      (`gripper_chatter` x4, `length` x1, `duplicate` x1) to 98.0 (`length` x1, `duplicate`
      x1 only) -- the genuine near-duplicate-episode and unusually-long-episode flags on
      this same dataset are unaffected, confirming this only removes the one artifact it
      targets. Re-ran `unitreerobotics/G1_Dex1_Assembling_Motor --max-episodes 20` (the
      dataset this file's own `camera` fix validated `gripper_chatter`/`smoothness` flags
      against): byte-identical to its current (post-dataset-drift) state, 0 `gripper_chatter`
      flags before and after -- this dataset's real gripper dims all clear the new ratio by
      20x+, confirmed directly. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and
      `RoboCOIN/AI2_Alphabot_2_pick_stirring_rod`/`PraneethSomisetty1/bimanual-widowxai-
      handover-cube1` (prior real gripper_chatter/numbered-joint-gripper validation
      datasets): byte-identical mean scores and flag counts before/after on all seven
      (97.0 / 94.6 / 89.3 / 99.9 / 95.9 / 98.5 / 90.0 -- small drift from the most recent
      prior Log entries on a few of these reflects the real Hub datasets themselves
      changing since, confirmed identical with this change stashed out too, not a
      regression), confirming this is a no-op whenever a dataset has no gripper/hand dim
      whose own episode-level span is dominated by its own jitter. `pytest -m network`
      passes.
      Follow-up: none known -- every gripper/hand dim across the validation set and prior
      fixes clears the new ratio by a wide margin (20x+), so there's currently no evidence
      this threshold needs to be any tighter or looser.

- [x] **Fix `_is_near_binary_numbered_joint_dim` merging a frozen (barely-moving) joint
      into `gripper_dims`, because a handful of distinct rounded values can come from a
      joint's own sensor/encoder noise around one resting position just as easily as
      from a real gripper's deliberate open/close snap.** Found by scanning real Hub
      datasets beyond the existing validation set (`list_datasets(filter="LeRobot",
      search="widowxai")`, then `demoqc score --max-episodes 20` on each -- the WidowX-AI
      bimanual family's gripper is itself named `left_carriage_joint.pos`/
      `right_left_carriage_joint.pos`, a naming gap not yet covered, but checking it on
      ~20 real WidowX-AI datasets turned up something else first):
      `PraneethSomisetty1/bimanual-widowxai-handover-cube1` and `-cube8` (2-episode
      recordings, every joint barely moving -- a test/dry-run upload, not a real
      demonstration) scored mean 76.5/67.5 with `gripper_chatter` x2 on both. Direct
      inspection (`ctx.gripper_dims`/`ctx.gripper_chatter_dims`, confirmed on
      `cube1`) found the flagged dim is `right_joint_5.pos` -- an ordinary wrist joint,
      not a gripper -- wrongly merged by the 2026-12-18
      `_numbered_joint_last_dim_candidates`/`_is_near_binary_numbered_joint_dim` fix:
      its whole-dataset range is only 0.0015 rad, which rounds (`np.round(..., 4)`) down
      to just 5 distinct values -- clearing `numbered_joint_gripper_max_unique` (8) for
      the wrong reason, since a joint that never moves at all produces exactly the same
      "few distinct values" signature as a gripper snapping between its open/closed
      setpoints. `check_gripper_chatter` then read that same sensor noise as the
      hysteresis-debounced open/close toggling it looks for. Confirmed this doesn't
      affect the fix's real target: `ethanCSL/openarm_pringles_lerobot_real_10_
      v01_to_sim_3cam`'s `RJ8.pos`/`LJ8.pos` gripper dims range 1.2-1.3 rad, three
      orders of magnitude more than the frozen joint, and `largrobotics/
      openarm_pick_place`'s gripper dims clear it the same way. Fixed by adding a
      `min_range` parameter to `_is_near_binary_numbered_joint_dim`: a candidate must
      also span at least `Config.numbered_joint_gripper_min_range` (0.1 rad, well below
      every confirmed real gripper's range and well above the frozen joint's) across the
      whole dataset, not just clear the distinct-value-count test. New
      `tests/test_checks.py::test_is_near_binary_numbered_joint_dim_rejects_a_frozen_joint`
      and `test_gripper_dims_rejects_a_frozen_numbered_joint_dim` (the existing
      numbered-joint-gripper fixture with its gripper candidate dim replaced by a tiled
      low-amplitude noise pattern matching the real `right_joint_5.pos` shape) both fail
      without this change (confirmed: `ctx.gripper_dims == [5]` instead of `[]`).
      Validated on the real datasets: `demoqc score PraneethSomisetty1/bimanual-
      widowxai-handover-cube1 --max-episodes 20` went from mean 76.5 (`gripper_chatter`
      x2) to 90.0 (`sync` x2 only, pre-existing and unrelated); `-cube8` went from mean
      67.5 (1/2 episodes below 70, `gripper_chatter` x2) to 87.5 (`sync` x2,
      `smoothness` x1, 0 below 70). Re-checked `ethanCSL/openarm_pringles_lerobot_
      real_10_v01_to_sim_3cam` and `largrobotics/openarm_pick_place`: both still score
      100.0/0 flags, confirming the real gripper detection this guards is untouched.
      Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `shylee/so100_cube`,
      `jccj/so100_block_in_cup`) at `--max-episodes 20` and `scripts/benchmark.py`'s
      curated list (`docs/benchmarks.md` regenerated, only the generation date changed):
      byte-identical scores and flags before/after, confirming this is a no-op whenever
      a dataset has no numbered-joint candidate this loose yet (`aaronsu11/so100_lego`
      wasn't re-checked this run). `pytest -m network` passes.
      Follow-up: the WidowX-AI family's actual gripper (`left_carriage_joint.pos`/
      `right_left_carriage_joint.pos`, found while investigating this) isn't matched by
      `_GRIPPER_NAME_KEYWORDS` or by the numbered-joint-sequence detector (it's a
      separately-named dim, not part of the `joint_0`..`joint_5` sequence) and moves
      continuously rather than snapping, so it was never confirmed to cause a visible
      false positive on any real, non-degenerate WidowX-AI dataset checked
      (`kaixiyao/*`, `yunshuang/*`, `robochad/*`, `young00000/*`, `rdteteam/*` -- no
      `smoothness`/`gripper_chatter` flags on its carriage-joint dims on any of them).
      Adding `carriage_joint`/`carriage` as a gripper keyword is a plausible follow-up
      if a real WidowX-AI dataset ever shows a defect this would catch, but there's no
      such dataset yet to validate it against.

- [x] **Fix `check_gripper_chatter` never looking at a numbered-joint-sequence gripper
      (e.g. `RJ8.pos`/`openarm_joint8`), so rapid open/close toggling on one goes
      completely undetected.** The deferred follow-up from the numbered-joint-gripper
      smoothness fix below: `DatasetContext.build` computed `gripper_chatter_dims =
      _gripper_chatter_dims(gripper_dims, action_names)` right after the name-matched
      `gripper_dims` list, *before* the block further down that confirms and merges in a
      numbered-joint-sequence gripper from the data itself (`RJ8.pos`/`LJ8.pos` and the
      other real OpenArm-family naming conventions found for that fix). `ctx.gripper_dims`
      ended up correct (`[5]` on a reproduction of the real dataset's shape, confirmed
      directly), but `ctx.gripper_chatter_dims` -- the list `check_gripper_chatter`
      actually iterates -- stayed `[]`, so the check returns on its first line regardless
      of how chattery that gripper's data is: a real false negative, not just a
      theoretical gap, on every one of the three real OpenArm-family datasets named in
      that fix if any of them ever has a chattery gripper. Confirmed directly before
      fixing: `DatasetContext.build(_numbered_joint_gripper_dataset(), Config())` gave
      `gripper_dims=[5]`, `gripper_chatter_dims=[]`; injecting real rapid toggling into
      that dataset's dim 5 and running `evaluate()` produced zero flags anywhere. Fixed by
      moving the `_gripper_chatter_dims` call to after the numbered-joint-sequence merge
      (the early-return branch with no action data computes it from the name-matched list
      alone, same as before, since there's no data there to confirm a numbered-joint
      candidate against anyway). New
      `tests/test_checks.py::test_gripper_chatter_dims_includes_numbered_joint_sequence_gripper`
      and `test_gripper_chatter_detected_on_numbered_joint_sequence_gripper` (injects
      rapid toggling into the existing `_numbered_joint_gripper_dataset` fixture's gripper
      dim and checks `evaluate()` flags only that episode) both fail without the fix
      (confirmed: `[] == [5]` and `'gripper_chatter' in set()`). Validated on real data:
      `ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam` and
      `largrobotics/openarm_pick_place` still score 100.0/0 flags (no gripper chatter in
      either, as expected -- this fix only makes the check *able* to fire on their
      gripper, it doesn't invent a defect that isn't there); `puppet-robotics/openarm-
      tile-flip` failed to load with a Parquet error unrelated to this change (retried,
      same error, likely an upstream file issue) so it could not be re-validated this run.
      `Syanyizhe/openarm_move` (no numbered-joint gripper at all, its gripper is the
      separately-named `left_trigger.pos`/`right_trigger.pos`) is unaffected, same flags
      as before. Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `shylee/so100_cube`,
      `jccj/so100_block_in_cup`) at `--max-episodes 20`: scores and flags match the
      existing Log entries (none of these have a numbered-joint gripper, so this is a
      no-op for them, as expected); `aaronsu11/so100_lego` hit the Hub's anonymous rate
      limit this run and wasn't re-checked. `pytest -m network` passes.
      Follow-up: none known -- `ctx.gripper_dims` and `ctx.gripper_chatter_dims` are now
      built from the same final, fully-merged gripper dim list everywhere.

- [x] **Fix `check_smoothness` flagging a numbered-joint-sequence robot's gripper
      actuator as an abrupt action jump, invisible to `_GRIPPER_NAME_KEYWORDS` because
      its name carries no gripper-related word at all.** Found by scanning real Hub
      datasets beyond the existing validation set (`list_datasets(search="openarm",
      filter="LeRobot")`, then `demoqc score --max-episodes 20` on each, after finding
      no unchecked item under "Next up"): `ethanCSL/openarm_pringles_lerobot_real_10_
      v01_to_sim_3cam` (a bimanual OpenArm, a real open-source 7-DOF-arm-plus-gripper
      platform) scored mean 92.8 with `smoothness` x20 -- every single loaded episode
      (20/20) flagged "abrupt action jump(s)". Per-dim inspection of the flagged
      frames found the cause: its action dims are named `RJ1.pos`..`RJ8.pos`/
      `LJ1.pos`..`LJ8.pos` (a per-side sequential joint index, no word like
      "gripper"/"trigger"/"finger" anywhere), and `RJ8.pos`/`LJ8.pos` -- the 8th and
      last joint per side -- are the gripper actuators: confirmed directly, each
      holds at one of only 3-4 distinct values across the whole dataset (4721
      frames) and snaps between them in a single frame during a grasp/release,
      exactly the already-handled near-binary-actuator pattern
      `_exclude_gripper_dims` exists for, just under a naming convention
      `_GRIPPER_NAME_KEYWORDS` never covers. Confirmed this isn't a one-off: scanning
      further real OpenArm-family datasets by different uploaders found
      `puppet-robotics/openarm-tile-flip` using `openarm_joint1`..`openarm_joint8`
      and `largrobotics/openarm_pick_place` using `left_motor_1.pos`..
      `left_motor_8.pos`/`right_motor_1.pos`..`right_motor_8.pos` -- three
      independent naming conventions for the identical underlying robot/defect, none
      matched by any existing keyword, confirming this needed a general fix rather
      than one more keyword. Also confirmed via real data that the same shape of fix
      *without* a data check would be unsafe: `Syanyizhe/openarm_move`'s own
      `left_joint_1.pos`..`left_joint_7.pos`/`right_joint_1.pos`..
      `right_joint_7.pos` sequence has no gripper in it at all (its gripper is a
      separately, literally named `left_trigger.pos`/`right_trigger.pos`, already
      matched) -- `left_joint_7.pos`/`right_joint_7.pos` are ordinary, continuously-
      driven wrist joints that must not be excluded from jump detection, and
      `gtgando/openarm_cube_pickplace_v4`'s `joint_1.pos`..`joint_7.pos` plus a
      separately, literally named `gripper.pos` has the same shape. Fixed by adding
      `checks._numbered_joint_last_dim_candidates` (`DatasetContext.build`, called
      right after `allA` is available): finds every action dim name matching
      `<prefix><joint|motor|j><number>` (covering all three conventions found above),
      groups dims sharing the same prefix+token ignoring the number, and for every
      group whose numbers form a *complete, contiguous* run of at least
      `Config.numbered_joint_group_min_size` (5) members, proposes the
      highest-numbered member as a gripper candidate -- name alone only narrows the
      search, same as every other group-detection fix in this file (quaternion/
      rotation-vector/half-quaternion groups); `checks._is_near_binary_numbered_
      joint_dim` then confirms (or rejects) each candidate from the data itself: only
      a dim taking more than one but at most `Config.numbered_joint_gripper_max_
      unique` (8) distinct (rounded) values across the whole dataset is trusted as a
      real gripper and merged into `gripper_dims`, so an ordinary last joint in a
      numbered sequence (hundreds to thousands of distinct values, confirmed on both
      `Syanyizhe/openarm_move` and `gtgando/openarm_cube_pickplace_v4` directly) is
      correctly left alone. New
      `tests/test_checks.py::test_numbered_joint_last_dim_candidates_matches_real_openarm_naming_conventions`
      (all three real naming conventions found above),
      `test_numbered_joint_last_dim_candidates_requires_a_full_contiguous_sequence`,
      `test_is_near_binary_numbered_joint_dim_rejects_a_continuous_joint`,
      `test_gripper_dims_matches_numbered_joint_sequence_gripper`,
      `test_smoothness_ignores_numbered_joint_sequence_gripper_snap` (a new
      `_numbered_joint_gripper_dataset` fixture: five continuous joint dims plus an
      `RJ6.pos`-named gripper dim taking only two exact, repeated setpoints -- no
      per-frame sensor jitter, matching the real dataset's *commanded* action stream
      rather than `_gripper_snap_dataset`'s own gripper dim, whose deliberate jitter
      would otherwise defeat the new distinct-value-count test) and
      `test_gripper_dims_rejects_a_numbered_joint_sequence_with_no_binary_actuator`
      (the same fixture with its gripper dim's data replaced by a continuously-moving
      signal) all fail without this change (confirmed: the import of the two new
      private functions fails outright, and with them stubbed back in locally, the
      snap episodes assert `1 == 0` on `jumps`, reproducing the real false positive
      exactly). Validated on the real dataset: `demoqc score ethanCSL/openarm_
      pringles_lerobot_real_10_v01_to_sim_3cam --max-episodes 20` went from mean 92.8
      (`smoothness` x20) to 100.0 (0 flags). Confirmed no regression on the two real
      datasets that must NOT be affected: `demoqc score Syanyizhe/openarm_move
      --max-episodes 20` keeps its (unrelated, pre-existing) `idle`/`video_sync`
      flags with `ctx.gripper_dims` still resolving to only `left_trigger.pos`/
      `right_trigger.pos` (confirmed directly), and `gtgando/openarm_cube_
      pickplace_v4` is unaffected the same way. Re-ran the full existing validation
      set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry on all five
      (97.1 / 92.9 / 92.2 / 99.8 / 95.8), plus `scripts/benchmark.py`'s curated list
      (`docs/benchmarks.md` regenerated, only the generation date changed),
      confirming this is a no-op whenever a dataset has no numbered-joint-sequence
      gripper dim. Also ran `pytest -m network`: all network tests pass.
      Follow-up: this only extends `ctx.gripper_dims` (spike/jump detection and the
      LDLJ trajectory), not `ctx.gripper_chatter_dims` -- `check_gripper_chatter`
      doesn't yet look for a numbered-joint-sequence gripper, so rapid open/close
      toggling on one wouldn't be caught by that check; no real dataset with that
      specific defect has been found yet, so this is deferred rather than guessed at.

- [x] **Fix `check_smoothness` flagging a commanded-velocity action dim's legitimate
      instant start/stop as an "abrupt action jump".** Found by scanning real Hub datasets
      beyond the existing validation set (`list_datasets(filter="LeRobot",
      sort="downloads")`, then `demoqc score --max-episodes 20` on each):
      `BitRobot/HIW-500-LeRobot` (a Unitree G1 humanoid teleoperated via a VR controller,
      already in the validation set for the 2026-11-12 `trigger`/`squeeze` gripper-name
      fix) still scored mean 74.2 with 7/20 episodes below 70 after that fix, almost
      entirely `smoothness` flags. Direct inspection of the flagged dim/frame
      (`np.diff` per dim, counted directly) found its `pivot_vx`/`pivot_vy`/`pivot_vyaw`
      action dims -- the wheeled base's commanded planar velocity, driven by the
      operator's teleop joystick -- dominating: `pivot_vx` alone caused up to 70 "abrupt
      action jump(s)" in a single ~137s episode, 19/20 episodes carrying at least one.
      The dim sits at exactly 0 for most of an episode and steps directly to and from a
      nonzero commanded speed in a single frame whenever the operator taps the drive
      controls -- legitimate, instantaneous teleop behaviour for a *velocity* (stop
      instantly, start instantly), unlike the same single-frame change on a
      position/pose dim, which is exactly what `smoothness`'s percentile-based "this step
      is an outlier" test is tuned to catch. No existing exclusion covered it: the dim
      isn't name-matched by any `_GRIPPER_NAME_KEYWORDS` entry, and its own `step_p99`
      (0.370, confirmed directly) sits well within the dataset's other 19 dims' own
      spread (0.13-1.87), so neither `_exclude_noise_dominated_dims` nor
      `_exclude_scale_outlier_dims` touches it either -- it looks like an ordinary,
      moderately-active dim in aggregate, and only its *per-episode* step pattern (many
      single-frame 0-to-commanded-speed edges within one demo) produces the false
      "jump" count. Fixed by adding `_is_velocity_command_dim` (matches the terse
      `*_v<axis>` convention, e.g. `pivot_vx`/`pivot_vyaw`, and the spelled-out
      `*vel*`/`*velocity*` convention, e.g. `base_vel_x_m_s`/`base_vel_angular_z_rad_s`,
      named in the 2026-12-10 literal-duplicate-dim fix on `RoboCOIN/
      Galbot_G1_load_floor_trash_3`) and a new `ctx.velocity_dims`, excluded from
      spike/jump detection (`_exclude_velocity_dims`) and the "jerkier than peers" LDLJ
      trajectory the same way `ctx.gripper_dims` already is. New
      `tests/test_checks.py::test_velocity_dims_matches_commanded_rate_names` and
      `test_smoothness_ignores_velocity_command_step` (five normal joint dims plus a
      `pivot_vx`-named dim that steps once from noisy-zero to a sustained nonzero speed,
      calibrated so its own `step_p99`/scale land within the same order of magnitude as
      the other dims' -- otherwise an *unrelated* existing exclusion masks the bug for the
      wrong reason) fail without this change (confirmed: every clean episode gets 1 false
      "jump", reproducing the real false positive's shape) and pass with it, while a
      genuine, unrelated jump on a normal joint dim is still caught. Validated on the real
      dataset: `demoqc score BitRobot/HIW-500-LeRobot --max-episodes 20` went from mean
      74.2 (`smoothness` x23, 7/20 below 70) to mean 90.4 (`smoothness` x7, 2/20 below 70)
      -- the remaining `smoothness` flags are on `pivot_roll`/`pivot_pitch`/`pivot_yaw`
      (continuously-varying orientation feedback, not a command) and look like genuine
      jerkiness, confirmed unchanged by this fix. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry on all five
      (97.1 / 92.9 / 92.2 / 99.8 / 95.8), confirming this is a no-op whenever a dataset has
      no commanded-velocity-named action dim. Also ran `pytest -m network`: all network
      tests pass.
      Follow-up: `pivot_roll`/`pivot_pitch`/`pivot_yaw` on the same dataset still carry
      real-looking `smoothness` jumps (28 on episode 7 alone) -- these are continuously
      varying (not command-like, duty cycle 80-95% nonzero, confirmed directly), so they
      don't fit this fix or any existing gimbal-lock/rotation-vector exclusion; whether
      they're genuine operator jerkiness or another as-yet-unidentified representation
      artifact on this dataset's wheeled-pivot base needs more real-dataset evidence
      before acting on it.

- [x] **Fix `check_smoothness`'s "jerkier than peers" (LDLJ) comparison counting a gripper
      dim's deliberate open/close snap as jerk.** Found on the existing validation set
      itself, not just a dataset beyond it: `demoqc score shylee/so100_cube` flagged 8/200
      episodes "much jerkier than peers" (smoothness z=-3.0 to -4.4), all already counted in
      this file's long-standing benchmark baseline. The jump/spike half of `check_smoothness`
      already excludes gripper dims by name (`_exclude_gripper_dims`, found and fixed for
      `allenai/MolmoAct2-BimanualYAM-Dataset` and others -- see the "What it checks" row in
      README), since a gripper's near-instantaneous full-range snap during a grasp/release
      would otherwise look like an abrupt jump on every ordinary grasp. The LDLJ trajectory
      computed right below it (`seg = corrected_action[start:end] / ctx.action_scale`,
      filtered only to `np.isfinite(ctx.action_scale)`) was never given the same exclusion, so
      a gripper's snap -- a near-delta third derivative, dwarfing any continuous joint's jerk
      by orders of magnitude -- dominates the whole episode's jerk integral: an episode whose
      gripper simply closes-opens-closes once more than its peers do (same arm motion, same
      smoothness) comes out "drastically jerkier" for a reason that has nothing to do with how
      smoothly the arm moved. Confirmed directly on `shylee/so100_cube`: recomputing each of
      the 8 flagged episodes' LDLJ with the `main_gripper` dim excluded drops every one below
      the z=-3.0 threshold (z=-0.58 to -2.62), while the arm dims (`main_shoulder_pan`..
      `main_wrist_roll`) are untouched. Fixed by excluding `ctx.gripper_dims` from the LDLJ
      segment the same way `_exclude_gripper_dims` already excludes them from `step_p99`. New
      `tests/test_checks.py::test_smoothness_jerkier_than_peers_excludes_gripper_regrips` (one
      joint dim plus a gripper dim; 16 peer episodes each grasp once, one episode's arm motion
      is exactly as smooth as its peers' but its gripper grasps twice, one episode has a
      genuine single-frame glitch pair on the joint dim itself) fails without this change
      (confirmed: the regrip episode gets "much jerkier than peers (smoothness z=-9346.8)",
      an exact reproduction of the real false positive's shape) and passes with it (z=-1.69,
      not flagged; the genuinely jerky joint-dim episode is still caught, z=-632.8). Re-ran
      the full validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`, `shylee/so100_cube`,
      `jccj/so100_block_in_cup`) via `scripts/benchmark.py`: the three without a gripper-driven
      false positive are unchanged (97.1/92.9/92.2); `shylee/so100_cube` moves 99.2 -> 99.8
      mean (smoothness flags 8 -> 0) and `jccj/so100_block_in_cup` moves 95.2 -> 95.8 mean
      (smoothness flags 2 -> 0, confirming the same bug there too) -- `docs/benchmarks.md`
      regenerated to match. Also ran `pytest -m network`: all network tests pass.
      Follow-up: the same "every finite-scale dim, no gripper exclusion" pattern could affect
      a future dataset-wide trajectory comparison added to `check_relative` or elsewhere; any
      new check that reads `ctx.action_scale`'s finite mask directly (rather than
      `ctx.step_p99`, which already has every exclusion baked in) should consider whether
      `ctx.gripper_dims` needs excluding too.

- [x] **Fix `demoqc dedupe`'s near-duplicate comparison treating a wrapped-angle action dim's
      raw values as discontinuous, instead of unwrapping it the way `check_smoothness`
      already does.** Found auditing the existing eef_rot_euler wrap-crossing fix
      (`_angular_diff`/`ctx.angular_dims`, see this file's 2026-11-16 Log entry) for other
      checks that read raw action trajectories: `find_duplicates`'s near-duplicate distance
      resamples each episode's raw, un-corrected action trajectory to a fixed length
      (`_resample`, plain `np.interp`) and compares the result with L2 distance -- neither of
      which `check_smoothness`'s per-frame circular diff protects, since that fix only ever
      touches frame-to-frame *steps*, not the raw *values* dedupe actually compares. A
      wrapped angle dim (e.g. `eef_rot_euler_z_rad`) jumps by ~2*pi on an ordinary frame
      crossing the wrap boundary during normal, smooth wrist rotation; two otherwise-identical
      demos of the same task whose motion happens to cross that boundary a few frames apart
      (ordinary timing jitter between takes) show a spurious near-2*pi divergence at every
      resampled point near the crossing -- large enough on its own to push a genuine
      near-duplicate pair's distance above the dataset's own adaptive threshold, a false
      negative that would let a wasted, duplicated demo train undetected. Fixed by adding
      `dedupe._unwrap_angular`, called on each episode's trimmed action segment (via the same
      `ctx.angular_dims` mask `check_smoothness` already computes) right before it's scaled
      and resampled: `np.unwrap` restores a continuous trajectory per episode, independent of
      every other dim and every episode whose wrapped dim never actually crosses the boundary.
      New `tests/test_dedupe.py::test_near_duplicate_detected_despite_wrapped_angle_dim` (two
      episodes with identical joint motion and an identical bounded angular sweep, one with
      the sweep's timing shifted by 4 frames so its wrap crossing lands elsewhere, plus 8
      distractor episodes with their own distinct joint motion and an *unshifted* angular
      sweep to establish a believable, angle-independent baseline) fails without this change
      (confirmed by disabling just the new `_unwrap_angular` call: the pair's distance of
      0.342 sits above the dataset's threshold of 0.193 and is missed entirely) and passes
      with it (distance drops to 0.064, correctly grouped, with no other episode pulled in).
      Validated on the real dataset this pattern was found on:
      `demoqc dedupe RoboCOIN/Agilex_Cobot_Magic_heat_burger --max-episodes 20` (whose
      `eef_rot_euler_x/z_rad` dims are the real wrapped angle this fix targets) still finds no
      duplicates -- this particular dataset has none to find -- but the underlying
      nearest-neighbor distances do shift as expected (up to 0.41, against a dataset median
      nearest-neighbor distance of ~8.9, confirmed by direct before/after comparison),
      confirming the fix is real, not a placebo, on real wrapped-angle data; it just doesn't
      flip any flag on this specific dataset, which has no actual duplicates. Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`, `shylee/so100_cube`,
      `jccj/so100_block_in_cup`) and got mean scores and flag counts matching this file's
      long-standing baseline for these five (97.1 / 92.9 / 92.2 / 99.2 / 95.2) on all five,
      confirming this is a no-op whenever a dataset has no wrapped-angle action dim, or has
      one but no two episodes whose wrap crossing lands close enough in resampled-trajectory
      space to matter. Also ran `pytest -m network`: all network tests pass.
      Follow-up: the same raw-value inconsistency could affect any future check that compares
      raw (not diffed) action values across frames or episodes without going through
      `_angular_diff`; of the checks that currently read raw `action`/`observation.state`
      directly, `check_integrity`'s NaN/Inf scan and `check_sync`'s cross-correlation are
      unaffected (integrity only checks finiteness; sync differentiates before comparing, same
      as smoothness).
- [x] **Fix a duplicate `action`/`observation.state` dim going undetected on a dataset with a
      literal (not structured) feature.** Found by scanning real Hub datasets beyond the
      existing validation set (`list_datasets(filter="LeRobot", sort="downloads")`, then
      `demoqc score --max-episodes 20` on each), while first re-checking the `mliu48/
      telearms-yam-cube-v5-realistic` follow-up noted below (resolved: its `duplicate` flags
      are genuine byte-identical exact-duplicate episodes -- re-run recordings or re-uploads,
      not a false positive -- so no fix was needed there). `RoboCOIN/Galbot_G1_load_floor_
      trash_3` (a wheeled-base humanoid, already in this file's "needs more evidence" follow-
      up list below with an unresolved `base_orient_quat_z`/`base_vel_angular_z_rad_s`
      same-scale coincidence) turned out to have the answer: direct per-frame inspection
      (`np.array_equal` over the whole dataset, not just the two flagged dims) found 3 pairs
      of exact byte-identical duplicate dims in its single flat `action`/`observation.state`
      feature -- `base_pos_x_m`/`base_vel_x_m_s`, `base_pos_y_m`/`base_vel_y_m_s`,
      `base_orient_quat_z`/`base_vel_angular_z_rad_s` -- confirmed across all 63,170 loaded
      frames of both columns, not a derivative relationship (position vs. its own velocity)
      as speculated, just a column duplicated verbatim under a second, mislabeled name. The
      2026-12-09 structured-sub-feature dedup fix (`_dedupe_structured_columns`, now renamed
      below) only ever ran on sub-features concatenated by `_concat_structured_columns` -- it
      never touched a literal feature's own `names` list, so this dataset's duplicates loaded
      completely unnoticed. This doesn't change `check_smoothness`'s own jump *count* on this
      dataset (its per-frame "is this frame big" reduction is an OR
      across dims, so a duplicated dim's flag collapses into the same frame as its original
      -- confirmed directly: mean score and flag counts are byte-identical before/after), but
      it does bias every check that *averages* across all dims toward the duplicated signal
      the same way the structured case did, and is confirmed to be a real, non-placebo change
      here: re-scoring before/after shows `sync_peak_corr` shifting on every one of the 20
      episodes (e.g. ep 0: 0.7351 -> 0.7494), `sync_lag_frames` flipping on ep 16 (-1.0 ->
      0.0), and `ldlj` shifting slightly on 3 episodes -- the duplicated base dims were
      pulling the per-dim cross-correlation and jerk calculations toward themselves. Fixed by
      generalizing `_dedupe_structured_columns` (renamed `_dedupe_duplicate_columns`, same
      byte-for-byte-duplicate-column logic) to also run directly on a literal `action`/
      `observation.state` feature's own stacked columns, immediately after `frames` is read,
      using the same warning format. New
      `tests/test_dataset.py::test_duplicate_literal_dim_is_dropped_with_a_warning` (a new
      `duplicate_literal_dim` flag on `tests/conftest.py`'s `write_dataset` appends a
      byte-identical `dup_joint_0` dim to both the literal `action` and `observation.state`
      arrays, reproducing the real dataset's shape) fails without this change (confirmed via
      `git stash` on just `src/demoqc/dataset.py` -- asserts `ds.action_names`/`state_names`
      have 6 entries each and gets 7, the duplicate dim appended rather than dropped).
      Validated on the real dataset: `demoqc score RoboCOIN/Galbot_G1_load_floor_trash_3
      --max-episodes 20` now prints the two warnings naming all 3 dropped dims for both
      `action` and `observation.state`; mean score and flag counts are unchanged (93.8,
      `smoothness` x11) for the OR-reduction reason above, while `sync`/`ldlj` metrics move as
      described, confirming a real (not placebo) fix. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 / 92.2
      / 99.2 / 95.2), confirming this is a no-op whenever a dataset's literal action/state
      feature has no duplicate dims. Also ran `pytest -m network`: all network tests pass.
      Follow-up: the original `base_orient_quat_z`/`base_vel_angular_z_rad_s` "needs more
      evidence" note is now resolved as a true duplicate-dim case, not a derivative/independent
      pair; the earlier `torso_joint`/`head_joint` and leg-joint follow-ups on other Unitree/
      Galbot datasets in this file remain open and unrelated.
- [x] **Fix the structured `action`/`observation.state` reconstruction double-counting a dim
      declared under two different dotted sub-feature groups.** Found by scanning real Hub
      datasets beyond the existing validation set (`list_datasets(filter="LeRobot",
      sort="downloads")`, then `demoqc score --max-episodes 20` on each):
      `unitreerobotics/G1_Dex1_Arrange_Surgical_Kits` and seven more `unitreerobotics/
      G1_Dex1_*`/`G1_WBT_*` humanoid datasets have no literal `action`/`observation.state`
      feature at all, just ~90-100 dotted structured sub-features (the 2026-11-14
      reconstruction fix's target case) -- and two of those sub-feature groups,
      `action.lower_body` (hip/knee/ankle joints for both legs plus the waist, 15 dims) and
      the separate `action.left_leg`/`action.right_leg` (6 dims each), report the exact same
      12 physical leg joints twice (confirmed directly: `action.lower_body`'s
      `left_hip_pitch` and `action.left_leg`'s `hip_pitch` are byte-identical,
      `np.array_equal`, across the whole dataset; `action.pivot`/`action.base_command` turned
      out to duplicate each other too, though those happen to be unused, always-zero dims on
      this dataset). `_concat_structured_columns` (added by the 2026-11-14 fix) concatenates
      every numeric sub-feature in `meta/info.json`'s own order unconditionally, with no
      notion that two groups can describe the same physical signal -- so the reconstructed
      action array silently carried each duplicated leg joint twice. This doesn't double
      `check_smoothness`'s own jump *count* on this particular dataset (its per-frame "is
      this frame big" reduction is an OR across dims, so a duplicated dim's flag collapses
      into the same frame as its original -- confirmed directly: mean score and flag counts
      are byte-identical before/after on every `G1_Dex1`/`G1_WBT` dataset checked), but it
      does bias every check that *averages* across all action dims toward the duplicated
      legs: `check_idle`/`check_length`'s RMS speed (`_speed`) counts the same joint's
      contribution twice relative to every non-duplicated dim, and `dedupe`'s near-duplicate
      L2 distance over the full action trajectory gives the duplicated legs roughly double
      weight relative to the arms/grippers -- a real risk of a false near-duplicate flag on
      a dataset where only the (duplicated) legs happen to move similarly across episodes.
      Fixed by adding `dataset._dedupe_structured_columns`, called right after each
      structured column is concatenated: walks the reconstructed matrix left to right (the
      declared feature order) and drops any column that's an exact, byte-for-byte duplicate
      of an earlier one, keeping the first occurrence; `load_dataset` now builds
      `action_names`/`state_names` from the already-deduplicated names directly instead of
      recomputing them from the full (un-deduplicated) sub-feature list. A warning names
      each dropped dim and the one it duplicates, the same "say why" pattern as the existing
      structured-reconstruction and placeholder-feature warnings, instead of silently
      shrinking the action width with no explanation. New
      `tests/test_dataset.py::test_duplicate_structured_subfeature_dims_are_dropped_with_a_warning`
      (a new `duplicate_structured_dim` flag on `tests/conftest.py`'s `write_dataset` adds a
      third numeric sub-feature, `action.part_a_dup`, byte-identical to an existing
      `action.part_a` under different per-dim names, reproducing the real dataset's shape)
      fails without this change (confirmed via `git stash` on just `src/demoqc/dataset.py` --
      asserts `ds.action_names` has 6 entries and gets 9, the duplicate dims appended rather
      than dropped). Validated on the real dataset: `demoqc score
      unitreerobotics/G1_Dex1_Arrange_Surgical_Kits --max-episodes 20` now prints
      `demoqc: warning: action: 20 structured sub-feature dim(s) duplicate another dim's
      values and were dropped (...)` (and the matching `observation.state` warning) and
      loads with 20 fewer action dims (77 instead of 97); mean score and flag counts are
      unchanged (86.8, `smoothness` x19) for the reason explained above -- this is a
      correctness fix for the underlying signal (and for any future per-dim check that
      doesn't happen to OR-reduce across dims), not a false-positive fix for this specific
      dataset's smoothness flags. Also re-ran `unitreerobotics/G1_Dex1_Hang_Pants
      --max-episodes 20` (the one dataset in this family with a `duplicate` flag): its
      near-duplicate distance moved only slightly (0.739 -> 0.741) and the flag is unchanged,
      confirming this particular flag was never resting on the duplicated-dim bias. Re-ran
      the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores and
      flag counts to every prior Log entry (97.1 / 92.9 / 92.2 / 99.2 / 95.2), confirming
      this is a no-op whenever a dataset's structured sub-features don't duplicate each
      other. Also ran `pytest -m network`: all network tests pass.
      Follow-up (resolved 2026-12-10): `mliu48/telearms-yam-cube-v5-realistic` (found in the
      same Hub scan) scores mean 60.0 with `duplicate` x13/20 -- checked and confirmed genuine:
      its 7 duplicate groups are exact, byte-identical episodes (e.g. episodes 1/2, 4/5, 7/8,
      13/14, both members of each pair/trio identical throughout), consistent with re-run or
      re-uploaded recordings rather than a near-duplicate-detection false positive. No fix
      needed; see the new "Next up" entry above for what this same re-check did turn up on a
      different dataset.
- [x] **Fix `check_smoothness` flagging a scripted multi-phase policy's mid-episode phase
      transition as an abrupt action jump, with a per-episode release magnitude too
      variable to be caught by the existing magnitude-threshold start-transient check.**
      Found by scanning real Hub datasets beyond the existing validation set
      (`list_datasets(filter="LeRobot", sort="downloads")`, then `demoqc score
      --max-episodes 20` on each): `lerobot/metaworld_mt50` (a MuJoCo MetaWorld benchmark
      recorded from a scripted multi-phase policy) carried a `smoothness` "1 abrupt action
      jump(s)" flag on 6/20 episodes (mean score 96.0), on a dataset whose other checks
      looked clean. Per-frame inspection of the flagged episodes (all the same task, the
      first 20 episodes loaded) found the cause: every one of the 20 episodes has a
      byte-identical action trajectory on the end-effector `x`/`y` dims through step-index
      46 (not just a frozen hold -- the whole scripted reach-and-settle motion up to that
      point, confirmed directly frame by frame), then jumps to the task's actual
      (randomised) target at step-index 46/47 -- exactly the already-handled "scripted
      controller resets before snapping to the real target" signature
      (`_dataset_wide_start_transient_dims`, 2026-12-04), just released 19-47 frames into
      the episode instead of in the first few, and with a release *magnitude* that depends
      on the randomised target rather than being itself consistent across episodes. That
      second difference is why the existing, magnitude-threshold-based detector (requiring
      `min_frac` of episodes to have a *big* step at the same position) missed it: only
      6/20 episodes' release happened to be large enough to exceed `spike_factor *
      step_p99`, well short of the 90% floor, even though literally all 20 share the
      identical lead-in and release position -- the same "flagged only because of how a
      threshold happens to land" instability already guarded against elsewhere
      (`min_ldlj_diff`, `stale_state_baseline`), just not yet extended to this check. Fixed
      by adding `checks._dataset_wide_shared_value_prefix_frames` (called from
      `DatasetContext.build` alongside the existing start-transient check): per episode
      *task* group (grouped by each episode's own `Episode.task` string, falling back to
      one group for every episode on a dataset with no task labels -- true of most LeRobot
      datasets), finds each dim's leading run of frames whose raw action *value* (not
      step) stays within `Config.shared_value_prefix_tol` (0.1% of the dim's own scale) of
      every other qualifying episode in that group; `check_smoothness` then clears every
      big-step flag inside that shared run via the new
      `checks._suppress_shared_value_prefix`, regardless of how large any one episode's
      release happens to be, so the detector no longer depends on the release crossing a
      global magnitude threshold at all. Grouping by task (rather than comparing across
      the whole dataset, a first version of this fix) turned out to matter directly:
      MetaWorld MT50 has 50 distinct tasks, each with its own scripted trajectory, so
      comparing dataset-wide never finds a value shared by 90% of *all* loaded episodes
      once more than one task's episodes are mixed together -- confirmed directly via
      `git stash` on just the task-grouping lines: byte-identical mean score and flag count
      on a 200-episode (4-task) run with and without grouping, i.e. the dataset-wide
      version only ever helped on a single-task subset. New
      `tests/test_checks.py::test_smoothness_ignores_a_scripted_mid_episode_release_of_varying_magnitude`
      (20 clean episodes sharing an identical, dataset-wide value through frame 50, then
      released at a magnitude that's large enough to cross the spike threshold on only 6 of
      them -- the exact 30% fraction found on the real dataset -- plus one more episode
      with the same shared lead-in and a genuine, unrelated jump later in the episode) and
      `test_shared_value_prefix_is_scoped_per_task` (two task groups sharing a dim held at
      two *different* positions/durations, confirming neither group's comparison leaks into
      the other) both fail without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- the first asserts `1 == 0` on 6 of the 20 "clean" episodes'
      `jumps`, reproducing the real dataset's false positives exactly; the second asserts
      `1 == 0` on every episode of both task groups, since without per-task comparison
      neither group's shared value ever reaches the 90% dataset-wide floor). Validated on
      the real dataset: `demoqc score lerobot/metaworld_mt50 --max-episodes 20` went from
      mean 96.0 (`smoothness` x6) to 97.5 (0 `smoothness` flags; the remaining
      0.925-per-episode cost is an unrelated, genuine `duplicate` near-duplicate flag on 2
      episodes); re-ran at `--max-episodes 10/30/40/50` (all still inside the same single
      task, which has 50 episodes) and got 100.0 / 100.0 / 100.0 / 100.0 (previously 98.5 /
      98.3 / 98.6 / 98.7, each with a growing count of the same spurious flag). Confirmed
      the fix is genuinely about small/single-task subsets, not a no-op/placebo at scale:
      at `--max-episodes 200` (4 tasks x 50 episodes), mean score and flag counts are
      byte-identical before and after (92.3, `smoothness` x111) -- the dataset's own
      `step_p99`, computed over a more diverse 4-task population, is already high enough
      there that none of the single task's releases cross the magnitude threshold even
      without this fix, so there was nothing left for this fix to remove at that scale; the
      real, demonstrated instability is specifically the small-`--max-episodes`-subset
      case, the same category of bug as every prior "unstable depending on how many
      episodes happen to be loaded" fix in this file. Re-ran the full existing validation
      set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 /
      92.2 / 99.2 / 95.2), confirming this is a no-op whenever a dataset has no dim with a
      value shared across 90%+ of a task's episodes for a leading run of frames. Also ran
      `pytest -m network`: all network tests pass.
- [x] **Fix the "jerkier than peers" (`ldlj_z`) smoothness flag firing on too small a peer
      group to trust its own median/MAD, even with the existing `min_ldlj_diff` floor.**
      Found by running `demoqc score --max-episodes N` for several small `N` against a
      real Hub dataset beyond the existing validation set
      (`RoboCOIN/Galbot_G1_fold_clothes_1`, 20 episodes, found via
      `list_datasets(filter="LeRobot", sort="downloads")`): `--max-episodes 5` and `6`
      both flagged episode 0 "much jerkier than peers" (z=-4.6 and z=-3.1), while
      `--max-episodes 7` and up, and the full 20-episode dataset, score it 100.0 with no
      `smoothness` flags at all -- the exact "same episode, different score depending on
      how many happened to be loaded" instability the 2026-11-19 `min_ldlj_diff` fix
      (found on `EPITECH-LILLE/eval_training`) already targeted, just not fully closed by
      a fixed nat floor alone. Root cause: with only 4-5 other episodes in the peer group,
      their median/MAD can fit everything *but* the one episode being tested almost
      exactly (confirmed directly: episode 0's LDLJ sits ~1.2-1.4 nats below the other 4-5
      episodes' near-identical values at `--max-episodes 5`/`6`, clearing both `jerk_z`
      and `min_ldlj_diff`), while several more episodes turn out to share that same,
      ordinary LDLJ once 7+ are loaded, so the larger population's own MAD reflects it and
      the z-score falls well short of the threshold -- a problem of too little data to
      know what's normal, not an insufficiently strict floor. Fixed by adding
      `Config.min_ldlj_peers` (10, new in `Config`) and gating the whole `ldlj_z` branch of
      `check_relative` on `len(valid) >= cfg.min_ldlj_peers` instead of the old hard-coded
      `>= 5` -- below that, the check is skipped entirely (no flag and no `ldlj_z` metric
      at all), the same "silently skipped below 5" contract `check_relative` already has
      for the `length` check and for needing 5+ results to run at all, just raised to a
      count where a real dataset's own MAD has actually been observed to stabilize. New
      `tests/test_checks.py::test_smoothness_jerkier_than_peers_needs_enough_peers` builds
      a 6-episode synthetic dataset by hand (5 episodes a tight variation on the same
      reach motion, one moderately jerkier episode whose gap/z clear both existing
      thresholds under the old 5-peer minimum) and asserts no episode gets an `ldlj_z`
      metric or a `smoothness` flag, plus an 11-episode dataset (10-episode tight cluster
      plus one genuinely, drastically jerkier episode) asserting the real outlier is still
      caught once there are enough peers; the first assertion fails without this change
      (confirmed via `git stash` on just `src/demoqc/checks.py` -- episode 5 gets the
      exact real false positive, "much jerkier than peers (smoothness z=-32.3)").
      Validated on the real dataset: `demoqc score RoboCOIN/Galbot_G1_fold_clothes_1
      --max-episodes 5` (and `6`) now scores 100.0 with no flags, matching
      `--max-episodes 7`/`8`/`20`'s already-clean result instead of disagreeing with it.
      Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores
      and flag counts to every prior Log entry on all five (97.1 / 92.9 / 92.2 / 99.2 /
      95.2) -- `shylee/so100_cube`'s and `jccj/so100_block_in_cup`'s own real `ldlj_z`
      true positives are unaffected, since both have 50-200 episodes, well clear of the
      new 10-peer minimum. Also re-ran `EPITECH-LILLE/eval_training` at both
      `--max-episodes 20` and `40` (the dataset behind the original `min_ldlj_diff` fix)
      and got the same already-fixed mean scores as before (99.3 / 98.5), confirming this
      builds on that fix rather than reopening it. Also ran `pytest -m network`: all
      network tests pass.
- [x] **Fix `check_smoothness` flagging a scripted/simulated policy's identical episode-
      start settling motion as an abrupt action jump, on every episode of the dataset.**
      Found by scanning real Hub datasets beyond the existing validation set (`list_datasets
      (filter="LeRobot", sort="downloads")`, then `demoqc score --max-episodes 20` on each):
      `lerobot/aloha_sim_insertion_scripted` and `lerobot/aloha_sim_transfer_cube_scripted`
      (ALOHA bimanual sim tasks recorded from a scripted policy, not a human teleoperator)
      carried a `smoothness` "1 abrupt action jump(s)" flag on 15/15 episodes of each (mean
      91.4 and 95.0), on datasets whose other checks looked clean. Per-dim inspection of the
      flagged frames found the cause: every episode's `left_shoulder`/`right_shoulder` (and,
      one frame later, `left_wrist_angle`/`right_wrist_angle`) step through nearly the exact
      same sequence of values in the first 2-3 frames of literally every episode (confirmed
      directly: `left_shoulder`'s first three raw steps are -0.362, -0.481/-0.482,
      -0.272..-0.275 on all 15 episodes of `aloha_sim_insertion_scripted`) -- the scripted
      MuJoCo policy resets to the same fixed pose before every recording and snaps to the
      task's actual start pose in the first couple of frames, a property of the *scripted
      controller*, not of any individual demo. The matching "_human" (teleoperated) release
      of the same two tasks (`lerobot/aloha_sim_insertion_human`,
      `lerobot/aloha_sim_transfer_cube_human`) has no such pattern and scores a clean 100.0,
      confirming this is specific to a scripted/replayed episode's deterministic reset, not
      an inherent property of either task. `check_smoothness`'s per-dim percentile baseline
      has no notion of *where in the episode* a step falls, so an identical, deterministic
      start-of-episode transient looks exactly like a genuine jump on every single episode --
      the same "dataset-wide, not per-episode" signature behind every prior false-positive
      fix in this file, just triggered by a scripted recorder's reset instead of an unusual
      dim name or representation. Fixed by adding
      `checks._dataset_wide_start_transient_dims`, called from `DatasetContext.build` right
      after `step_p99` is finalized: a dim counts as a dataset-wide start transient only if
      its step is "big" (exceeds `spike_factor * step_p99`) somewhere in the first
      `start_transient_window_frames` (5) frames of at least `start_transient_min_frac` (0.9)
      of the dataset's episodes -- the one span every episode can be compared at regardless
      of its own length, since episode lengths otherwise differ by a few frames. Unlike the
      gripper/noise-dominated-dim exclusions, this doesn't exclude the dim outright: 
      `checks._suppress_start_transient` clears only the flagged frames inside that leading
      window, in `check_smoothness`, so a real jump on the same dim later in the episode (or
      an episode that genuinely starts mid-motion on just a few episodes of an otherwise
      normal dataset) is still caught. New
      `tests/test_checks.py::test_smoothness_ignores_a_dataset_wide_scripted_start_transient`
      (20 clean episodes with an identical, deterministic 2-frame start excess on one of two
      actively-moving dims, one more episode with the same start transient plus a genuine,
      unrelated jump later in the episode) and
      `test_smoothness_keeps_an_inconsistent_start_jump_flagged` (the same early jump on only
      half the episodes, well under `start_transient_min_frac`, so every episode that has it
      must still flag) both exercise the new code directly; the first fails without this
      change (confirmed via `git stash` on just `src/demoqc/checks.py` -- every "clean"
      episode asserts `1 == 0` on `jumps`, reproducing the real datasets' false positive
      exactly), the second locks in the "don't swallow a real one-off defect" safety net.
      Validated on the real datasets: `demoqc score lerobot/aloha_sim_insertion_scripted`
      went from mean 91.4 (`smoothness` x15, `idle` x15) to mean 96.5 (`idle` x15 only --
      genuine, real trimmable idle at the end of a successful insertion, correctly still
      flagged) over its full 50 episodes; `demoqc score
      lerobot/aloha_sim_transfer_cube_scripted` went from mean 95.0 (`smoothness` x15) to
      100.0 (0 flags). A third real dataset already in the validation set,
      `lerobot/aloha_static_battery` (human teleoperated, 49 episodes), also improved as a
      side effect: its 46/49-episode `smoothness` flag (tracked since the 2026-11-16
      sustained-ramp fix, never resolved because this dataset's `meta/info.json` has no
      per-dim feature names at all -- just `motor_0`..`motor_13` -- so no name-based gripper
      exclusion could ever reach it) turned out, on inspection, to be entirely this same
      episode-start settling signature on one dim (confirmed directly: every one of its 49
      episodes' flagged frames falls within the first 5 steps, and the dim's own range for
      any single episode is tiny, ~0.016, consistent with a gripper actuator settling into
      its grip right as teleop recording starts, not real task motion); `demoqc score
      lerobot/aloha_static_battery` went from mean 95.0 (`smoothness` x46, `sync` x1) to 99.7
      (`sync` x1 only). Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`, `shylee/so100_cube`,
      `jccj/so100_block_in_cup`) and every other real dataset from the smoothness-fix series
      (`zekaiwang/trex_dataset`, `BitRobot/HIW-500-LeRobot`,
      `allenai/MolmoAct2-BimanualYAM-Dataset`, `lerobot/aloha_static_cups_open`,
      `RoboCOIN/Galbot_G1_load_floor_trash_3`, `RoboCOIN/AI2_Alphabot_2_insert_water_pipe`)
      via `git stash` before/after for an exact apples-to-apples diff, plus ~25 more
      datasets turned up by the Hub scan (`lerobot/FineART`, `lerobot/high_quality_folding`,
      `IPEC-COMMUNITY/furniture_bench_dataset_lerobot`, `lerobot/xarm_lift_medium`,
      `lerobot/xarm_push_medium`, `RoboCOIN/Galbot_G1_use_dryer`, and others): byte-identical
      mean scores and flag counts on every one of them, confirming this is a no-op whenever
      a dataset has no dim with a big step in the first 5 frames of 90%+ of its episodes.
      Also ran `pytest -m network`: all network tests pass.
- [x] **Fix `check_smoothness` flagging a dexterous hand's grasp snap as an abrupt action
      jump under three more naming conventions.** Found by running `demoqc score` against
      real Hub datasets beyond the existing validation set
      (`unitreerobotics/G1_WBT_Brainco_Pickup_Pillow` and `n1robotics/G1_Brainco_StackCups_Dataset`,
      both Unitree G1 humanoids with a BrainCo dexterous hand, found via
      `list_datasets(filter="LeRobot", sort="downloads")`): 19/20 episodes of each carried a
      spurious `smoothness` "abrupt action jump(s)" flag (mean 83.2 and 93.8, 1/20 below 70
      on the first). Per-dim inspection of every flagged frame found two more real-world
      per-finger naming conventions beyond the three `_GRIPPER_NAME_KEYWORDS` already
      covers (`hand_joint`, `hand_<finger>`, `trigger`/`squeeze`): `G1_WBT_Brainco_Pickup_Pillow`
      drives its hand via bare `hand_cmd.finger_0`..`finger_11` (no `hand_` prefix on the
      finger word itself) and a vendor-specific `left_fig6d`/`right_fig6d` 6-DOF hand-pose
      group (`thumb_oc`/`thumb_lat`/`index`/`middle`/`ring`/`little`, no `hand_` prefix on
      the group either); `n1robotics/G1_Brainco_StackCups_Dataset` uses the exact
      `hand_thumb`/`hand_index`/etc. convention already covered, but in CamelCase with no
      underscore at all (`kLeftHandThumb`, `kRightHandIndex`, ...), so the existing
      underscore-assuming keywords never matched it either way. Each dim sits at a steady
      setpoint almost the whole episode and snaps through its own range in 1-3 frames
      during a deliberate grasp/release, exactly the already-fixed gripper/dexterous-hand
      pattern, just invisible to the name match. Fixed by adding `"finger"` and `"fig6d"`
      to `_GRIPPER_NAME_KEYWORDS` (matching the `fig6d` group prefix directly, rather than
      its bare `index`/`middle`/`ring` suffixes, which are too generic to search for safely
      on their own), and by folding both the keyword and the dim name through a new
      `_fold_name_separators` helper (lowercase, underscores stripped) before comparing, so
      every existing underscore-separated keyword also matches the same words written in
      CamelCase. Confirmed safe: none of the nine keywords contains an underscore to begin
      with, and stripping underscores from the name side can only make an existing
      substring match more permissive about separator style, never introduce a match where
      the words themselves didn't already appear together. New
      `tests/test_checks.py::test_gripper_dims_matches_generic_finger_command_names`,
      `test_gripper_dims_matches_fig6d_hand_pose_names`,
      `test_gripper_dims_matches_camelcase_hand_finger_names` (direct `gripper_dims`
      assertions) and `test_smoothness_ignores_finger_command_snap`,
      `test_smoothness_ignores_fig6d_hand_pose_snap`,
      `test_smoothness_ignores_camelcase_hand_finger_snap` (full false-positive
      reproductions, reusing the existing `_gripper_snap_dataset` fixture with its gripper
      dim renamed) all fail without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- each `gripper_dims` test gets `[]` instead of `[4, 5]`, and
      each smoothness test asserts a snap episode's `jumps == 0` and gets `1` instead,
      reproducing the real datasets' false positives exactly). Validated on the real
      datasets: `demoqc score unitreerobotics/G1_WBT_Brainco_Pickup_Pillow --max-episodes 20`
      went from mean 83.2 (`smoothness` x22, 1/20 below 70) to mean 93.2 (`smoothness` x10,
      1/20 below 70) -- every remaining flag is on a real arm-joint or base-pose dim
      (confirmed by re-inspecting the flagged dims directly), none on a hand/finger dim;
      `demoqc score n1robotics/G1_Brainco_StackCups_Dataset --max-episodes 20` went from
      mean 93.8 (`smoothness` x19, same 19 episodes) to mean 94.5 (`smoothness` still x19,
      but with the hand-finger jump removed from each episode's count, leaving only the
      genuine arm-joint jump that rides alongside it in every one). Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and every other
      real dataset from the gripper/dexterous-hand-naming fix series (`BitRobot/HIW-500-LeRobot`,
      `allenai/MolmoAct2-BimanualYAM-Dataset`, `zekaiwang/trex_dataset --max-episodes 50`) and
      got byte-identical mean scores and flag counts to every prior Log entry on all eight
      (97.1 / 92.9 / 92.2 / 99.2 / 95.2 / 74.2 / 92.9 / 97.3), confirming this is a no-op
      whenever a dataset has no dim named with either new keyword and no CamelCase variant
      of an existing one. Also ran `pytest -m network`: all network tests pass.
- [x] **Fix `check_camera` flagging a camera that's never populated as a per-episode
      disconnection on every single episode.** Found by running `demoqc score` against a
      real Hub dataset beyond the existing validation set
      (`unitreerobotics/G1_Dex1_Assembling_Motor`, a Unitree G1 humanoid with dexterous
      hands, found via `list_datasets(filter="LeRobot", sort="downloads")`): all 20/20
      episodes carried a `camera` ERROR for `observation.images.wrist_left_ir`/
      `wrist_right_ir` (mean=0.000, std=0.000 -- bit-identical zero, not just near-black --
      on every episode) at the check's max 50-point penalty each time, tanking the mean
      score to 40.3 with all 20 episodes below 70, while the dataset's other four cameras
      (two head-stereo, two regular wrist) had ordinary, varying, non-zero means on every
      one of the same episodes. Root cause: `check_camera`'s "disconnected camera or lens
      cap?" framing assumes an independent, per-recording hardware failure, but the exact
      same two cameras being zero on literally every episode of the whole dataset -- with
      every other camera fine throughout -- is the signature of a sensor that was simply
      never populated for this recording setup (most likely an IR stream not wired up or
      not needed for this task), the same "dataset-wide placeholder, not an independent
      per-episode defect" pattern already guarded against for a frozen action/state feature
      and a noise-dominated action dim -- just not yet extended to a camera. Fixed by adding
      `checks._dead_dataset_wide_cameras`, called from `DatasetContext.build`: a camera
      counts as dataset-wide dead only when it has stats in at least 2 episodes and is dead
      (by the existing `camera_dark_mean_max`/`camera_dark_std_max` thresholds) in *all* of
      them; `check_camera` then excludes any such camera from its per-episode flagging via
      the new `ctx.dead_cameras`. If *every* camera in the dataset would qualify (the whole
      video pipeline failed, not one unused sensor), none are excluded, since that's a real,
      dataset-wide defect worth surfacing loudly rather than silencing entirely. New
      `tests/test_checks.py::test_camera_dead_in_every_episode_is_not_flagged` (a new
      `second_camera` flag on `tests/conftest.py`'s `write_dataset`, plus a new
      `EpisodeSpec.camera2_dead` field, add a second always-present camera so a test can
      make one camera dataset-wide dead while the other stays healthy) and
      `test_camera_dead_in_every_episode_still_flags_if_every_camera_is_dead` (both cameras
      dead dataset-wide) both run against v3.0 and v2.1; the first fails without this change
      (confirmed directly: asserts no episode carries a `camera` flag and gets one on every
      episode instead, reproducing the real dataset's false positive exactly), the second
      locks in the "don't silence everything" safety net. The existing
      `test_camera_dead` (one episode's camera dead, not dataset-wide) is unaffected, since
      that camera is fine in the other 11 episodes. Validated on the real dataset: `demoqc
      score unitreerobotics/G1_Dex1_Assembling_Motor --max-episodes 20` went from mean 40.3
      (20/20 episodes below 70, `camera` x20) to mean 90.3 (1/20 below 70, 0 `camera`
      flags) -- the real `gripper_chatter` x9 and `smoothness` x7 flags on the same episodes
      are unaffected, confirming this only removes the one flag that was never a real
      per-episode defect. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) via `git stash`
      before/after and got byte-identical mean scores and flag counts on all five (97.0 /
      94.6 / 89.3 / 99.9 / 95.3), confirming this is a no-op whenever a dataset has no
      camera that's dead in literally every episode. Also ran `pytest -m network`: all
      network tests pass.
- [x] **Fix `check_smoothness` flagging scattered noise on a whole unused bimanual side as
      abrupt action jumps.** Found by running `demoqc score` against real Hub datasets
      beyond the existing validation set (`RoboCOIN/AI2_Alphabot_2_package_fruit`,
      `RoboCOIN/AI2_Alphabot_2_stamp_document`, both found via `list_datasets(filter=
      "LeRobot", sort="downloads")`): both are single-arm tasks on this robot's dual-arm
      platform, and 10-14/20 episodes of each carried a `smoothness` "abrupt action jump"
      flag (mean 94.5 and 95.5) on datasets whose other checks looked clean. Per-dim
      inspection found the cause: the entire unused `left_arm_joint_1..7_rad`/
      `left_eef_pos_x/y/z_m`/`left_eef_rot_euler_x/y/z_rad` group -- 10 of ~30 action dims
      -- sits at a near-frozen setpoint for every episode of the whole dataset (dataset-wide
      robust `scale` under 4e-5, vs. 0.02-0.3 for the matching `right_*` dim actually driving
      the task), yet neither existing per-dim exclusion (`_exclude_noise_dominated_dims`,
      `_exclude_scale_outlier_dims`, both already shipped for a single barely-used torso/neck
      joint) caught it: that cluster is itself ~a third of the dataset's dims, and both
      tests' dataset-wide median/MAD shift toward it, capping every one of its members' own
      outlier z at 3.6-3.8 -- just under `smoothness_dim_outlier_z`'s 4.0 (confirmed directly:
      removing the single worst offender and recomputing still leaves the next-worst *below*
      threshold, unlike a true minority outlier). On `package_fruit` this same contamination
      also masked a second, smaller, real defect underneath: `torso_joint_1/2/3_rad` (the
      same `RoboCOIN/AI2_Alphabot_2_insert_water_pipe` pattern) landed at scale-outlier z
      near 0 instead of 4+, since the frozen left arm was pulling the dataset's median scale
      down toward its own near-zero range (confirmed: removing it from the population first
      correctly surfaces 2 of those 3 torso dims as outliers again). Fixed by adding
      `checks._unused_side_dims` (`DatasetContext.build`): pairs up each "left"/"right"-named
      action dim with its counterpart (matched by replacing "left" with "right" in the
      feature name) and returns the whole side only when *every* matched pair agrees, both
      in direction and by a decisive margin (`Config.unused_side_scale_ratio`, 100x) -- a
      real bimanual task, even a lopsided one, has no reason to move one arm two orders of
      magnitude less than the other on every joint and pose axis at once. Unlike the two
      existing tests, this doesn't need the frozen cluster to be a small minority of *all*
      dims, since it only compares matched pairs directly. Those dims are dropped from the
      live `step_p99` array *and* from the population the two existing tests build their own
      median/MAD from (a separate `scale_for_outliers` copy; `ctx.action_scale` itself stays
      intact for every other check that uses it), so a real but smaller defect elsewhere
      isn't masked by a whole frozen limb skewing the dataset's own median either. New
      `tests/test_checks.py::test_smoothness_ignores_an_unused_bimanual_side` builds a
      41-episode synthetic dataset by hand (7 normal, actively-moving "right_joint_i_rad"
      dims plus 7 matching "left_joint_i_rad" dims frozen for the whole dataset except for
      scattered sensor-noise blips, one more episode with a genuine jump on a driven dim)
      and asserts the whole frozen side's `step_p99` is excluded while the driven side is
      untouched, every blip episode stays silent, and the genuine-jump episode is still
      flagged; fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- the frozen side's `step_p99` comes back ~3.4-3.7, not NaN,
      reproducing the real datasets' false positive exactly). Validated on the real datasets:
      `demoqc score RoboCOIN/AI2_Alphabot_2_package_fruit --max-episodes 20` went from mean
      94.5 (`smoothness` x10) to 98.2 (`smoothness` x4, down to just the residual torso_1/3
      case below); `..._stamp_document --max-episodes 20` went from mean 95.5 (`smoothness`
      x9) to 100.0 (0 flags). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and every other
      real dataset from the smoothness-fix series (`zekaiwang/trex_dataset`,
      `RoboCOIN/AI2_Alphabot_2_insert_water_pipe` and `_insert_hose_into_hole`,
      `lerobot/aloha_static_cups_open`/`_battery`, both Agilex Cobot Magic datasets,
      `allenai/MolmoAct2-BimanualYAM-Dataset`, `BitRobot/HIW-500-LeRobot`,
      `RoboCOIN/Galbot_G1_load_floor_trash_3`, `RoboCOIN/Unitree_G1edu_u3_place_bread_1`,
      `EPITECH-LILLE/eval_training`) via `git stash` before/after for an exact apples-to-apples
      diff: byte-identical mean scores and flag counts on every one of them, confirming this
      is a no-op whenever a dataset has no "left"/"right"-named dim pair with a decisive,
      consistent scale gap.
      Follow-up: `package_fruit`'s `torso_joint_1/3_rad` dims remain a small residual (4
      episodes still carry a `smoothness` flag) -- their scale-outlier z against the
      corrected population is 3.4-3.7, still short of the 4.0 threshold (the other two torso
      dims, `torso_joint_2/4_rad`, are already caught). The same shape of residual was left
      open and later resolved for `insert_water_pipe`'s own torso/neck dims (see the
      2026-11-17/18 entries below); worth revisiting the same way if another real dataset
      makes the pattern clearer.
- [x] **Fix `demoqc score` crashing on a dataset whose parquet files mix `float32` and
      `float64` for the same column across episodes.** Found incidentally while validating
      an earlier run's fix on `RoboCOIN/Agilex_Cobot_Magic_place_towel_flat`: scoring the
      whole dataset (no `--episodes`/`--max-episodes`) crashed with
      `pyarrow.lib.ArrowTypeError: Unable to merge: Field action has incompatible types:
      list<element: double> vs list<element: float>` in `dataset.py`'s `_read_frames`
      (`pa.concat_tables`), while `--max-episodes 15` (that run's and the gimbal-lock fix's
      validation subset) loaded fine -- so only some of the dataset's parquet files
      actually had the mismatched dtype. Root cause: `_read_frames` called
      `pa.concat_tables(tables, promote_options="default")`; `"default"` only fills in
      missing fields with nulls and promotes null-typed arrays, it does not unify two
      tables that both have a real, differently-typed `action`/`observation.state` column
      (confirmed directly: a minimal `list<float32>` vs `list<float64>` table pair raises
      the exact same error under `"default"`). Fixed by switching to
      `promote_options="permissive"` (one-line change), which pyarrow's own docs describe
      as "the behavior of default plus types will be promoted to the common denominator
      that fits all the fields" -- confirmed directly that it resolves both the flat
      `list<float32>`/`list<float64>` case and the nested `fixed_size_list` variant, and
      leaves already-passing cases (same dtype everywhere, or a field missing from some
      files) unchanged, since it's a strict superset of `"default"`. New
      `tests/test_dataset.py::test_loads_dataset_with_mixed_dtype_across_data_files` (a new
      `mixed_dtype_files` flag on `tests/conftest.py`'s `write_dataset`/`make_dataset`
      writes a v3.0 dataset's first data file with `action`/`observation.state` as
      `float64` while the rest keep the usual `float32`) fails with the pre-fix code
      (confirmed via `git stash` on just `src/demoqc/dataset.py` -- raises the exact same
      `pyarrow.lib.ArrowTypeError` as the real dataset). Validated on the real dataset:
      `demoqc score RoboCOIN/Agilex_Cobot_Magic_place_towel_flat` (the full dataset, no
      episode cap -- previously an unhandled crash) now runs to completion: 962 episodes,
      mean 92.8, 0 below 70, `idle` x945 and `smoothness` x7, no crash. Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`) and got byte-identical mean scores to
      every prior Log entry (97.1 / 92.9), confirming this is a no-op whenever a dataset's
      parquet files already agree on dtype. Also ran `pytest -m network`: all network tests
      pass.
- [x] **Fix `demoqc score`/`dedupe` crashing on a dataset whose `meta/info.json` wraps its
      per-dim feature names in an extra outer list.** Found by running `demoqc score`
      against a real Hub dataset beyond the existing validation set
      (`flex-pi/self_repair_gripper_dagger`, a bimanual arm+gripper teleop dataset found
      via `list_datasets(filter="LeRobot", sort="downloads")`): `demoqc score
      flex-pi/self_repair_gripper_dagger --max-episodes 20` crashed outright with
      `AttributeError: 'list' object has no attribute 'lower'` in `DatasetContext.build`'s
      `gripper_dims` comprehension, before any check ran. Root cause: this dataset's
      `meta/info.json` stores `action`/`observation.state`'s `names` as the flat 32-entry
      per-dim list wrapped in one extra, redundant outer list (`[["left_pos_x", ...,
      "right_joint_5"]]`, confirmed directly via `hf_hub_download` + `json.load` on the raw
      file) -- a third shape beyond the flat list and the ALOHA-style
      `{"motors": [...]}` dict `_flatten_feature_names` already handles.
      `_flatten_feature_names`'s `isinstance(names, list): return names` branch returned
      this one-element list as-is, so every per-dim name consumer (`gripper_dims`,
      `_match_sync_dims`) iterated a single "dim" whose "name" was the whole 32-string
      list, crashing on the first `name.lower()` call. Fixed by only returning a list
      as-is when every element is already a string; otherwise (a list of lists, as here)
      it's flattened the same way a dict's values already are, instead of guessed at or
      passed through. New `tests/test_dataset.py::test_wrapped_feature_names_are_flattened`
      (`ds.action_names`/`state_names` come out flat) and
      `tests/test_checks.py::test_gripper_chatter_detected_with_wrapped_feature_names` (the
      full crash reproduction via `evaluate()`, reusing the existing `gripper_chatter_at`
      fixture), plus a new `wrapped_names` flag on `tests/conftest.py`'s `write_dataset`
      that writes the real `[[...]]` shape; both new tests fail with the pre-fix code
      (confirmed via `git stash` on just `src/demoqc/dataset.py` -- both raise the exact
      `AttributeError: 'list' object has no attribute 'lower'` from the real dataset).
      Validated on the real dataset: `demoqc score flex-pi/self_repair_gripper_dagger
      --max-episodes 20` now runs to completion (mean 99.8, `smoothness` x1, 20 episodes,
      3694 frames; previously an unhandled crash with no score at all). Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores and
      flag counts to every prior Log entry (97.1 / 92.9 / 92.2 / 99.2 / 95.2), confirming
      this is a no-op whenever `names` is already a flat list of strings.
- [x] **Fix `demoqc dedupe`/`score` flagging nearly every episode of a dataset with no
      `action`/`observation.state` feature as an exact duplicate.** Found by running
      `demoqc score` against a real Hub dataset beyond the existing validation set
      (`yaak-ai/L2D`, a car-driving dataset found via `list_datasets(filter="LeRobot",
      sort="downloads")`): 14/15 episodes carried a `duplicate` "exact duplicate of episode
      0" ERROR (mean score 53.3), on a dataset whose other checks were completely silent.
      Root cause: this dataset's `meta/info.json` has no literal `action` or
      `observation.state` feature at all -- it stores a mixed continuous/discrete action
      and a structured per-signal state under dotted per-key names instead
      (`action.continuous`, `action.discrete`, `observation.state.vehicle`,
      `observation.state.waypoints`, etc., a representation `dataset.py`'s loader doesn't
      read), so `Episode.action`/`Episode.state` loaded as `None` for every single episode
      (confirmed directly: `load_dataset(...).episodes[i].action is None` for all `i`).
      `dedupe._content_hash` hashes whichever of `(ep.action, ep.state)` isn't `None` and
      skips the rest, so every episode with both `None` produced the exact same
      (effectively empty) SHA-1 digest -- `find_duplicates` then grouped all of them as one
      "exact duplicate" set purely because none of them had anything to compare, not
      because any content actually matched. Fixed by excluding an episode with both
      `action` and `state` `None` from the exact-duplicate hash grouping entirely
      (`find_duplicates` in `src/demoqc/dedupe.py`), and by adding a `Dataset.warnings`
      entry in `dataset.py` (`load_dataset`) when `meta/info.json` has no literal
      `action`/`observation.state` feature, naming the problem instead of leaving every
      check silently empty with no explanation. New
      `tests/test_dedupe.py::test_episodes_with_no_action_or_state_are_not_exact_duplicates`
      and `tests/test_dataset.py::test_structured_action_state_names_load_as_missing_with_a_warning`
      (a new `omit_action_state` flag on `tests/conftest.py`'s `write_dataset` writes no
      `action`/`observation.state` columns or features at all, reproducing the real
      dataset's schema shape); both fail without this change (confirmed via `git stash` on
      `src/demoqc/dedupe.py`/`dataset.py` -- the dedupe test asserts `[DuplicateGroup(...)]
      == []` and gets a 5-episode exact group, the dataset test asserts `ds.warnings == []`
      instead of the new message, reproducing the real dataset's false positive and silent
      cause exactly). Validated on the real dataset: `demoqc score yaak-ai/L2D
      --max-episodes 15` went from mean 53.3 (14/15 episodes, `duplicate` x14, no
      explanation printed anywhere) to mean 100.0 (0 flags, plus a `demoqc: warning: no
      action or observation.state feature in meta/info.json; ...` line so the all-clean
      score isn't mistaken for "nothing to find" rather than "nothing was checked"). Re-ran
      the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores and
      flag counts to every prior Log entry (97.1 / 92.9 / 92.2 / 99.2 / 95.2), confirming
      this is a no-op whenever a dataset actually has `action`/`observation.state` data to
      hash.
      Follow-up (resolved 2026-11-14): `load_dataset` now reconstructs a flat `action`/
      `observation.state` array from a dataset's numeric dotted sub-features, so checks
      beyond `duplicate` get real signal too; see the Log entry.
- [x] **Fix `check_smoothness`/`check_gripper_chatter` not recognizing a VR-teleop
      controller's `trigger`/`squeeze` axis as the gripper-equivalent dim it is.** Found
      by running `demoqc score` against a real Hub dataset beyond the existing validation
      set (`BitRobot/HIW-500-LeRobot`, a Unitree G1 humanoid teleoperated via a VR
      controller, found via `list_datasets(filter="LeRobot", sort="downloads")`): 19/20
      episodes carried a `smoothness` "abrupt action jump(s)" flag (mean score 76.0, 2/20
      below 70), several with 20-140 "jumps". Per-dim inspection of the flagged frames
      found the cause: `right_trigger` (range 0..10) and `right_squeeze` (range 0..1) --
      the controller axes mapped to the hand's open/close command -- sit at a steady
      setpoint almost the whole episode and snap across their full range in 1-3 frames
      during a deliberate grasp/release, exactly the already-fixed literal-`*gripper*`-dim
      pattern (`_exclude_gripper_dims`/`check_gripper_chatter`), just under VR-controller
      naming instead of "gripper" -- so `gripper_dims`' `"gripper" in name.lower()` match
      never found them, and they were invisible to both the exclusion and to
      `gripper_chatter`'s own (correct) way of catching real anxious-squeeze toggling.
      Fixed by widening the name match to a shared `checks._GRIPPER_NAME_KEYWORDS =
      ("gripper", "trigger", "squeeze")` tuple, used everywhere `gripper_dims` is built.
      New `tests/test_checks.py::test_gripper_dims_matches_vr_controller_trigger_squeeze_names`
      (asserts `DatasetContext.build(...).gripper_dims` directly) and
      `test_smoothness_ignores_vr_controller_trigger_snap` (the full false-positive
      reproduction, reusing the existing `_gripper_snap_dataset` fixture with its last dim
      renamed to `"right_trigger"`) both fail without this change (confirmed via `git
      stash` on just `src/demoqc/checks.py` -- `gripper_dims == []` and every "clean"
      episode asserts `1 == 0` on `jumps`, reproducing the real dataset's false positives
      exactly). Validated on the real dataset: `demoqc score BitRobot/HIW-500-LeRobot
      --max-episodes 20` went from mean 76.0 (`smoothness` x27, 2/20 below 70) to mean 74.2
      (`smoothness` x23, `gripper_chatter` x6, 7/20 below 70) -- the mean score itself drops,
      but for the right reason: per-episode `jumps` counts on the affected dims fell
      sharply (e.g. one episode's right_trigger/right_squeeze jump count went from 68 to 0),
      confirming the spurious smoothness signal is gone, while `gripper_chatter` now
      correctly fires on genuine rapid full-range toggling on those same dims (confirmed by
      inspecting the raw trigger values at the flagged frames: repeated 0<->10 swings
      within a handful of frames, not sensor jitter) that was previously completely
      invisible to the tool -- a more accurate diagnosis, not a new false positive. Re-ran
      the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and every gripper-bearing dataset from
      the earlier gripper-snap/chatter fixes (`RoboCOIN/Agilex_Cobot_Magic_heat_burger`,
      `_place_towel_flat`, `lerobot/aloha_static_cups_open`,
      `RoboCOIN/AI2_Alphabot_2_insert_water_pipe`, `lerobot/aloha_static_battery`,
      `zekaiwang/trex_dataset`, `allenai/MolmoAct2-BimanualYAM-Dataset`) via `git stash`
      before/after for an exact apples-to-apples diff: byte-identical mean scores and flag
      counts on all twelve, confirming this is a no-op whenever a dataset has no dim named
      with any of the three keywords.
- [x] **Fix `check_staleness` flagging every episode of a dataset whose state publishes
      slower than the logging fps.** Found by running `demoqc score` against a real Hub
      dataset beyond the existing validation set
      (`RoboCOIN/Galbot_G1_bag_table_trash_1`, a wheeled-base humanoid, found via
      `list_datasets(filter="LeRobot", sort="downloads")`): all 15/15 episodes carried a
      `stale_state` flag (mean score 77.3, 2 episodes below 70), on a dataset whose other
      checks (`idle`, `metadata`, `timing`) looked clean. Per-episode inspection of
      `observation.state` found the cause: every episode had a tight, consistent ~21.7-22.7%
      fraction of frames where all 38 action/state dims were simultaneously bit-identical to
      the previous frame while the commanded action kept moving -- confirmed not isolated to
      the chassis/base dims (which would suggest a slow base-odometry sensor specifically):
      every one of the 38 dims, including the actively-driven arm joints, showed a
      substantial per-dim freeze fraction (25-98%) individually, and the *combined* ~22%
      rate (all 38 dims frozen on the same frame) matches a state message published as one
      atomic unit at a rate below the 30 fps logging rate, with the last reading repeated to
      fill in-between frames -- a platform/recorder characteristic of this humanoid, not a
      localized stale-read bug. `check_staleness` compared this fraction against a fixed
      absolute `stale_state_max_fraction` (0.1), so the fraction being nearly identical on
      every episode (and far above 0.1) flagged the entire dataset -- the exact MAD/threshold
      -instability pattern the `length` and `ldlj_z` checks were already guarded against
      ("require a material difference from a dataset-relative baseline, not just a large
      value against a fixed cutoff"), just not extended to `stale_state`. Fixed by adding
      `DatasetContext.stale_state_baseline` (`checks.DatasetContext.build`, via the new
      `_stale_mask` helper shared with `check_staleness` itself): the dataset's own median
      per-episode stale fraction, computed the same way `check_staleness` already did per
      episode. `check_staleness` now flags only when an episode's own fraction exceeds that
      baseline by more than `stale_state_max_fraction`, instead of comparing the raw fraction
      to a fixed cutoff -- a no-op (baseline near 0) on every dataset in the existing
      validation set, where `excess` reduces to the old `frac`. New
      `tests/test_checks.py::test_stale_state_ignores_a_dataset_wide_low_rate_baseline` builds
      a 13-episode synthetic dataset by hand (12 "clean" episodes each with a uniform
      `state_hold_every=5` low-rate-publish pattern throughout, via a new
      `EpisodeSpec.state_hold_every` field in `tests/conftest.py`, plus one more episode with
      the same baseline pattern *and* an additional genuine localized stale burst layered on
      top) and asserts every baseline-only episode stays silent while the genuinely worse
      episode is still flagged; fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- episode 0 asserts `'stale_state' not in {'stale_state'}`,
      reproducing the real dataset's per-episode false positive exactly). Validated on the
      real dataset: `demoqc score RoboCOIN/Galbot_G1_bag_table_trash_1 --max-episodes 15`
      went from mean 77.3 (15/15 episodes, `stale_state` x15) to mean 97.8 (0 `stale_state`
      flags, only the pre-existing `smoothness` ones remain, unrelated to this check). Also
      confirmed two other real humanoid datasets from the same search
      (`RoboCOIN/Unitree_G1edu_u3_place_bread`, `RoboCOIN/Galaxea_R1_Lite_classify_object_green_tablecloth`)
      have a baseline of 0.0 (no inherent state-hold characteristic) and were already clean
      before this change, so this fix is specific to the one platform that actually exhibits
      the artifact, not a blanket loosening. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 / 92.2
      / 99.2 / 95.2), confirming this is a no-op whenever a dataset has no dataset-wide
      stale-state baseline to begin with.
- [x] **Fix `check_smoothness` flagging an ordinary gripper grasp/release as an abrupt
      action jump.** Found by running `demoqc score` against a real Hub dataset beyond
      the existing validation set (`allenai/MolmoAct2-BimanualYAM-Dataset`, a bimanual
      YAM-arm manipulation dataset found via `list_datasets(filter="LeRobot", sort=
      "downloads")`): 13/20 episodes carried a `smoothness` "abrupt action jump(s)" flag
      (mean score 88.2), on a dataset whose other checks looked clean. Per-dim inspection
      of every flagged frame found the cause: every single one, with no exception, was on
      `left_gripper.pos` or `right_gripper.pos` (confirmed by printing the flagged
      dim/frame/raw-action directly) -- never on any of the 12 arm joint dims. A gripper
      sits at a steady open or closed setpoint for almost the whole episode and snaps
      across its full `0..1` range in 1-4 frames during a single, deliberate grasp or
      release; because that transition is brief and rare relative to an episode's total
      length (a couple of frames out of 1500-2100), the dataset-wide 99th-percentile step
      for the gripper dim reflects only its idle-frame jitter, not the transition --
      so *any* percentile-based "this step is an outlier" threshold ends up flagging every
      ordinary grasp, the exact opposite of a joint dim (continuously driven, so its own
      `step_p99` already reflects normal fast motion and a real outlier still stands out).
      This is a different root cause from the already-fixed noise-dominated-dim case
      (an unused torso/neck joint moved by nothing but sensor noise): the gripper dim here
      isn't a `step_p99` outlier among the dataset's other dims at all (its scale and
      `step_p99` sit in the same order of magnitude as every joint's), so
      `_exclude_noise_dominated_dims` doesn't catch it -- the problem is specific to how a
      near-binary actuator's *rare, large, deliberate* transitions interact with a
      percentile baseline, not an unusually small or noisy scale. Fixed by adding
      `checks._exclude_gripper_dims`, called from `DatasetContext.build` right after the
      existing noise-dominated-dim exclusion: every dim in `ctx.gripper_dims` (already
      detected by feature name, the same list `check_gripper_chatter` uses) has its
      `step_p99` set to NaN, excluding it from spike/jump detection via the same mechanism
      that already excludes a constant or noise-dominated dim; `check_gripper_chatter`
      itself is unaffected (it uses hysteresis-debounced toggle counting, not `step_p99`,
      and already owns detecting genuinely bad gripper behaviour like rapid toggling).
      New `tests/test_checks.py::test_smoothness_ignores_gripper_snap` builds a
      38-episode synthetic dataset by hand (36 "clean" episodes each with a normal
      single-frame full-range gripper snap plus five continuously-moving joint dims, one
      more episode with the same ordinary snap, and one episode with a genuine, unrelated
      jump on a joint dim) and asserts every snap-only episode stays silent while the
      genuine-jump episode is still flagged; fails without this change (confirmed via
      `git stash` on just `src/demoqc/checks.py` -- every "clean" episode asserts
      `1 == 0` on `jumps`, reproducing the real dataset's per-episode false positive
      exactly). Validated on the real dataset: `demoqc score
      allenai/MolmoAct2-BimanualYAM-Dataset --max-episodes 20` went from mean 88.2
      (13/20 episodes, `smoothness` x13) to mean 92.9 (0 `smoothness` flags, only the
      pre-existing `idle` ones remain). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 /
      92.2 / 99.2 / 95.2) -- none of their gripper dims ever cross the spike threshold, so
      this is a no-op there. Also re-ran every dataset from the smoothness-fix series that
      has a gripper dim (`RoboCOIN/Agilex_Cobot_Magic_heat_burger`, `_place_towel_flat`,
      `lerobot/aloha_static_cups_open`, `RoboCOIN/AI2_Alphabot_2_insert_water_pipe`) plus
      the two without one (`lerobot/aloha_static_battery`, `zekaiwang/trex_dataset`): all
      six reproduced their existing validated mean scores exactly (94.1 / 93.1 / 100.0 /
      94.1 / 95.0 / 95.2); `heat_burger` had exactly one gripper-dim jump frame riding
      alongside several real Euler-angle jump frames in the same episode, and losing it
      didn't move that episode's score or flag count at all, confirming this only removes
      flags that were never real to begin with.
- [x] **Fix the "jerkier than peers" (`ldlj_z`) smoothness flag firing on an
      insignificant LDLJ gap when the peer group's spread happens to be tiny.** Found by
      running `demoqc score` against a real Hub dataset beyond the existing validation set
      (`EPITECH-LILLE/eval_training`, found via `list_datasets(filter="LeRobot", sort=
      "downloads")`): episode 37, scored with `--max-episodes 20`, carried a `smoothness`
      "much jerkier than peers (smoothness z=-3.6)" flag; the same episode, re-scored
      against the dataset's full 40 episodes instead, got z=-0.68 (not flagged) for an
      almost identical raw LDLJ value (-19.68 vs -19.65). The z-score, not the episode,
      had changed: most of this dataset's episodes are a close variation on the same
      motion, so `_robust_z`'s MAD reflects only that tight majority's own tiny spread
      (0.185 with 20 peers) even with a handful of episodes sitting notably smoother on
      the other side, inflating a moderate, probably-insignificant ~0.6-nat LDLJ gap from
      the median into an extreme, peer-group-dependent z-score -- the exact MAD-instability
      pattern `check_relative`'s own `length` check was already guarded against
      ("require a material relative difference, not just a large z on a tiny spread"),
      just not extended to `ldlj_z`. Fixed by requiring the LDLJ gap from the median to
      also exceed a new `Config.min_ldlj_diff` (1.0 nat, ~2.7x the underlying dimensionless
      jerk integral) before flagging -- a fixed gap in nats is a fixed *relative* change
      in the always-positive jerk integral regardless of the dataset's own absolute LDLJ
      range, so, unlike `length`'s check, this needed no dataset-relative floor. New
      `tests/test_checks.py::test_smoothness_jerkier_than_peers_needs_a_material_ldlj_gap`
      builds a 22-episode synthetic dataset by hand (a tight cluster of near-identical
      motions, a few notably smoother ones, one moderately jerkier episode that trips the
      raw z-score threshold with only a ~0.7-nat gap, one genuinely/drastically jerkier
      episode) and asserts the moderate episode stays silent while the drastic one is
      still flagged; fails without this change (confirmed via `git stash` on
      `src/demoqc/checks.py` -- the moderate episode asserts a `smoothness` flag is absent
      and gets one instead). Validated on the real dataset: `demoqc score
      EPITECH-LILLE/eval_training --max-episodes 20` went from mean 94.1 (1/20 flagged,
      the inconsistent z=-3.6 flag) to mean 99.3 (0 `smoothness` flags), now agreeing with
      the `--max-episodes 40` run's own 0 `smoothness` flags (previously 85.6 vs 98.5
      depending only on how many episodes happened to be loaded). Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 /
      92.2 / 99.2 / 95.2), including `shylee/so100_cube`'s and `jccj/so100_block_in_cup`'s
      own existing `ldlj_z` true positives (LDLJ gaps 1.4-2.7 nats, well clear of the new
      1.0-nat floor) -- confirming this only removes flags whose own gap is too small to
      be material, not the real ones.
- [x] **Fix `check_smoothness` flagging a noise-dominated dim (e.g. an unused torso/neck
      joint) as abrupt action jumps.** Found by running `demoqc score` against a real Hub
      dataset beyond the existing validation set
      (`RoboCOIN/AI2_Alphabot_2_insert_water_pipe`, found via `list_datasets(filter=
      "LeRobot", sort="downloads")`): 19/20 episodes carried a `smoothness` "abrupt action
      jump(s)" flag (mean score 85.1, 1 episode below 70), several hitting the check's max
      20-point penalty, on a dataset whose other checks looked clean. Per-dim inspection of
      the flagged action dims (`torso_joint_1/2/3_rad`) found the root cause: this robot's
      torso barely moves at all through the whole task (dataset-wide range 0.06-0.08 rad,
      under 5 degrees, vs. 0.17+ rad/m for every genuinely driven arm/eef/gripper dim), so
      `step_p99` for those dims reflects nothing but sensor/controller noise around a fixed
      setpoint, not real motion -- and that noise, scattered as separate single-frame blips
      across almost every episode (not one sustained ramp, so the existing run-counting fix
      doesn't help: these aren't consecutive), each independently exceeded
      `spike_factor * step_p99` and was counted as its own "jump". A genuinely driven dim's
      `step_p99` (already normalised by the dim's own robust scale) clusters tightly with
      every other genuinely driven dim regardless of physical units, since it reflects
      control/teleop dynamics (how many frames a typical motion takes), not the unit
      itself. Fixed by adding `checks._exclude_noise_dominated_dims`, called from
      `DatasetContext.build` right after `step_p99` is computed: a dim is excluded from
      spike/jump detection (its `step_p99` set to NaN, reusing the same mechanism that
      already excludes a fully-constant dim) if `log(step_p99)` is more than
      `smoothness_dim_outlier_z` (4.0, new in `Config`) robust MADs from the *median of the
      dataset's other dims' own* `log(step_p99)` -- skipped entirely below 5 live dims,
      where a robust z-score isn't meaningful. New
      `tests/test_checks.py::test_smoothness_ignores_a_noise_dominated_dim` builds a
      41-episode synthetic dataset by hand (5 normal, actively-moving joint dims with a
      natural spread of `step_p99`, plus a 6th dim that sits almost frozen except for
      scattered single-frame blips in 6 of 40 "clean" episodes, plus one episode with a
      genuine jump on dim 1) and asserts every blip episode is silent while the genuine-jump
      episode still flags; fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- each blip episode asserts `1 == 0` on `jumps`, reproducing
      the real dataset's per-episode overcounting exactly). Validated on the real dataset:
      `demoqc score RoboCOIN/AI2_Alphabot_2_insert_water_pipe --max-episodes 20` went from
      mean 85.1 (1/20 below 70, `smoothness` x19 episodes) to mean 94.1 (0/20 below 70,
      `smoothness` x4 episodes) -- the 4 remaining `smoothness` episodes are a smaller,
      related residual on `torso_joint_4_rad`/`neck_joint_1_rad`/`neck_joint_2_rad` (the
      *high*-side mirror of this same defect: both their `scale` and `step_p99` are
      dominated by noise around a near-zero-range dim, but their outlier z-score, 2.5-3.0,
      falls short of the 4.0 threshold -- chosen conservatively so as not to risk excluding
      a real, legitimately low-`step_p99` dim elsewhere, see below), tracked as a follow-up.
      Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`), both ALOHA joint-space datasets
      (`lerobot/aloha_static_cups_open`, `lerobot/aloha_static_battery`), both Agilex
      datasets from the gimbal-lock fix's own validation
      (`RoboCOIN/Agilex_Cobot_Magic_heat_burger`, `_place_towel_flat`, via `git stash`
      before/after for an exact apples-to-apples diff since the full-dataset episode counts
      differ from their original Log entries) and the sustained-ramp fix's own
      `zekaiwang/trex_dataset` (a 58-action-dim dexterous-hand dataset, the real test of
      this fix's safety: its dims naturally spread over a much wider `step_p99` range than
      a simple arm) and got byte-for-byte identical mean scores and flag counts to every
      prior Log entry on all seven -- confirming this is a no-op whenever a dataset's dims
      are all genuinely driven, including a dataset with 58 dims of naturally varied
      motion scale.
      Follow-up: `torso_joint_4_rad`/`neck_joint_1/2_rad` on the same real dataset are the
      same defect with a less extreme outlier z-score (2.5-3.0); lowering the threshold to
      catch them loses the safety margin against `trex_dataset`'s real dims (max z=2.94)
      and needs either a smarter combined signal or more real-dataset evidence first.
      Follow-up (resolved 2026-11-18): added `checks._exclude_scale_outlier_dims`, called
      from `DatasetContext.build` right after `_exclude_noise_dominated_dims`, using the
      "smarter combined signal" anticipated above: a dim's own robust `scale` (its
      dataset-wide IQR/std, already computed for normalising steps) compared directly to
      every other action dim's `scale`, rather than to its own `step_p99` ratio. The three
      residual dims' `step_p99` ratio looked unremarkable (z=1.1-3.0, the same reason the
      first fix's threshold missed them: dividing a dim's own tiny noise by its own equally
      tiny scale can land the ratio in the same range as a genuinely driven dim's), but
      their raw `scale` is a decisive low outlier (z=4.1-5.1) against the dataset's other
      dims -- confirmed directly on `RoboCOIN/AI2_Alphabot_2_insert_water_pipe`. Only a
      *low*-side scale outlier is excluded (an unusually *large* scale, e.g. a literal
      gripper's wide open/closed range, is a legitimate signal and already excluded by name
      via `_exclude_gripper_dims` when it applies); this needed no new `Config` field, since
      it reuses `smoothness_dim_outlier_z` for the same cross-dim-outlier comparison, just
      on a different quantity. New
      `tests/test_checks.py::test_smoothness_ignores_a_scale_outlier_dim` builds a
      42-episode synthetic dataset by hand (5 normal joint dims, a 6th dim moving smoothly
      through a vanishingly small range so its own `step_p99` ratio stays unremarkable, one
      episode with a held sensor blip on that 6th dim that is tiny in absolute terms but
      huge relative to its own near-zero range, one episode with a genuine jump on a normal
      dim) and asserts the blip episode is silent while the genuine-jump episode still
      flags; fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- the blip episode asserts `2 == 0` on `jumps`, reproducing
      the real dataset's residual false positive exactly). Validated on the real dataset:
      `demoqc score RoboCOIN/AI2_Alphabot_2_insert_water_pipe --max-episodes 20` went from
      mean 94.8 (`smoothness` x7) to mean 99.1 (0/20 below 70, `smoothness` x0) -- every
      residual false positive from this follow-up is gone. Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 /
      92.2 / 99.2 / 95.2). Also re-ran every dataset from the dim-outlier/gap-bridging
      series (`zekaiwang/trex_dataset`, `RoboCOIN/Galbot_G1_load_floor_trash_3`,
      `RoboCOIN/Unitree_G1edu_u3_place_bread_1`, both ALOHA joint-space datasets, both
      Agilex datasets, `allenai/MolmoAct2-BimanualYAM-Dataset`, `BitRobot/HIW-500-LeRobot`,
      `EPITECH-LILLE/eval_training`): `trex_dataset` (58 naturally-varied-scale dims, the
      real stress test for this exclusion) and every other dataset reproduced its existing
      validated mean score and flag count exactly except `Galbot_G1_load_floor_trash_3`,
      which rose from 90.8 to 91.2 (same 14 episodes still flagged, smaller jump counts) --
      the exact dataset this fix's own docstring names as having the same torso/head
      scale-outlier pattern, confirming this is a real improvement there too, not a
      regression anywhere else.
- [x] **Fix `check_smoothness` counting every frame of one sustained, smooth motion as a
      separate "abrupt action jump".** Found by running `demoqc score` against a real Hub
      dataset beyond the existing validation set (`zekaiwang/trex_dataset`, a dual-arm
      dexterous-hand (22-DOF-per-hand) manipulation dataset found via
      `list_datasets(filter="LeRobot", sort="downloads")`): 19/50 episodes carried a
      `smoothness` "abrupt action jump" flag (mean score 94.3), several reporting 10-32
      "jumps" each and hitting the check's max 20-point penalty, on a dataset whose other
      checks (`idle`, `metadata`, `timing`) looked clean. Per-episode inspection of the
      flagged action dims (e.g. `left_hand_target_q_21`) found the actual cause: a finger
      joint sits still for almost the whole episode (it only moves to grasp), so its
      dataset-wide `step_p99` baseline is tiny; printing the raw values around the flagged
      frames showed a perfectly smooth, monotonic, single-direction ramp (0.18 -> 0.69 over
      ~20 frames, no reversal, no discontinuity) -- a fast but genuinely smooth grasp-
      closing motion, not jerkiness. `check_smoothness` counted `big.any(axis=1).sum()`
      (the number of *frames* where any dim's step exceeds `spike_factor * step_p99`) as
      the number of "abrupt action jumps", with no notion that many *consecutive* big
      frames on the same dim, all stepping the same direction, are one continuous motion,
      not N separate discontinuities -- exactly the "demos far jerkier than their peers"
      detector overcounting a single fast-but-smooth event because the dim's "normal" step
      is tiny the rest of the time. Fixed by counting contiguous *runs* of leftover big
      frames (after excluding the two frames each already-detected spike consumes) via the
      existing `_runs` helper, instead of counting every big frame in the run separately;
      an isolated single-frame jump (one-frame run) is unaffected, two well-separated
      jumps still count as two, and a single sustained ramp now counts as the one event it
      is. New `tests/test_checks.py::test_smoothness_counts_a_sustained_ramp_as_one_jump`
      builds a 122-episode synthetic dataset by hand (120 clean episodes establishing a
      tiny dataset-wide step baseline for a "finger" dim, one smooth 21-frame ramp episode,
      one episode with two genuinely separate single-frame jumps) and asserts the ramp
      episode gets exactly 1 jump (not 20) while the two-jump episode still gets 2 and
      every clean episode stays silent; fails without this change (confirmed via
      `git stash` on just `src/demoqc/checks.py` -- the ramp episode asserts `20 == 1`,
      reproducing the real dataset's per-frame overcounting exactly). Validated on the real
      dataset: `demoqc score zekaiwang/trex_dataset --max-episodes 50` went from mean 94.3
      (`smoothness` jump counts up to 32 per episode) to mean 95.2 (same 19 episodes still
      flagged -- this fix doesn't claim the remaining, smaller jump counts are false
      positives, only that a single continuous motion shouldn't be counted once per frame
      it spans -- but with accurate, much smaller counts, e.g. episode 12's 32 "jumps"
      -> 8 real contiguous runs). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and both ALOHA
      joint-space datasets (`lerobot/aloha_static_cups_open`, `lerobot/aloha_static_battery`)
      and got byte-for-byte identical mean scores and flag counts to every prior Log entry
      on all but `aloha_static_battery`: there, the flag *count* stayed at 46 (same 46
      frames/episodes implicated) but mean score rose from 93.3 to 95.0 on the full
      49-episode dataset, since several of its real jump events also span multiple
      consecutive frames and were previously over-penalized by the same per-frame
      overcounting this fix corrects -- a strictly more accurate severity, not a different
      diagnosis.
- [x] **Fix `check_smoothness` flagging an Euler-angle gimbal-lock flip as a jump.** Found
      by running `demoqc score` against real Hub datasets beyond the existing validation
      set, in the same family as (and one episode of) the dataset the wrapped-angle fix
      above was found on: `RoboCOIN/Agilex_Cobot_Magic_place_towel_flat` (mean score 90.8,
      3 episodes carrying a `smoothness` "abrupt action jump" flag) and
      `RoboCOIN/Agilex_Cobot_Magic_heat_burger` itself, whose 1 residual `smoothness`
      episode this run's own Log entry below had assumed was "real jerkiness, not
      wrapping" -- it wasn't quite right either (see below). Both episodes'
      `left/right_eef_rot_euler_x/z_rad` dims -- already known to wrap, and already
      excluded from the wrap-crossing false positive by the fix above -- still swung by a
      huge, precisely correlated amount on the exact frame flagged: e.g.
      `right_eef_rot_euler_x_rad` jumped -0.97 rad while `right_eef_rot_euler_z_rad` jumped
      -0.93 rad in the very same single frame, with their *difference* (`x - z`) staying
      almost exactly constant (-0.584 before, -0.628 after -- a 0.044 rad drift versus each
      axis's own ~0.95 rad swing). That's the textbook signature of an Euler-angle
      gimbal-lock singularity (here, the un-exported pitch/`_y_rad` axis passing near its
      own +-pi/2): the end effector's real orientation barely changed, but the particular
      pair of axes that becomes degenerate at that singularity (`x - z`, or `x + z`
      depending on sign convention) swaps a huge, matched amount between them to represent
      the same orientation. `check_smoothness`'s existing per-dim wrap-aware diff has no
      notion of a *pair* of dims trading off against each other, so it read each axis's own
      swing as an independent "abrupt action jump", exactly like the already-fixed
      wrap-boundary case but for a different root cause. Fixed by adding
      `checks._angular_pair_axes` (`DatasetContext.build`): pairs of already-detected
      wrapped-angle dims that share a feature-name prefix differing only in the axis letter
      before `_rad` (e.g. `eef_rot_euler_x_rad`/`eef_rot_euler_z_rad`) are grouped as a
      "coupled rotation pair". `checks._suppress_gimbal_lock_pairs`, called from
      `check_smoothness` right after the existing spike/jump detection, then clears a
      flagged frame on *both* dims of a pair whenever the wrapped difference of `x - z` (or
      `x + z`, whichever is smaller -- checking both makes this robust to the convention's
      sign without needing to know it) is below `angular_pair_cancel_frac` (0.25, new in
      `Config`) of each axis's own raw step; a frame where only one paired axis jumps, or
      both jump by unrelated amounts, never satisfies this and stays flagged. This needs no
      assumption about Euler convention or axis order and no attempt to locate the pitch
      axis itself -- it's a direct test on the two dims that actually jump. New
      `tests/test_checks.py::test_smoothness_ignores_gimbal_lock_pair_cancellation` builds a
      small synthetic dataset by hand (paired `_x_rad`/`_z_rad` dims that both wrap
      dataset-wide, one episode where both jump by the *same* amount at the same frame, one
      where only one of them jumps) and asserts the matched-jump episode gets zero
      smoothness flags while the lone-jump episode still gets one; fails without this
      change (confirmed via `git stash` on just `src/demoqc/checks.py` -- the matched-jump
      episode asserts `1 == 0` on `jumps`, reproducing the real datasets exactly). Validated
      on the real datasets: `RoboCOIN/Agilex_Cobot_Magic_place_towel_flat` (15 ep) went from
      mean 90.8 (3 `smoothness` flags) to 93.1 (0 `smoothness` flags, only the pre-existing
      `idle` ones remain); `RoboCOIN/Agilex_Cobot_Magic_heat_burger` (20 ep, the wrapped-angle
      fix's own validation dataset) went from mean 88.9 (1/20 below 70, `smoothness` x9) to
      94.1 (0/20 below 70, `smoothness` x1) -- confirmed the one remaining flag is a genuine,
      unrelated jump on ordinary joint dims (`left_arm_joint_3/5/6_rad`, far outside this
      fix's scope), not another instance of this artifact. Also re-ran
      `lerobot/aloha_static_cups_open`/`_battery` (joint-space, no Euler-angle dims) and got
      byte-identical scores and flag counts to the existing validated numbers, confirming
      this is a no-op on datasets without a coupled rotation pair. Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`): byte-identical
      mean scores and flag counts to every prior Log entry (97.1 / 92.9 / 92.2 / 99.2 / 95.2),
      confirming no regression -- none of their action dims are Euler angles.
- [x] **Fix `check_smoothness` flagging normal wrapped-angle rotation as a jump/spike.**
      Found by running `demoqc score` against a real Hub dataset beyond the existing
      validation set (`RoboCOIN/Agilex_Cobot_Magic_heat_burger`, a dual-arm teleop
      dataset found via `list_datasets(filter="LeRobot", sort="downloads")`): nearly
      every episode (27/20 sampled, mean score 71.0, 6/20 below 70) carried multiple
      `smoothness` "abrupt action jump"/"single-frame action spike" flags, on a dataset
      whose other checks (`idle`, `metadata`, `timing`) looked clean. Per-dim inspection
      of the raw action (`action.shape == [26]`, names like `left_eef_rot_euler_x_rad`)
      found the actual cause: two of its 26 dims are Euler angles wrapped to `[-pi, pi]`
      (confirmed: `min`/`max` across episodes sit at -3.14/3.142, essentially exactly
      `+-pi`), and the robot's wrist rotates through the wrap boundary during perfectly
      smooth, continuous motion -- every other dim (joints in radians with a narrower
      range, positions in metres, a 0-1 gripper) never comes close to `+-pi` and has a
      per-frame step two to three orders of magnitude smaller (p99 0.03-0.18 rad vs. a
      ~6.28-rad wrap jump). `check_smoothness`'s plain `np.diff` has no notion of the
      dim being circular, so a wrap crossing -- functionally identical to a tiny real
      rotation -- read as a single-frame step tens of times the dataset's own
      `step_p99` for that dim, well past `spike_factor`'s 6x threshold. Fixed by adding
      `checks._angular_action_dims` (`DatasetContext.build`): a dim counts as a wrapped
      angle only if every value for it, across the whole dataset, stays within
      `+-(pi + angular_wrap_tol)` *and* it actually reaches within `angular_wrap_reach`
      of both `+pi` and `-pi` -- derived from the data, not the feature name, so a joint
      or position that merely happens to sit under `pi` (every dim in the existing
      validation set) never qualifies, and the two conditions together only ever match
      a dim that genuinely uses the full wrap range. `checks._angular_diff` then takes
      the equivalent diff in `(-pi, pi]` for those dims only, in both
      `DatasetContext.build`'s `step_p99` baseline and `check_smoothness` itself, so the
      wrap crossing is seen as the small real rotation it is -- a no-op for every other
      dim and every dataset without this representation. New
      `tests/test_checks.py::test_smoothness_ignores_wrapped_angle_crossings` builds a
      small synthetic dataset by hand (one angle dim that wraps across several episodes,
      one ordinary joint dim, one episode with a real, unrelated jump on the joint dim)
      and asserts the wrap episode gets zero smoothness flags while the real-jump episode
      still gets one; fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- the wrap episode gets 2 spurious jumps). A second new test,
      `test_angular_action_dims_requires_reaching_both_wrap_boundaries`, locks in the
      detection's three-way boundary logic directly. Validated on the real dataset:
      `demoqc score RoboCOIN/Agilex_Cobot_Magic_heat_burger --max-episodes 20` went from
      mean 71.0 (median 72.3, 6/20 below 70, `smoothness` x27) to mean 88.9 (median 92.1,
      1/20 below 70, `smoothness` x9) -- confirmed via `DatasetContext.build` that only the
      four actual `*_rot_euler_x/z_rad` dims (left and right arm) are detected as angular,
      not the 22 other action dims; the remaining 9 `smoothness` flags are on different
      episodes/dims (real jerkiness, not wrapping) and unaffected by this change. Also ran
      `lerobot/aloha_static_cups_open` (50 ep) and `lerobot/aloha_static_battery` (49 ep,
      joint-space action, no wrapped dims) to confirm a no-op on datasets without this
      representation: byte-identical mean scores (100.0, 93.3) and flag counts
      (`smoothness` x46 on `battery`, unchanged) before and after. Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`): byte-identical mean scores to every
      prior Log entry (97.1 / 92.9 / 92.2 / 99.2), confirming no regression -- none of
      their action dims are bounded anywhere near `+-pi`.
- [x] **Fix `check_idle` silently skipping 1- and 2-frame episodes.** Found by running
      `demoqc score` against a real Hub dataset beyond the existing validation set
      (`lerobot/svla_so100_stacking`): episode 20 (exactly 1 frame) scored 90.0 with only
      an unrelated "unusually short" `length` warning, while episodes 37, 39 and 55 --
      slightly longer (14, 434 and 141 frames) but with the exact same bit-identical,
      zero-motion action -- correctly scored 20.0-30.0 with `idle: no motion detected in
      the whole episode` (ERROR, penalty 60). Root cause: `check_idle` had
      `if ep.action is None or ctx.action_scale is None or ep.length < 3: return` as its
      very first line -- the `ep.length < 3` guard exists because the smoothed lead/trail
      idle profile further down needs a couple of real transitions to be meaningful, but
      it also skipped the function's own absolute "no motion detected" fallback, which
      needs no such minimum. The shortest, most obviously broken episodes in a dataset
      (an aborted recording cut off almost immediately) were therefore the *only* ones
      this check stayed completely silent on, while a merely-short-but-not-that-short
      zero-motion episode was correctly flagged. Fixed by narrowing the early return to
      just the action/scale guard, and handling `ep.length < 3` as its own branch that
      still calls `_speed()` (safe at any length: `np.diff` on a 1-row array yields a
      0-row result) and flags the same `idle` ERROR whenever there's no speed data at all
      or every available speed sample is below `idle_speed`, before returning (too short
      to say anything about a lead/trail trim either way). New
      `tests/test_checks.py::test_very_short_frozen_episode_flags_no_motion` builds a
      5-episode synthetic dataset (varied normal motion) with one 1-frame and one
      2-frame frozen-action episode and asserts both get the `idle: no motion detected`
      flag while the other three don't; fails without this change (confirmed via
      `git stash` on just `src/demoqc/checks.py` -- the 1-frame case asserts `AssertionError`
      with only a `length` flag present, reproducing the real dataset exactly). Validated
      on the real dataset: `demoqc score lerobot/svla_so100_stacking` now scores episode 20
      at 40.0 with the `idle` error, consistent with its three siblings that have the
      identical defect (previously the only one of the four scoring as if nothing were
      wrong). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`) and got byte-identical mean scores to
      every prior Log entry (97.1 / 92.9 / 92.2 / 99.2), confirming this is a no-op on
      every episode with 3+ frames -- it only changes behavior for the 1- and 2-frame
      degenerate case.
- [x] **Flatten grouped `names` in `meta/info.json` (ALOHA-format datasets).** Found by
      running `demoqc score` against real Hub datasets beyond the existing validation set
      (`lerobot/aloha_static_cups_open`, `lerobot/aloha_static_battery`): `gripper_chatter`
      never fired on either (despite real `left_gripper`/`right_gripper` dims), and `sync`
      fired a "weak correlation" warning on roughly half of every ALOHA dataset's episodes
      (7/15 on `cups_open`, 6/15 on `battery`) with no obvious reason -- the episodes looked
      fine by eye. Root cause: ALOHA-format datasets store `meta/info.json`'s per-feature
      `names` as a dict grouping all dims under one motor-group key
      (`{"motors": ["left_waist", ..., "right_gripper"]}`) instead of a flat list of
      per-dim strings, which `demoqc`'s loader read as-is. `DatasetContext.gripper_dims`'
      `"gripper" in name.lower()` search over `enumerate(ds.action_names or [])` then
      iterated the dict's *keys* ("motors"), never finding "gripper" at all -- silently
      disabling gripper-chatter detection dataset-wide, no error, no warning, nothing in
      the report pointing at why. `_match_sync_dims` (feature-name dim matching for the
      `sync` check) hit the same shape mismatch from the other side: given a dict it still
      entered its name-matching branch, but `enumerate()`/`in` on a 1-key dict treated that
      single key as if it were dim 0, "matching" only one real dim out of 14 and silently
      dropping the other 13 -- so `sync` was comparing one single joint's velocity (whichever
      the dict's iteration order put first) instead of both arms, both correlating poorly on
      its own and blind to a real defect on any of the other 13 dims. Fixed by flattening
      `names` once, in `dataset.py`, right where `meta/info.json` is read: a dict's values
      (lists) are concatenated in their stored order into the flat per-dim list both
      `gripper_dims` and `_match_sync_dims` already expected; a flat list (every other
      dataset in the existing validation set) passes through unchanged. New tests:
      `tests/test_dataset.py::test_grouped_feature_names_are_flattened` (the loader output
      directly) and `tests/test_checks.py::test_gripper_chatter_detected_with_grouped_feature_names`/
      `test_sync_matches_all_dims_with_grouped_feature_names` (the two silently-broken
      checks, the latter asserting `DatasetContext.build`'s matched dim indices directly
      since a single-dim sync match can coincidentally still pass a correlation-threshold
      heuristic); `tests/conftest.py`'s `write_dataset` gained a `grouped_names` flag that
      writes the real `{"motors": [...]}` shape. All three fail without this change
      (confirmed via `git stash` on just `src/demoqc/dataset.py`). Validated on the real
      datasets that found the bug: `lerobot/aloha_static_cups_open` (15 ep) went from mean
      score 95.3 (7 spurious `sync` warnings, r=0.11-0.35) to 100.0 (0 flags, peak corr now
      implicitly computed over all 14 dims); `lerobot/aloha_static_battery` (15 ep) went
      from mean 90.7 (6 spurious `sync` warnings alongside 13 real `smoothness` ones) to
      94.7 (`sync_peak_corr` now a consistent 0.70-0.78 across every episode, all 6 spurious
      warnings gone, the 13 real `smoothness` flags unchanged) -- in both cases the fix only
      removed warnings that didn't correspond to anything wrong in the data, it introduced
      no new flags. Re-ran the full existing flat-`names` validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`): byte-identical mean scores to every
      prior Log entry (97.1 / 92.9 / 92.2 / 99.2), confirming this is a no-op when `names`
      is already flat.
- [x] **Fix `check_idle` missing a dataset-wide frozen action stream.** Found by running
      `demoqc score` against a real Hub dataset beyond the existing validation set
      (`omkarmayekar555/robot-learning-tutorial-data`, found via `list_datasets(filter=
      "LeRobot", sort="downloads")`): every action dim was bit-identical for the episode's
      entire 1776 frames (a broken teleop/recorder session, not real motion), yet
      `demoqc score` gave it 90.0 with no flag at all pointing at the actual defect -- only
      an unrelated weak `sync` warning -- plus a `RuntimeWarning: Mean of empty slice` and
      `All-NaN slice encountered` printed to stderr. Root cause: `DatasetContext.build`'s
      `action_scale` collapses to NaN for every dim when nothing in the dataset ever varies
      (by design, so a genuinely constant dim like an unused sensor doesn't get flagged for
      spike detection); `_speed()` then hit `np.nanmean` on an all-NaN row, which is both a
      `RuntimeWarning` and a `NaN` speed, and `NaN < idle_speed` is always `False` --
      `check_idle`'s absolute "no motion detected" fallback (meant for exactly this case)
      silently never fired. A second, independent issue in the same function: `idle_speed`
      itself is `0.1 * the dataset's own p75 speed`, which is exactly `0.0` when the dataset
      has (almost) no real motion anywhere, so even a correctly-computed `speed == 0.0`
      frame failed `speed < idle_speed` (`0 < 0` is `False`) -- `check_staleness` and
      `_episode_moved` already guarded this exact case with `max(ctx.idle_speed, 1e-9)`,
      but `check_idle` itself, the one place that most needed it, didn't. Fixed `_speed()`
      to treat a frame where every tracked dim is excluded as a real zero speed instead of
      an unknown (NaN) one, added the same `max(idle_speed, 1e-9)` floor to `check_idle`,
      and made `DatasetContext.build` skip `nanpercentile` on `step_p99` dims that are
      already all-NaN (same root cause, a separate warning site) instead of calling it and
      immediately discarding a warning-raising NaN result. New
      `tests/test_checks.py::test_frozen_action_whole_dataset_flags_no_motion` builds a
      5-episode synthetic dataset where every episode shares the exact same frozen action
      (reproducing the real "nothing varies dataset-wide" condition, not just within one
      episode) with `warnings.simplefilter("error", RuntimeWarning)` around the whole
      `evaluate()` call, and fails with the pre-fix code exactly as the real dataset did
      (`idle` missing, only `sync` in the flags) -- confirmed via `git stash` on just
      `src/demoqc/checks.py`. Validated on the real dataset: `demoqc score
      omkarmayekar555/robot-learning-tutorial-data` now scores it 30.0 with `[error] idle:
      no motion detected in the whole episode`, no RuntimeWarning on stderr. Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`) and got byte-identical mean scores to
      every prior Log entry (97.1 / 92.9 / 92.2 / 99.2), confirming this is a no-op on
      normal data -- it only changes behavior for the degenerate all-dims-constant case.
      Also tried `jchandru08/so100_press_red_button` (29 ep, v2.1) from the same Hub search:
      7 episodes correctly flag a real `metadata` length mismatch (declared length off by
      1-3 frames from the data, both directions) -- the existing `metadata` check already
      handles this correctly, no bug found there.
- [x] **Detect duplicate `episode_index` across a dataset's own metadata files.** Found
      by running `demoqc score` against a real community dataset (benchmark expansion):
      a second recording/upload session had renumbered episodes from 0 instead of
      continuing the existing numbering, so some `episode_index` values appeared in two
      different metadata chunk files. The loader grouped frames by `episode_index` alone
      (its whole mechanism for staying agnostic to v2.x/v3.0 file layouts) and silently
      concatenated the two unrelated recordings into one nonsense "episode" per affected
      index, which then failed almost every other check for confusing, misleading reasons.
      Shipped: `dataset.load_dataset` now detects any `episode_index` that appears more
      than once in `meta/episodes/*.parquet` (v3.0) or `meta/episodes.jsonl` (v2.x), drops
      every episode under those indices (no way to tell which recording is real) instead of
      merging or guessing, and surfaces a `Dataset.warnings` entry (printed by the CLI,
      and in the JSON report's `dataset.warnings`) naming the affected indices. Explicitly
      requesting one of those indices via `--episodes` now raises a specific error instead
      of the generic "not in the dataset" one. See the Log entry for the real-data numbers.
- [x] **Action/state sync check.** Estimate per-episode lag between `action` and
      `observation.state` (cross-correlate per-dim velocities over ±0.5 s; only dims present
      in both with matching names or shapes). Flag episodes whose lag deviates from the
      dataset median by more than 2 frames, or whose peak correlation is low. Catches "bad
      syncs" from USB latency spikes and recorder bugs. Add to the report and README table.
      Shipped as the `sync` check (`sync_lag_frames`, `sync_lag_s`, `sync_peak_corr` metrics).
      Follow-up: dims are currently matched by shape only (`action.shape[1] == state.shape[1]`)
      because the loader doesn't read per-feature names from `meta/info.json` yet; once it
      does, match by name instead so a reordered or extra dim doesn't disable the check.
- [x] **Near-duplicate episodes (`demoqc dedupe`, plus a `duplicates` section in `score`).**
      Resamples each episode's scaled action trajectory (trimmed) to a fixed length and
      groups near-duplicates with a threshold relative to the dataset's nearest-neighbour
      distance distribution (robust z vs. the dataset's own nn-distance spread). Exact
      duplicates (identical action/state bytes) are caught separately by content hash.
      Shipped as `src/demoqc/dedupe.py`, the `demoqc dedupe` subcommand, and a
      `duplicate_groups` summary plus per-episode `duplicate` flags in `demoqc score`.
      Follow-up: pairwise L2 is O(n²) in episode count and holds the whole distance matrix
      in memory; fine up to a few thousand episodes, but DTW (for duplicates recorded at
      different speeds beyond what resampling absorbs) and a chunked/approximate
      nearest-neighbour search (for huge datasets) are still open.
      Follow-up (resolved 2026-10-25): that "fine up to a few thousand episodes" claim
      undercounted the actual memory use by ~2-3 orders of magnitude -- see the Log entry.
      DTW and a chunked/approximate search for datasets beyond what the (n, n) distance
      matrix itself can hold are still open.
      Follow-up (resolved 2026-10-30): the second half -- the (n, n) distance matrix itself
      no longer fitting in memory at a large enough episode count -- is fixed; see the Log
      entry. DTW (for duplicates recorded at different speeds beyond what resampling
      absorbs) is still open.
- [x] **Export a cleaned dataset (slice 1): `demoqc export --keep-from report.json`.**
      Write a filtered LeRobot v3.0 dataset (tabular data and meta only): drop rejected
      episodes, re-index episodes and frames, recompute `meta/info.json` totals and
      `meta/episodes`. Must load with LeRobot's own loader (add a test that does so if
      `lerobot` is installed, skipped otherwise).
      Shipped as `src/demoqc/export.py` and the `demoqc export` subcommand. Also rewrites
      `meta/stats.json` (exact for tabular features, count-weighted combination of the
      per-episode stats for video features) and the per-episode `stats/index` and
      `stats/episode_index` columns, which would otherwise go stale.
      Follow-ups: (1) ~~v2.x export~~ shipped 2026-10-19 (`_export_v2` in `src/demoqc/export.py`;
      see the Log entry) — slice 1 only (drop/renumber, no `--apply-trim`).
      (2) ~~An option to copy the source `videos/` directory for local sources~~ shipped
      2026-10-23 as `--copy-videos` (see the Log entry). (3) ~~`--min-score` on
      `export` itself~~ shipped 2026-10-20 (see the Log entry). (4) Single `train`
      split only: other `splits` entries in `info.json` are collapsed into `train`.
      (5) ~~v2.x `--apply-trim`~~ shipped 2026-10-21 (see the Log entry) — a v2.x video has no
      per-episode time span to narrow like v3.0's, so the export warns that the video itself
      must also be cut to match instead of narrowing a stored span.
      (6) ~~`--copy-videos` only copies; a `--symlink-videos` variant~~ shipped 2026-10-24
      (see the Log entry).
- [x] **Export slice 2: apply trims.** Cut idle frames using `trim`, shift timestamps and
      update video `from_timestamp`/`to_timestamp` so videos stay aligned without
      re-encoding.
      Shipped as `demoqc export --apply-trim`: `frame_index`/`index` are renumbered,
      `timestamp` is shifted by the number of leading frames cut, and each camera's video
      span is narrowed by the same frame counts (video bytes are never touched). `length` in
      `meta/episodes` is now always rewritten to match the written frame count (previously it
      only warned on a pre-existing mismatch and left the stale value, which would have made
      a trimmed export self-inconsistent).
      Follow-up: v2.x export (including trims) is still not implemented; this only covers
      v3.0, same as slice 1.
- [x] **Hub integration: `demoqc push-report <repo_id>`.** Upload the JSON report plus a
      Markdown summary to the dataset repo as a Hub pull request (`create_pr=True`), so
      dataset owners get actionable feedback. Generate a dataset-card snippet with a badge.
      Shipped as `src/demoqc/push.py` (`push_report`, `badge_markdown`) and the `demoqc
      push-report <repo_id>` subcommand: scores the repo in-process (same `--config`/
      `--disable-check`/`--episodes`/`--min-score` options as `score`), then opens a Hub PR
      adding `demoqc/report.json` and `demoqc/report.md` via a single `HfApi.create_commit(...,
      create_pr=True)`, with a shields.io score badge (green/yellow/red at 90/70) linking to
      the uploaded `report.md` in the PR description for the owner to paste into their dataset
      card. `--dry-run -o DIR` writes the same two files locally instead of calling the Hub,
      for previewing the report or running somewhere with no write access. `HF_TOKEN` is still
      unset in this environment (confirmed via `HfApi().whoami()` raising
      `LocalTokenNotFoundError`, same as every prior Log entry that needed one), so the actual
      PR-opening call can't be validated against a real repo here -- attempting it against a
      real public dataset repo was in fact blocked by this environment's own sandbox policy
      (a write/PR-opening call against public infrastructure), which is the expected behavior
      given there's no token anyway. Validated everything that doesn't need write access: new
      `tests/test_push.py` (9 cases) mocks `huggingface_hub.HfApi.create_commit` to check the
      uploaded operations' paths/content, the `create_pr=True`/`repo_type="dataset"` kwargs,
      the PR-url return value, a `RuntimeError` if the mocked call ever returned no PR url, the
      CLI's Hub-vs-local-source rejection, and a clean error message on a Hub failure; all 9
      fail with `ModuleNotFoundError` without this change (confirmed via moving
      `src/demoqc/push.py` aside and `git stash` on `cli.py`). Ran `demoqc push-report
      lerobot/svla_so101_pickplace --dry-run` for real (the Hub was reachable this run): wrote
      `demoqc/report.json`/`report.md` with the dataset's existing validated mean score (97.1)
      and badge color (`brightgreen`), confirming the in-process scoring path and file content
      match `demoqc score`'s own output exactly.
- [x] **Gripper chatter check.** Detect gripper dims by feature name (`gripper` in
      `names`) and flag rapid open/close toggling, a common teleop artifact.
      Shipped as the `gripper_chatter` check. `dataset.py` now reads `info["features"]["action"]["names"]`
      onto `Dataset.action_names` (previously unused); `DatasetContext.gripper_dims` finds dims whose
      name contains "gripper" (case-insensitive). A dim counts as active only if its per-episode range
      exceeds half the dataset's own robust scale for that dim (debounces noise on an unused or barely-
      moved gripper); state changes use hysteresis (15% of the episode's own range) before counting
      toggles, then flags 4+ toggles within any 1-second sliding window.
      Follow-up (resolved 2026-10-12): `check_sync` now matches action/state dims by name
      instead of requiring `action.shape[1] == state.shape[1]`, so a reordered or extra dim
      (e.g. an added force sensor) no longer disables the sync check. See the Log entry.
- [x] **Configurable thresholds (slice 1): `--config demoqc.toml`.** Override any subset of
      `Config`'s threshold/penalty fields from a TOML file, for `score` and `dedupe`.
      Shipped as `Config.from_file`/`Config.with_overrides` (`src/demoqc/checks.py`) and
      `--config FILE.toml` on both subcommands. Unknown keys or wrong-typed values raise a
      clear error (naming the key) instead of being silently ignored or miscalibrating the
      run; `tomli` is pulled in as a dependency only on Python < 3.11 (stdlib `tomllib`
      covers 3.11+).
      Follow-up (shipped 2026-10-15 as `--disable-check NAME`; see the Log entry): a
      per-check name registry (`checks.CHECK_NAMES`) shared between `EPISODE_CHECKS` and the
      names `check_relative` emits, so a noisy check (e.g. `sync` on a dataset with an
      unsynced third camera clock) can be turned off entirely instead of re-tuned.
- [x] **Markdown report output (`--md`)** for pasting into dataset cards or PRs.
      Shipped as `demoqc score --md report.md` and `src/demoqc/report.py::format_markdown`:
      a score/flags table, duplicate-group counts, and a table of the lowest-scoring
      episodes with their flags, matching `format_summary`'s content but as GitHub/Hub-
      flavoured Markdown tables. Table cells escape `|` in flag messages so an unusual
      message can't break a row.
      Follow-up: this is the Markdown half of the `push-report` item above; once that ships,
      it should reuse `format_markdown` as the PR/dataset-card body instead of generating its
      own text.
- [x] **Scale to large datasets (slice 1): `--episodes` and `--max-episodes`.** Load only
      some of a dataset's episodes. From the Hub, only the data file(s) that contain the
      requested episodes are downloaded; locally, data files that contain none of them are
      never opened.
      Shipped as `demoqc score`/`demoqc dedupe --episodes SPEC`/`--max-episodes N`
      (`load_dataset(..., episodes=, max_episodes=)` in `src/demoqc/dataset.py`). Metadata
      (`meta/*`, always small) is downloaded first, then `meta/episodes`'
      `data/chunk_index`/`data/file_index` columns (v3.0) or the `episode_<n>.parquet`
      filename convention (v2.x) map the requested episodes to the exact data file(s) to
      fetch or open; narrowing is best-effort and falls back to reading everything if a
      layout can't be mapped from metadata alone, so it's never less correct, only
      sometimes not faster.
      Follow-up: this still doesn't bound peak memory when scoring *all* of a huge
      dataset — `_read_frames` still concatenates every needed file into one DataFrame.
      True per-file streaming (bounding memory independent of `--episodes`) is still open.
      ~~Extending `--episodes`/`--max-episodes` to `demoqc export`~~ shipped 2026-10-22; see
      the Log entry.
- [x] **Video checks (slice 1): black/dead camera from metadata alone.** LeRobot already
      writes each episode's per-camera pixel mean/std into `meta/episodes` (v3.0) or
      `meta/episodes_stats.jsonl` (v2.x) when it records a dataset. Read it and flag a
      camera that's near-black for the whole episode (mean and std both near zero): a
      disconnected camera, a lens cap left on, or video that failed to record. No video
      file is ever opened, so this needed no new dependency and stays in the core path.
      Shipped as the `camera` check (`src/demoqc/dataset.py`'s `Episode.camera_stats`,
      `checks.check_camera`, `Config.camera_dark_mean_max`/`camera_dark_std_max`).
      Follow-up (resolved 2026-10-26): detecting a camera going black or a video failing to
      decode mid-episode shipped as the opt-in `video_freeze` check
      (`--decode-video`, `demoqc[video]`); see the Log entry. Follow-up (resolved
      2026-10-27): `video_freeze` now also supports LeRobot v3.0 (resolving a camera's local
      video file via its `meta/episodes` chunk/file index, and narrowing decode to that
      episode's own `from_timestamp`/`to_timestamp` span since a v3.0 video file holds
      several episodes back to back); see the Log entry. Follow-up (resolved 2026-10-28):
      `video_freeze` now also detects a literally frozen (repeated) frame on a camera that
      never goes dark; see the Log entry.
- [x] **Benchmark the community.** `scripts/benchmark.py` scores a curated list of real
      community LeRobot datasets and writes `docs/benchmarks.md` (scores, trimmable idle,
      duplicate groups, top flags). Refresh it periodically; it doubles as a regression
      test for the heuristics.
      Shipped as `scripts/benchmark.py` and `docs/benchmarks.md`. Scores each dataset in
      isolation and catches any exception (unreachable repo, unrecognised format, a bug in
      a check) into an error row instead of stopping the whole run, so one bad dataset
      doesn't lose the rest. Took a curated list (`DEFAULT_REPOS`: the reference and
      community so100 datasets already used for validation) rather than the Hub's actual
      most-downloaded LeRobot datasets, which are enormous OpenX/DROID re-releases
      (hundreds of GB of tabular data even with videos excluded) this tool isn't calibrated
      for and that would make the benchmark slow and its numbers meaningless; `--max-episodes`
      (default 200) caps runtime further. `--repo` adds/replaces the list, for anyone who
      wants to benchmark a different set.
      Follow-up: querying the Hub for real most-downloaded small/medium teleoperation
      datasets (e.g. filtering `list_datasets(filter="LeRobot", sort="downloads")` by
      dataset size or episode count rather than a hand-picked list) is still open.

- [x] **Data-integrity check (NaN/Inf in `action`/`observation.state`).** Found while
      reviewing `checks.py` for the daily session: `DatasetContext.build` computed the
      dataset-wide `action_scale` (and `step_p99`) with plain `np.percentile`/`.std`, which
      propagate `NaN` across an *entire column* when even one value in it is non-finite.
      A single corrupted frame in one episode's `action` (a sensor glitch or a partial,
      corrupted write) therefore silently set that whole dimension's scale to `NaN` for
      *every* episode in the dataset, not just the bad one -- disabling `idle`,
      `smoothness` (spike/jump detection on that dim) and, worst, `gripper_chatter`
      (which requires a finite scale and only ever watches one or two gripper dims, so one
      bad frame anywhere in the dataset's gripper column could blind that check dataset-wide)
      with no visible symptom pointing at the actual cause. Fixed `DatasetContext.build` to
      use `np.nanpercentile`/`np.nanstd`, and added the `integrity` check, which flags the
      actual corrupted episode (ERROR, "non-finite (NaN/Inf) value(s) in action/
      observation.state") so the defect is visible on its own instead of only as collateral
      damage elsewhere. Also made `dedupe._trimmed_action` skip a non-finite trajectory
      instead of feeding `NaN` into `np.interp` and corrupting that episode's row of the
      near-duplicate distance matrix. New tests in `tests/test_checks.py`: `integrity` fires
      on an injected NaN in `action` and separately in `observation.state` (and stays silent
      on every other episode), plus a regression test that reproduces the exact scenario
      above (one episode with a NaN in its gripper dim, another with a real
      `gripper_chatter` defect) and confirms `gripper_chatter` still fires on the second
      episode; all three fail without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py`). Validated on real data: `lerobot/svla_so101_pickplace` (50 ep,
      mean 97.1), `aaronsu11/so100_lego` (100 ep, mean 92.2) and `shylee/so100_cube` (200 ep,
      mean 99.2) all reproduced their existing validated scores and flag counts exactly, with
      zero `integrity` flags on any of them -- `nanpercentile`/`nanstd` are mathematically
      identical to `percentile`/`.std` when there's nothing non-finite to ignore, so this is
      a no-op on real, clean data and only changes behavior when a dataset is actually
      corrupted.

- [x] **Fix `check_smoothness` splitting one continuous, noisy sustained motion into many
      "abrupt action jumps."** Found by running `demoqc score` against a real Hub dataset
      beyond the existing validation set (`RoboCOIN/Galbot_G1_load_floor_trash_3`, a
      wheeled-base humanoid found via `list_datasets(filter="LeRobot", sort="downloads")`):
      14/20 episodes carried a `smoothness` "abrupt action jump(s)" flag (mean score 89.8),
      several hitting the check's max 20-point penalty with 7-24 "jumps" each, on a dataset
      whose other checks looked clean. Per-dim inspection of the flagged frames found the
      main cause: the robot's base orientation is logged as a quaternion z/w pair, and `w`
      (`base_orient_quat_w`) sits within 0.045 of 1.0 for virtually the whole dataset (the
      robot rarely rotates its base), so its own IQR-based `scale` -- and therefore
      `step_p99` -- is tiny; a genuine, continuous, smooth base rotation then produces a
      long run of frames whose step ratio exceeds `spike_factor * step_p99`, exactly the
      already-handled "sustained ramp" case (see the 2026-11-07 Log entry for
      `zekaiwang/trex_dataset`) -- but ordinary frame-to-frame measurement noise, not a
      perfectly uniform per-frame step, dropped a frame or two back under the threshold
      every few frames throughout the turn (confirmed by printing the raw quat values: a
      smooth, monotonic decrease from 0.992 to 0.955 over ~20 frames, never reversing).
      Because `_runs` only merges *literally consecutive* big frames, one real rotation
      event was split into 3-17 separate "jumps" instead of the one it is. Fixed by adding
      `checks._bridge_sustained_motion_gaps`, called from `check_smoothness` right after
      gimbal-lock-pair suppression: bridges a gap of up to `Config.smoothness_ramp_gap_frames`
      (10, new) frames between two big-step frames on the *same dim*, but only when the
      step's sign doesn't change across the gap, so two genuinely separate, oppositely-
      signed excursions close together are never merged. Bridging runs on a separate copy
      of `big` used only for run-counting; the existing single-frame-glitch/"spike"
      detection still runs on the original, un-bridged frames, so a bridged (originally
      below-threshold) frame can't be misread as a brand-new reversal glitch (an early
      version of this fix that bridged before spike detection did exactly that, replacing
      every fixed episode's jump flags with a pile of spurious spike flags instead --
      caught by re-running the real dataset before committing). New
      `tests/test_checks.py::test_smoothness_bridges_short_gaps_in_a_sustained_ramp` builds
      a 122-episode synthetic dataset by hand (120 clean episodes, one episode with a
      continuous rotation whose per-frame step alternates big/small -- same net direction
      throughout -- and one episode with two genuinely separate single-frame jumps 40
      frames apart) and asserts the noisy-ramp episode gets exactly 1 jump (not 10) while
      the two-jump episode still gets 2 and every clean episode stays silent; fails without
      this change (confirmed via `git stash` on just `src/demoqc/checks.py` -- the
      noisy-ramp episode asserts `10 == 1`, reproducing the real dataset's fragmentation
      exactly). Validated on the real dataset: `demoqc score
      RoboCOIN/Galbot_G1_load_floor_trash_3 --max-episodes 20` went from mean 89.8 (median
      92.5, `smoothness` x14, several episodes at 7-24 jumps) to mean 90.8 (median 95.0,
      same 14 episodes still flagged -- this fix doesn't claim the remaining jumps are false
      positives, only that fragmented sub-runs of one event shouldn't each count separately
      -- but with much smaller, more accurate per-episode counts, e.g. one episode's 24
      jumps -> 4 real contiguous turns). Also re-ran `zekaiwang/trex_dataset`
      (`--max-episodes 50`, the original sustained-ramp fix's own validation dataset): mean
      95.2 -> 97.3, same 19 episodes still flagged `smoothness`, with 11 of those 19 getting
      further-reduced jump counts (e.g. episode 12's already-reduced 8 -> 2) -- this fix is
      a direct, narrower extension of that one, not a different mechanism. Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and the other previously-fixed
      smoothness datasets (`lerobot/aloha_static_battery`,
      `RoboCOIN/Agilex_Cobot_Magic_heat_burger`, `RoboCOIN/Agilex_Cobot_Magic_place_towel_flat`,
      `allenai/MolmoAct2-BimanualYAM-Dataset`) and got byte-identical mean scores and flag
      counts to every prior Log entry on all nine, confirming this is a no-op whenever a
      dataset has no same-dim, same-direction gap to bridge.
      Follow-up: the same dataset's `torso_joint_2/4/5_rad` and `head_joint_1/2_rad` dims
      are a *different* defect (same `_exclude_noise_dominated_dims` cross-dim-outlier
      pattern already tracked as a follow-up on `RoboCOIN/AI2_Alphabot_2_insert_water_pipe`
      above, just with a less extreme step_p99 z-score here too, 1.14-2.08) -- scattered
      single-frame noise blips on a barely-used joint, not a sustained ramp, so gap-bridging
      doesn't help them. A dim's own raw `scale` (not just its `step_p99` relative to other
      dims) is a much cleaner signal for this real dataset specifically (torso/head score_z
      4.47-7.49 vs. every genuinely driven dim's z < 3.1 using the dataset's own robust
      median/MAD of log-scale), but combining it safely with the existing step_p99-based
      exclusion, across every previously-validated dataset, needs its own session.
      Follow-up (resolved 2026-11-25): `_exclude_scale_outlier_dims` (shipped 2026-11-18,
      see below) did exclude this dataset's torso/head joints as intended, but the dataset
      stayed at mean 91.2 with the same 14 episodes flagged -- a second, unrelated defect on
      the same dataset (`base_orient_quat_w`/`quat_z`, a half-quaternion base-yaw
      representation) turned out to be the dominant remaining cause. See the new "half unit
      quaternion" fix's own Log entry for the root cause and validation numbers.

- [x] **Fix `check_smoothness` flagging a dexterous hand's finger-joint grasp as an abrupt
      action jump.** Found by running `demoqc score` against a real Hub dataset beyond the
      existing validation set (`RoboCOIN/Unitree_G1edu_u3_place_bread_1`, a Unitree G1
      humanoid with a dexterous multi-finger hand, found via `list_datasets(filter=
      "LeRobot", sort="downloads")`): 5/10 episodes carried a `smoothness` "abrupt action
      jump(s)" flag (mean score 95.0). Per-dim inspection of the flagged frames found the
      cause: this robot has no literal gripper at all -- grasping is done with a 7-joint
      dexterous hand per arm, named `left/right_hand_joint_1..7_rad`. Each finger joint
      sits at a steady open/closed setpoint for almost the whole episode (confirmed by
      printing the raw values around every flagged frame: e.g. `left_hand_joint_1_rad` held
      at exactly -1.035 for 586 frames, then one single-frame jump to -0.317 followed by a
      smooth continuation) and snaps through its own range in 1-2 frames during a
      deliberate grasp/release -- precisely the already-fixed literal-`*gripper*`-dim and
      VR-controller-`*trigger*`/`*squeeze*` pattern, just under a dexterous-hand naming
      convention `gripper_dims`' keyword match didn't cover. Fixed by adding `"hand_joint"`
      to `checks._GRIPPER_NAME_KEYWORDS` (narrower than bare `"hand"`, so a continuous
      eef/wrist pose dim incidentally named `*_hand_pos_*`/`*_hand_rot_*` isn't swept in
      too); every `*_hand_joint_*` dim is then excluded from spike/jump detection via the
      same `_exclude_gripper_dims` mechanism, and `check_gripper_chatter` now also watches
      these dims for genuine rapid open/close toggling. New
      `tests/test_checks.py::test_gripper_dims_matches_dexterous_hand_joint_names` (asserts
      `DatasetContext.build(...).gripper_dims` directly) and
      `test_smoothness_ignores_dexterous_hand_joint_snap` (the full false-positive
      reproduction, reusing the existing `_gripper_snap_dataset` fixture with its gripper
      dim renamed to `"left_hand_joint_3_rad"`) both fail without this change (confirmed via
      `git stash` on just `src/demoqc/checks.py` -- `gripper_dims == []` and every "clean"
      episode asserts `1 == 0` on `jumps`, reproducing the real dataset's false positives
      exactly). Validated on the real dataset: `demoqc score
      RoboCOIN/Unitree_G1edu_u3_place_bread_1 --max-episodes 10` went from mean 95.0
      (`smoothness` x5, every flagged frame on a `*_hand_joint_*` dim) to mean 98.0
      (`smoothness` x1) -- the one remaining flag (episode 8) is on `left_arm_joint_3/5/6`,
      a genuine fast arm motion after a mid-episode pause, confirming the fix removed only
      the hand-joint false positives and left real arm-joint jumps intact. Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores
      (97.1 / 92.9 / 92.2 / 99.2 / 95.2) to every prior Log entry, confirming this is a
      no-op whenever a dataset has no dim named with any of the four keywords.

- [x] **Fix `check_sync` flagging most of a dataset as "weak correlation" when the
      action encoding itself just never reaches a high correlation.** Found by running
      `demoqc score` against real Hub datasets beyond the existing validation set
      (`lerobot/LIBERO-Cosmos3` and `lerobot/LIBERO_10-Cosmos3`, Cosmos-rendered LIBERO
      variants found via `list_datasets(filter="LeRobot", sort="downloads")`): 8/20 and
      12/20 episodes respectively carried a `sync` "action/observation.state correlation
      is weak" flag (mean scores 96.0 and ~85.0), on datasets whose other checks looked
      clean. Per-episode inspection of every sampled episode's peak correlation (printed
      directly) found the cause: both datasets' `action` feature is an absolute target
      end-effector pose (3-D position + a 6D rotation) in a different representation/frame
      than `observation.state` (position + axis-angle) -- not a direct per-joint command --
      so the check's matched dims (position + a binary gripper) only ever reach a moderate
      correlation, confirmed directly: all 20 sampled episodes of `LIBERO-Cosmos3` landed
      in a tight 0.305-0.526 band with no separation between any "low" and "high" cluster,
      yet roughly half of them (whichever happened to fall under the fixed
      `sync_min_peak_corr` cutoff, 0.4) got flagged -- the exact fixed-absolute-threshold
      instability already fixed for `stale_state`/`length`/`ldlj_z`, just not yet extended
      to this check (confirmed this isn't a desync in the underlying demonstrations either:
      the base `lerobot/libero` dataset, presumably the same physical trajectories under a
      different, directly-trackable action encoding, carries zero `sync` flags). Fixed by
      adding `DatasetContext.sync_corr_baseline` (via the new `_sync_corr_baseline` helper,
      the dataset's own median per-episode peak correlation, `None` below 5 qualifying
      episodes): `check_sync`'s "weak correlation" flag now also requires the episode's own
      correlation to fall more than `Config.sync_corr_min_drop` (0.25, new) below that
      baseline, once one exists -- a no-op whenever the dataset's baseline is high (every
      dataset in the existing validation set), since a correlation below 0.4 against a high
      baseline always clears a 0.25 drop too. New
      `tests/test_checks.py::test_sync_weak_correlation_needs_a_material_drop_from_baseline`
      builds a 13-episode synthetic dataset by hand (12 clean episodes whose
      `observation.state` is a fixed partial mix of `action` and an unrelated motion at a
      different frequency, landing every one in a tight moderate-correlation band below the
      fixed cutoff, plus one episode with a genuinely scrambled, unrelated state -- a real
      recorder defect) and asserts every clean episode stays silent while the scrambled one
      is still flagged; fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- every clean episode asserts `'sync' not in {'sync'}`,
      reproducing the real datasets' false positives exactly). Validated on the real
      datasets: `demoqc score lerobot/LIBERO-Cosmos3 --max-episodes 20` went from mean 96.0
      (`sync` x8) to mean 100.0 (0 flags); `demoqc score lerobot/LIBERO_10-Cosmos3
      --max-episodes 20` went from `sync` x12 (plus an unrelated `length` flag) to just the
      same `length` x1 (0 `sync` flags). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace` and `masato-ka/so100_cutlery_handling_simple`, full
      datasets, no episode cap) and got byte-identical mean scores to every prior Log entry
      (97.1 / 92.9), plus `aaronsu11/so100_lego`, `shylee/so100_cube` and
      `jccj/so100_block_in_cup` at `--max-episodes 20` (none of which has ever carried a
      `sync` flag), confirming this only removes flags whose dataset-wide baseline was too
      low to make them material, not real localized desyncs.
- [x] **Fix `check_sync` printing an impossible correlation (`r=-2.00`) and a
      `RuntimeWarning` on a very short episode, and polluting the dataset's own sync
      baseline with that value.** Found by running `demoqc score` against a real Hub
      dataset beyond the existing validation set (`IPEC-COMMUNITY/kuka_lerobot`, a 10 fps
      arm dataset with many ~1s episodes, found via `list_datasets(filter="LeRobot",
      sort="downloads")`): `demoqc score IPEC-COMMUNITY/kuka_lerobot --max-episodes 20`
      printed a `RuntimeWarning: invalid value encountered in divide` from `checks.py`, and
      one episode's `sync` flag read "correlation is weak (r=-2.00)" -- a Pearson
      correlation outside the mathematically possible [-1, 1] range. Root cause:
      `check_sync`'s own guard only requires `ep.length >= 10`, but `_best_lag`'s
      velocity series (`np.diff`, one frame shorter) is then only 9 frames for an episode
      right at that floor -- too short for `_best_lag`'s own inner `len(at) < 10` floor at
      *every* lag in its ±0.5s search window, so its loop never updated the function's
      initial `best_corr = -2.0` sentinel, which leaked out unmodified as the "measured"
      peak correlation (confirmed directly: an episode with exactly 10 frames reproduces
      this with a minimal `_best_lag` call). The same sentinel was also collected by
      `_sync_corr_baseline` from every episode this short, dragging a dataset's median
      baseline toward that impossible value and risking silently suppressing the "weak
      correlation" flag on a genuinely desynced episode elsewhere in the same dataset (the
      exact mechanism the new test demonstrates). The `RuntimeWarning` was a separate,
      smaller issue in the same function: `np.where(den > 1e-9, num / den, 0.0)` still
      evaluates `num / den` (incl. `0/0`) for every element before picking a branch; fixed
      alongside this by switching to `np.divide(..., out=..., where=...)`, which never
      evaluates the division where `where` is false. Fixed by having `_best_lag` return
      `nan` for the correlation when no lag ever had enough samples, instead of leaking its
      sentinel; `check_sync` now skips the episode entirely (no metric, no flag) in that
      case, and `_sync_corr_baseline` excludes such episodes from its median instead of
      folding the sentinel in. New
      `tests/test_checks.py::test_sync_short_episode_does_not_produce_an_impossible_correlation`
      builds a 15-episode synthetic dataset by hand (8 long clean episodes establishing a
      high real baseline, 6 episodes exactly 10 frames long -- the real dataset's failure
      mode -- and one long, genuinely desynced episode) under
      `warnings.simplefilter("error", RuntimeWarning)`, and asserts every 10-frame episode
      gets no `sync_peak_corr` metric and no flag, the baseline stays high (not dragged
      toward -2.0), and the genuinely desynced episode is still caught; fails without this
      change (confirmed via `git stash` on just `src/demoqc/checks.py` -- the 10-frame
      episodes assert `'sync_peak_corr' not in metrics` and get one anyway, reproducing the
      real dataset's `r=-2.00` exactly). Validated on the real dataset: `demoqc score
      IPEC-COMMUNITY/kuka_lerobot --max-episodes 20` went from mean 95.4 (`sync` x3,
      including the impossible-value flag, plus the stray `RuntimeWarning`) to mean 95.9
      (`sync` x2, no warning) -- the one removed flag is exactly the 10-frame episode that
      previously printed `r=-2.00`; the two remaining `sync` flags (r=-0.46/-0.43 against a
      real dataset-wide baseline of 0.05) are on ordinary, longer episodes and unaffected by
      this fix. Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20` and got the same
      scores and flag counts as every prior Log entry at that subset size, plus `pytest -m
      network`, all passing -- confirming this is a no-op whenever a dataset has no episode
      this short.

- [x] **Fix `check_smoothness` flagging a quaternion sign flip as every orientation dim
      jumping by its full range at once.** Found by running `demoqc score` against a real
      Hub dataset beyond the existing validation set (`adityx23/icl-dataset`, a bimanual
      arm teleoperated via end-effector pose, found via `list_datasets(filter="LeRobot",
      sort="downloads")`): episode 12 of 20 carried an 11-spike/9-jump `smoothness` flag
      (score 55.0), and two other episodes (17, 18) each carried a single "abrupt action
      jump(s)" flag. Per-dim inspection of every flagged frame on `right_ee.qw/qx/qy/qz`
      (the dataset's `action` stores end-effector orientation as a quaternion, not Euler
      angles) found two distinct causes mixed into the same flag: episode 12's flagged
      frames are genuinely erratic jumps (confirmed directly -- the dot product between
      consecutive quaternions is near 0, meaning a real, large, unexplained orientation
      change, not a representation artifact), a true positive; episodes 17 and 18's single
      flagged frame each have a dot product of exactly -1.0 between consecutive frames --
      the textbook signature of a quaternion's double-cover property, where `q` and `-q`
      represent the *exact same* orientation, so nothing about the robot's pose actually
      changed even though all 4 raw component values flipped sign in one frame.
      `check_smoothness`'s plain per-dim diff has no notion of this representation
      ambiguity, so it read each of the 4 dims' sign flip as an independent abrupt jump
      (and the same artifact separately corrupted the episode's LDLJ jerk metric, since
      that also diffed the raw, sign-discontinuous quaternion). Fixed by adding
      `checks._quaternion_action_groups` (`DatasetContext.build`): groups of 4 action dims
      are found by feature name (a shared prefix with `qw`/`qx`/`qy`/`qz` suffixes, e.g.
      `left_ee.qw`..`left_ee.qz`), then confirmed as a real quaternion only if their
      sum-of-squares stays at 1 across the whole dataset (`Config.quaternion_norm_tol`) --
      the same "name narrows the search, data decides" approach `_angular_action_dims`
      already uses for wrapped Euler angles, so a naming coincidence with no real unit-norm
      property is rejected rather than trusted. `checks._correct_quaternion_signs`, used
      both in `DatasetContext.build`'s `step_p99` baseline and in `check_smoothness` (and
      its LDLJ segment) itself, then makes each group's sign continuous frame-to-frame:
      whenever two consecutive frames' raw dot product is negative, every frame from there
      on is flipped (cumulatively, fully vectorised via `np.cumprod` of the per-transition
      sign), which removes exactly the double-cover artifact and leaves two genuinely close
      orientations (already positive dot product) untouched. New
      `tests/test_checks.py::test_smoothness_ignores_quaternion_sign_flip` builds a small
      synthetic dataset by hand (a smoothly, continuously rotating quaternion dim group
      across several clean episodes, one episode where the sign flips outright mid-episode
      with no change in the underlying rotation, one episode with a real, unrelated jump on
      a non-quaternion joint dim) and asserts the flip episode gets zero smoothness flags
      while the real-jump episode still gets one; fails without this change (confirmed by
      temporarily forcing an empty quaternion-group list at both call sites -- the flip
      episode asserts `1 == 0` on `jumps`, reproducing the real dataset's false positive
      exactly). A second new test, `test_quaternion_action_groups_requires_unit_norm`,
      locks in the name-plus-data-validation detection directly (a second, identically-named
      group whose sum-of-squares is always 4, not 1, is rejected). Validated on the real
      dataset: `demoqc score adityx23/icl-dataset --max-episodes 20` went from mean 97.2
      (`smoothness` x4 across episodes 12/17/18) to mean 97.8 (`smoothness` x2, only
      episode 12's genuine erratic-rotation flags remain) -- the two sign-flip false
      positives are gone, the one real defect is untouched. Re-ran the full existing
      validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 /
      92.2 / 99.2 / 95.2), plus `RoboCOIN/Galbot_G1_load_floor_trash_3` (whose base
      orientation is a quaternion *pair*, not a full 4-dim group, so it never qualifies)
      and `zekaiwang/trex_dataset` (no quaternion-named dims at all) -- confirming this is
      a no-op whenever a dataset has no real unit-quaternion action group. Also ran
      `pytest -m network`: all network tests pass.

- [x] **Fix `gripper_dims` matching a continuous end-effector pose dim because "gripper"
      appears in a reference-frame qualifier, not an actuator name.** Found by running
      `demoqc score` against a real Hub dataset beyond the existing validation set
      (`unitreerobotics/G1_Dex1_Hang_Pants`, a Unitree G1 humanoid with a dexterous hand,
      found via `list_datasets(filter="LeRobot", sort="downloads")`): 9/20 episodes carried
      a `smoothness` flag (mean score 93.2), which on inspection were real, unrelated
      jumps -- but a closer look at `DatasetContext.build`'s own `gripper_dims` turned up a
      separate, silent bug: this dataset stores its end-effector pose under structured
      dotted sub-features named `action.left_ee_pose_gripper_base`/
      `action.right_ee_pose_gripper_torso` (6 dims each: `x`/`y`/`z`/`roll`/`pitch`/`yaw`,
      the pose expressed *in the gripper's own base/torso frame*, not a gripper actuator at
      all). `dataset._structured_subfeature_names` flattens these into per-dim names like
      `"left_ee_pose_gripper_base.x"`, and `gripper_dims`' bare `"gripper" in
      name.lower()` substring search matched all 24 of them purely because "gripper"
      happens to appear in the shared frame-qualifier prefix -- confirmed directly
      (`DatasetContext.build(...).gripper_dims` included dims 58-69/82-93, all 24 of them)
      that these are continuous, high-cardinality position/orientation signals (1100+
      distinct values across ~1700 frames of one episode, smoothly varying throughout, 0.1-3%
      of frames near either extreme), the opposite of every genuine gripper/trigger/squeeze
      dim in this same dataset (82-99% of frames near an extreme) or in any prior validation
      dataset. Every `gripper_dims` member has its `step_p99` set to NaN
      (`_exclude_gripper_dims`), which silently disabled spike/jump detection on all 24 of
      these dims with no visible symptom -- exactly the "silently disabled, no error"
      failure mode this tool already treats as seriously as a false positive (see the
      NaN-propagation `integrity` fix). Fixed by adding `checks._is_pose_axis_group_member`:
      a dim is excluded from the gripper-keyword match if it's one of 3+ sibling dims
      sharing a dotted prefix whose own per-axis suffixes are canonical pose axes
      (`x`/`y`/`z`/`roll`/`pitch`/`yaw`) -- the "name narrows the search, data/structure
      decides" pattern already used for angular/quaternion detection, just applied to
      `gripper_dims` for the first time. This only ever fires on a *shared*-prefix pose
      group, so a literal flat `"gripper.pos"` (SO-100/101, a single dim with no pose-axis
      siblings) and every other already-matched gripper/trigger/squeeze/hand_joint name
      (none of which happens to be one axis of a 3+ dim x/y/z/roll/pitch/yaw group) are
      unaffected. New
      `tests/test_checks.py::test_gripper_dims_excludes_ee_pose_group_named_with_a_gripper_frame_qualifier`
      (asserts `DatasetContext.build(...).gripper_dims` directly) and
      `test_smoothness_detects_a_jump_on_an_ee_pose_dim_named_with_a_gripper_frame_qualifier`
      (reusing the existing `_gripper_snap_dataset` fixture, renaming its 5 continuously-moving
      joint dims to a `x`/`y`/`z`/`roll`/`pitch` pose group sharing an
      `"ee_pose_gripper_base"` prefix, keeping its already-injected jump on dim 1) both fail
      without this change (confirmed via `git stash` on just `src/demoqc/checks.py` -- the
      first asserts `gripper_dims == [5]` and gets `[0, 1, 2, 3, 4, 5]`, the second asserts
      `jumps == 1` on the jump episode and gets `0`, reproducing the real dataset's silent
      detection gap exactly). Validated on the real dataset: `demoqc score
      unitreerobotics/G1_Dex1_Hang_Pants --max-episodes 20`/`--max-episodes 60` both
      reproduced byte-identical scores and flag counts before and after this fix (mean 93.2
      and 94.5 respectively) -- this dataset's actual pose-axis dims happen to stay smooth
      throughout every sampled episode, so the fix closes a real blind spot without
      surfacing a new flag here, consistent with the synthetic reproduction proving the gap
      is real and the fix closes it. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) plus every
      other real dataset with a literal gripper/trigger/squeeze/hand_joint dim from prior
      Log entries (`BitRobot/HIW-500-LeRobot`, `allenai/MolmoAct2-BimanualYAM-Dataset`,
      `RoboCOIN/Unitree_G1edu_u3_place_bread_1`) via `git stash` before/after and got
      byte-identical mean scores and flag counts on all eight, confirming this is a no-op
      whenever a dataset has no pose-axis group sharing a gripper-keyword prefix.
- [x] **Explain a dataset-wide-constant `action`/`observation.state` feature instead of
      leaving every episode looking like an unrelated recording failure.** Found by
      scanning ~300 real Hub datasets beyond the existing validation set
      (`list_datasets(filter="LeRobot")`, sorted by downloads and by last-modified) for
      crashes and false positives: `wake-inc/wake-egocentric-10h-sample` (an egocentric
      hand-tracking dataset) scored mean 33.3 with 15/15 episodes flagged, every one
      carrying `idle: no motion detected in the whole episode`. `meta/info.json` declares a
      real `action`/`observation.state` feature with real per-dim names
      (`u`/`v`/`d`/`qx`/`qy`/`qz`/`qw`/`grip`), and it loads fine (confirmed directly:
      `ep.action`/`ep.state` are real arrays, not `None`) -- but every single value in both
      columns, across all 15 sampled episodes, is bit-identical (`0.0`): an unpopulated
      placeholder, not real motion data (the dataset's real signal presumably lives in its
      egocentric video, which `demoqc` never reads). `check_idle`'s absolute "no motion
      detected" fallback is already designed to flag exactly this (see the
      2026-11-02 `test_frozen_action_whole_dataset_flags_no_motion` fix for
      `omkarmayekar555/robot-learning-tutorial-data`, found the same way): `_speed` already
      returns a real zero speed, not an unknown one, when every action dim is constant
      dataset-wide, so the ERROR correctly fires on every episode -- but nothing anywhere
      explained *why*, so a wall of 15 identical-looking ERRORs reads as 15 independent
      recording failures rather than one dataset-wide data-representation problem. Fixed by
      adding a `Dataset.warnings` entry in `dataset.py` (`load_dataset`), parallel to the
      existing "no action or observation.state feature" warning for the *missing*-feature
      case: when a present `action`/`observation.state` column's values are bit-identical
      across every frame of the whole dataset (not just one episode), a warning names it
      instead of leaving the cause silent. This needed the guard loosened while writing it:
      an earlier version required 2+ episodes (to avoid flagging a trivial single-episode
      test fixture), but `omkarmayekar555/robot-learning-tutorial-data` itself turned out to
      have exactly one real episode (confirmed via its own `meta/info.json`,
      `total_episodes: 1`) and genuinely exhibits this defect -- so the guard now only
      requires 2+ frames (any dataset with real data to be constant over), not 2+ episodes.
      New `tests/test_dataset.py::test_dataset_wide_constant_action_and_state_gets_a_warning`
      (3 episodes with `EpisodeSpec(frozen_action=True, seed=0)`, so every episode gets the
      exact same random draw) fails without this change (confirmed: `ds.warnings == []`
      instead of the new message). Validated on both real datasets:
      `wake-inc/wake-egocentric-10h-sample --max-episodes 15` and
      `omkarmayekar555/robot-learning-tutorial-data` (its one real episode) now both print
      the new warning with byte-identical scores to before this change (33.3 and 30.0
      respectively) -- this only explains the existing flags, it never changes them. Re-ran
      the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores and
      zero new warnings on all five, confirming this is a no-op whenever a dataset's
      action/state actually varies anywhere. Also ran `pytest -m network`: passes.
      Follow-up: the ~300-dataset scan surfaced no crashes and no other false positive in
      this heavily-fixed codebase; most "low score" datasets it found (e.g. a Isaac Sim
      rollout dataset with half its episodes aborted and half with a frozen observation
      stream, a dataset with every episode duplicated as a consecutive pair) look like real
      defects in those specific datasets, not tool bugs -- tracked here rather than acted on
      further without more evidence.
- [x] **Fix `check_smoothness` flagging an ordinary, modest base turn as an abrupt action
      jump because it's logged as a** *half* **unit quaternion.** Found by re-running
      `demoqc score` against `RoboCOIN/Galbot_G1_load_floor_trash_3` -- the same real Hub
      dataset the sustained-ramp gap-bridging fix (2026-11-16) and the scale-outlier-dim fix
      (2026-11-18) were both found on -- to check whether that second fix's own follow-up
      (torso/head joints, score_z 4.47-7.49) was now fully resolved: it was (both dims'
      `step_p99` are correctly `NaN`'d out), yet the dataset was still stuck at mean 91.2
      with the exact same 14/20 episodes flagged. Per-dim inspection of every still-flagged
      frame found a second, unrelated defect: `base_orient_quat_w`/`base_orient_quat_z`
      (the wheeled base's yaw, confirmed directly: `z**2 + w**2` is 1.0 to float precision
      on every frame of every episode) was the *sole* flagged dim on 3 of the 14 episodes
      (7, 9, 14 -- one with 17 raw "big" frames) and co-flagged alongside other dims on
      several more. Root cause: for a single-axis rotation quaternion, `w = cos(theta/2)`
      and `z = sin(theta/2)`; near `theta=0` (true for virtually this whole dataset -- "the
      robot rarely rotates its base"), `dw/dtheta` vanishes quadratically while `dz/dtheta`
      stays near its maximum, so an ordinary, smooth, modest turn moves `w` only a little in
      absolute terms -- but `w`'s own dataset-wide IQR-based `scale` is *equally* tiny for
      the same reason (confirmed directly: `scale[w]=0.0071` vs. `scale[z]=0.1154`, a 16x
      gap, for the exact same physical motion), so diffing `w` directly and normalising by
      its own scale reads the turn as a huge step relative to typical per-frame noise --
      exactly the already-fixed noise-dominated-dim pattern, except this dim is *not* noise:
      it carries a real, meaningful signal that's simply encoded non-linearly. Unlike the
      already-excluded torso/head joints, excluding `w`/`z` outright would blind the check to
      a genuine bad base-rotation recording with no equivalent coverage elsewhere (no
      `gripper_chatter`-style check exists for a base). Fixed by adding
      `checks._half_quaternion_action_groups` (`DatasetContext.build`): a pair of action dims
      named with the same `q`/`quat`+w/x/y/z suffix convention `_quaternion_action_groups`
      already uses, but with only 2 of the 4 letters present (`w` plus exactly one axis
      letter) and confirmed from the data the same "name narrows the search, data decides"
      way (sum-of-squares near 1, `Config.quaternion_norm_tol`, reused unchanged). For each
      confirmed pair, `checks._half_quaternion_step` recovers the actual rotation half-angle
      via `atan2(axis_component, w)` (linear and well-behaved everywhere, unlike either raw
      component) and takes its shortest-path circular diff (reusing `_wrap_pi`, the same
      machinery already used for wrapped Euler angles); `checks._half_quaternion_dataset_stats`
      computes this derived angle's own dataset-wide scale and 99th-percentile step the exact
      same way every other dim's are computed, and overrides both `step_p99[w]` and
      `step_p99[a]` with it (after, not instead of, the existing exclusion passes, so it
      always wins over an exclusion decision made from the misleading raw components); in
      `check_smoothness`, `checks._apply_half_quaternion_steps` makes the same substitution
      for the per-episode `step` array before spike/jump detection runs, so both dims share
      one physically meaningful, well-scaled signal instead of two mismatched ones. New
      `tests/test_checks.py::test_smoothness_ignores_ordinary_half_quaternion_turn` builds a
      62-episode synthetic dataset by hand (60 clean episodes with only tiny dataset-wide
      yaw jitter -- the base mostly not turning, as in the real dataset -- one episode with a
      modest ~6-degree perfectly smooth turn, one with a real abrupt ~86-degree
      discontinuity) and asserts the smooth-turn episode gets zero smoothness flags while
      the abrupt one still flags; fails without this change (confirmed directly: with
      `_half_quaternion_action_groups` forced to return no groups, the smooth-turn episode
      asserts `1 == 0` on `jumps`, reproducing the real dataset's false positive exactly). A
      second new test, `test_half_quaternion_action_groups_requires_unit_norm`, locks in the
      name-plus-data-validation detection directly, including that it must not also pick up
      a 4-member full-quaternion group (that's `_quaternion_action_groups`' job). Validated
      on the real dataset: `demoqc score RoboCOIN/Galbot_G1_load_floor_trash_3
      --max-episodes 20` went from mean 91.2 (`smoothness` x14) to mean 93.8 (`smoothness`
      x11) -- episodes 7, 9 and 14 (whose only flagged dim was the quaternion pair) are now
      completely clean, and every other previously-flagged episode's jump count either fell
      or stayed the same (e.g. episode 13: 5 jumps -> 1), confirming no new false negatives
      were introduced. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) plus
      `adityx23/icl-dataset` (the full-quaternion sign-flip fix's own dataset) and
      `zekaiwang/trex_dataset` and got byte-identical mean scores and flag counts to every
      prior Log entry on all seven (97.1 / 92.9 / 92.2 / 99.2 / 95.2 / 97.8 / 97.3),
      confirming this is a no-op whenever a dataset has no half-quaternion action dim pair.
      Also ran `pytest -m network`: all network tests pass.
      Follow-up: the same dataset's episodes 0/3/11/13 still carry a `base_orient_quat_z`/
      `base_vel_angular_z_rad_s` co-flag alongside real arm-joint jumps -- `base_vel_angular_z_rad_s`
      has the *exact same* dataset-wide `scale` as `base_orient_quat_z` (0.1154, confirmed
      directly), suggesting it may be a literal derivative/duplicate of the same underlying
      signal rather than an independent measurement; whether that's a second representation
      artifact worth collapsing, or just two genuinely correlated channels both correctly
      flagging the same real event, needs more evidence before acting on it.
- [x] **Cap `demoqc export`'s printed `dropped episodes` list.** Found while re-validating
      an earlier fix on a real Hub dataset (`RoboCOIN/Agilex_Cobot_Magic_heat_burger`, 819
      episodes): `demoqc export RoboCOIN/Agilex_Cobot_Magic_heat_burger --episodes 0-4
      --keep-from report.json --apply-trim -o clean_ds` printed a single
      `dropped episodes: ` line listing all 814 non-requested episode indices one by one.
      Root cause: `--episodes`/`--max-episodes` (the "scale to large datasets" workflow
      README.md documents for a "DROID-scale and up" dataset) makes `export` drop every
      episode outside the requested subset unconditionally -- correct behavior (there's
      nothing to keep for an episode that was never loaded), but `cli.py`'s
      `"dropped episodes: " + ", ".join(map(str, result.dropped))` printed the full list
      with no cap, so the exact workflow the feature exists for (narrowing a huge dataset
      down to a small subset) is also the one that floods the terminal hardest -- a
      real DROID-scale dataset (~76k episodes) scored down to a few hundred would print
      tens of thousands of comma-separated numbers. Fixed by capping the printed list at
      `cli._MAX_LISTED_DROPPED_EPISODES` (20) indices plus a `", ... and N more"` suffix
      and a `(count)` in the line itself, so the total is still visible even when the list
      isn't. New `tests/test_export.py::test_export_command_truncates_a_long_dropped_episode_list`
      (a 30-episode synthetic dataset, `--episodes 0-4`, 25 dropped) asserts the exact
      truncated line; fails without this change (confirmed: asserts the truncated line and
      gets the full untruncated 25-entry list instead). Validated on the real dataset:
      `demoqc export RoboCOIN/Agilex_Cobot_Magic_heat_burger --episodes 0-4 --keep-from
      report.json --apply-trim -o clean_ds` now prints `dropped episodes (814): 5, 6, ...,
      24, ... and 794 more` instead of all 814 numbers; `kept`/`trimmed`/warning lines and
      the exported dataset itself are byte-identical to before (this only changes what's
      printed, not what's exported). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) through
      `demoqc score` (unaffected, this change is `export`-only) and confirmed every existing
      `export` test (none of which drop more than 20 episodes) still passes unchanged,
      confirming this is a no-op whenever fewer than 21 episodes are dropped. Also ran
      `pytest -m network`: all network tests pass.

- [x] **Fix `demoqc score`/`dedupe`/`export`/`push-report` crashing with a raw Python
      traceback on a mistyped, private/gated, or unreachable Hub repo id.** Found while
      hunting for real-dataset bugs beyond the existing validation set (no unchecked item
      remained under "Next up"): running `demoqc score` against several newly-listed Hub
      datasets (`IDEAS-Lab-Northwestern/datagen-stack-*`, `sitthaveet/duolingo_to_nest_...`,
      `Pantheon-inc/DiverseUMI-sample100`, all gated/private with no token configured in
      this environment) and a deliberately mistyped repo id each dumped a full multi-frame
      `huggingface_hub`/`httpx`/`OSError` traceback to the terminal, instead of the one-line
      `demoqc: ...` error every other load failure (a bad local path, a malformed config
      file, a duplicate episode index) already prints. Root cause: `dataset.py`'s
      `_download` called `huggingface_hub.snapshot_download` with no exception handling at
      all, so `RepositoryNotFoundError`, `GatedRepoError`, `RevisionNotFoundError` and a
      plain Hub connection failure (all `OSError` subclasses, like `requests`'s own
      connection/timeout errors) propagated straight through `load_dataset` to
      `cli._load`, which only ever caught `(FileNotFoundError, ValueError)` -- exactly the
      kind of Hub-reachability failure this project's own validation workflow already
      anticipates ("If the Hugging Face Hub isn't reachable from this environment, say so
      ..."), just not yet handled gracefully by the tool itself for a *user* hitting it.
      Fixed by wrapping the `snapshot_download` call in `_download` with `except OSError`
      and re-raising as `FileNotFoundError(f"could not load {repo_id!r} from the Hugging
      Face Hub: {exc}")`, reusing the exact exception type `cli._load` already catches and
      prints as `demoqc: {exc}` -- no `cli.py` change needed, and every command built on
      `load_dataset` (`score`, `dedupe`, `export`, `push-report`) gets the fix at once. New
      `tests/test_dataset.py::test_hub_download_failure_raises_a_clean_error_not_a_raw_hub_exception`
      and `tests/test_cli.py::test_hub_download_failure_prints_a_clean_error_not_a_traceback`
      (both monkeypatch `huggingface_hub.snapshot_download` to raise a plain `OSError` with
      a Hub-style message, the same pattern `test_push.py` already uses for
      `HfApi.create_commit`) assert a clean `FileNotFoundError`/exit-2 with no `Traceback`
      in stderr; both fail without this change (confirmed via `git stash` on just
      `src/demoqc/dataset.py` -- the raw `OSError` propagates all the way through `main()`,
      reproducing the real datasets' crash exactly). Validated directly against the real
      failures: `demoqc score definitely-not-a-real-user-xyz/definitely-not-a-real-dataset-abc`
      and `demoqc score Pantheon-inc/DiverseUMI-sample100` (gated, no token) now both print a
      single `demoqc: could not load '...' from the Hugging Face Hub: ...` line and exit 2,
      instead of a traceback. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`) and
      `pytest -m network`: byte-identical mean scores to every prior Log entry (97.1 / 92.9),
      confirming this is a no-op on every load that actually succeeds.
- [x] **Fix `check_smoothness` flagging an axis-angle rotation vector's sign flip at the
      θ=π singularity as an abrupt action jump.** Found by running `demoqc score` against a
      real Hub dataset beyond the existing validation set
      (`RoboCOIN/AI2_Alphabot_2_sort_garbage_bag_and_box`, found via `list_datasets(filter=
      "LeRobot", sort="downloads")`): 6/20 episodes carried a `smoothness` "2 abrupt action
      jump(s)" flag (mean score 95.8), every one on `left_eef_rot_euler_x_rad`/`_y_rad`/
      `_z_rad` simultaneously, at exactly 2 frames per episode. Per-frame inspection of the
      raw action values found the cause: despite the `_euler_` name, these three dims are
      not independent Euler angles but an axis-angle *rotation vector* (direction = axis,
      magnitude = rotation angle in radians) -- at the flagged frames all three components
      flip sign at once (e.g. `(-2.4374, -1.8344, -0.7481)` -> `(2.4297, 1.8372, 0.7411)`)
      while their combined norm stays almost exactly π before and after (confirmed directly
      via Rodrigues' formula: the two vectors' rotation matrices agree to within 0.013, i.e.
      the end effector's real orientation barely moved). This is the standard axis-angle
      ambiguity -- a rotation by angle θ about axis `n` is the exact same rotation as θ
      about `-n` only when θ=π -- and is a different root cause from both already-fixed
      rotation-representation artifacts: unlike a gimbal-lock pair (two axes trading off
      while a third holds a near-constant combination), all three dims move together here;
      unlike a quaternion sign flip (`q`/`-q` always the same orientation, no singularity
      needed), this ambiguity only holds right at the θ=π boundary, so the correction can't
      simply free-flip the sign everywhere the way `_correct_quaternion_signs` does. Fixed
      by adding `checks._rotation_vector_groups` (`DatasetContext.build`): finds candidate
      x/y/z triples by feature-name suffix (reusing `_angular_pair_axes`' convention, now
      requiring all three axes), then confirms from the data that the group's combined norm
      never exceeds π by more than `Config.rotvec_norm_tol` and genuinely reaches within
      `Config.rotvec_pi_reach` of π somewhere in the dataset -- rejecting both a naming
      coincidence and a real per-axis Euler triple, whose combined norm has no reason to
      stay bounded by π at all. `checks._suppress_rotation_vector_flips`, called from
      `check_smoothness` right after the existing gimbal-lock-pair suppression, then clears
      a flagged frame on all three dims of a trusted group whenever both frames' own norm is
      within `Config.rotvec_pi_tol` of π *and* flipping the later frame's sign would shrink
      the raw distance between them to under `Config.rotvec_cancel_frac` of its unflipped
      value -- a frame where the vector genuinely jumps (not a sign flip) never satisfies
      this and stays flagged. New
      `tests/test_checks.py::test_smoothness_ignores_rotation_vector_sign_flip` builds a
      synthetic dataset by hand (a normal joint dim plus an x/y/z rotation-vector group held
      near `+π·axis` then flipped to `-π·axis` mid-episode, representing the same
      orientation; a second episode with a real, unrelated jump on the joint dim only) and
      asserts the flip episode gets zero smoothness flags while the genuine-jump episode is
      still flagged; fails without this change (confirmed via `git stash` on just
      `src/demoqc/checks.py` -- the flip episode asserts `1 == 0` on `jumps`, reproducing the
      real dataset's false positive exactly). Validated on the real dataset: `demoqc score
      RoboCOIN/AI2_Alphabot_2_sort_garbage_bag_and_box --max-episodes 20` went from mean 95.8
      (6/20 episodes, `smoothness` x6) to 98.8 (0 `smoothness` flags, only the pre-existing
      `idle`/`length` ones remain). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry (97.1 / 92.9 /
      92.2 / 99.2 / 95.2), plus both Euler-angle gimbal-lock datasets from that fix's own
      validation (`RoboCOIN/Agilex_Cobot_Magic_place_towel_flat`, `_heat_burger`, at
      `--max-episodes 20`: 93.6/0 `smoothness` and 94.1/1 `smoothness`, matching that fix's
      own recorded numbers), confirming this is a no-op whenever a dataset has no x/y/z
      group whose combined norm actually reaches near π. Also ran `pytest -m network`: all
      network tests pass.
- [x] **Fix `check_smoothness`/`check_gripper_chatter` not recognizing a dexterous hand's
      per-finger-name action dims as the gripper-equivalent dims they are.** Found by
      running `demoqc score` against a real Hub dataset beyond the existing validation set
      (`louis-shadow/ur10e_wuji_2_pipette_subset_noarmq_trimmed`, a UR10e arm with a
      tendon-sensed dexterous hand, found via `list_datasets(filter="LeRobot",
      sort="createdAt")`): 3/20 episodes carried a `smoothness` "abrupt action jump(s)"
      flag (mean score 99.2), on a dataset whose other checks looked clean. Per-dim
      inspection of the three flagged frames found the cause: each was frame 1 (the very
      start of the episode) on a different `hand_<finger>_S1` dim (`hand_pinky_S1`,
      `hand_thumb_S1`, `hand_middle_S1`) -- a finger segment's tendon-sensor reading
      stepping by ~0.2 (a sizeable fraction of that dim's own ~0.3 range) as the hand
      closes from its rest pose, exactly the already-fixed "steady setpoint, snaps through
      its own range in a couple of frames during a deliberate grasp" pattern
      (`_exclude_gripper_dims`/`check_gripper_chatter`), just under a per-finger-name naming
      convention (`hand_thumb_S1`..`hand_pinky_S4`, one dim per finger per sensed segment)
      instead of the already-covered per-joint-number one (`left_hand_joint_1_rad`) --
      `gripper_dims`' `_GRIPPER_NAME_KEYWORDS` match never found them, so they were invisible
      to both the exclusion and to `gripper_chatter`'s own toggle-counting. Fixed by adding
      `"hand_thumb"`, `"hand_index"`, `"hand_middle"`, `"hand_ring"` and `"hand_pinky"` to
      `_GRIPPER_NAME_KEYWORDS`, each specific enough (an eef/wrist pose dim would have to
      coincidentally be named after a finger, not just "hand") to keep the same safety
      margin the existing "hand_joint" keyword already relies on instead of bare "hand".
      New `tests/test_checks.py::test_gripper_dims_matches_dexterous_hand_finger_name_dims`
      (asserts `DatasetContext.build(...).gripper_dims` directly) and
      `test_smoothness_ignores_dexterous_hand_finger_name_snap` (the full false-positive
      reproduction, reusing the existing `_gripper_snap_dataset` fixture with its last dim
      renamed to `"hand_index_S2"`) both fail without this change (confirmed via `git
      stash` on just `src/demoqc/checks.py` -- `gripper_dims == []` and every "clean"
      episode asserts `1 == 0` on `jumps`, reproducing the real dataset's false positives
      exactly). Validated on the real dataset: `demoqc score
      louis-shadow/ur10e_wuji_2_pipette_subset_noarmq_trimmed --max-episodes 20` went from
      mean 99.2 (`smoothness` x3) to 100.0 (0 flags). Re-ran the full existing validation
      set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores to every prior Log entry (97.1 / 92.9 / 92.2 / 99.2 /
      95.2), plus every real dataset with an existing `gripper_dims` match
      (`RoboCOIN/Unitree_G1edu_u3_place_bread_1`, `BitRobot/HIW-500-LeRobot`,
      `allenai/MolmoAct2-BimanualYAM-Dataset`) reproduced its existing validated mean score
      and flag counts exactly (98.2/smoothness x1+gripper_chatter x1, 74.2/smoothness
      x23+gripper_chatter x6, 92.9/idle only), confirming this only adds a match for the
      new per-finger-name convention and is a no-op everywhere else.
- [x] **Fix `check_gripper_chatter` flagging a VR controller's trigger/squeeze command
      axis as rapid toggling when the actual gripper it drives never reacted.** Found by
      running `demoqc score` against a real Hub dataset beyond the existing validation set
      (`unitreerobotics/G1_Dex1_Arrange_Surgical_Kits`, a Unitree G1 humanoid teleoperated
      via a VR controller, found via `list_datasets(filter="LeRobot", sort="downloads")`):
      16/20 episodes carried a `gripper_chatter` flag (mean score 77.2, 8/20 below 70),
      every single one on `gripper_controls.left_trigger`/`right_trigger`/`left_squeeze`/
      `right_squeeze` -- never on `left_gripper.gripper_pos`/`right_gripper.gripper_pos`,
      the actual actuator position this dataset logs right alongside them. Printing the
      raw values around every flagged window found the cause: the trigger/squeeze axis
      snaps to a held extreme (e.g. fully squeezed) almost instantly, then dips for a
      handful of frames -- never close to the opposite extreme -- and snaps straight back,
      several times in a row, while the matching `gripper_pos` barely reacted and kept
      gliding smoothly in a single direction the whole time (confirmed directly: at one
      flagged window, `left_trigger` dipped 10.0 -> 2.78 -> 10.0 over 5 frames while
      `gripper_pos` moved by under 1.6 of its 4.5 range). `_hysteresis_state`'s debounce
      band is a fixed 15% of the dim's own episode range either side of the midpoint, so it
      only requires crossing partway toward an extreme, not reaching it -- a transmission
      glitch or the operator's finger trembling on the control, not a second deliberate
      open/close, registered as a full toggle. The actuator's own position is strictly
      more authoritative evidence of what the gripper actually did, so it should be
      preferred outright rather than merged with the noisier command axis whenever both
      are present. Fixed by adding `checks._gripper_chatter_dims`, called from
      `DatasetContext.build` right after `gripper_dims` itself: it excludes every
      `"trigger"`/`"squeeze"`-matched dim (matched on the dotted name's *last* segment, so
      a group prefix that happens to contain "gripper", like this very dataset's
      `gripper_controls.left_trigger`, doesn't itself count as an actuator reading) when
      any other `_GRIPPER_NAME_KEYWORDS` match (a literal gripper, or a dexterous hand's
      per-finger reading) is also present, falling back to every `gripper_dims` member
      when there's no such actuator dim at all (e.g. `BitRobot/HIW-500-LeRobot`, where the
      VR axis is the *only* gripper-equivalent signal, unchanged from before this fix). The
      new `gripper_chatter_dims` field is used only by `check_gripper_chatter`;
      `_exclude_gripper_dims` (smoothness) keeps using the full `gripper_dims` set, since
      excluding a noisy command axis from jump detection too is still correct regardless of
      which dim is authoritative. New
      `tests/test_checks.py::test_gripper_chatter_dims_excludes_vr_trigger_when_an_actuator_dim_exists`
      and `test_gripper_chatter_dims_falls_back_to_the_control_axis_without_an_actuator_dim`
      (both assert `DatasetContext.build(...).gripper_chatter_dims` directly) and
      `test_gripper_chatter_ignores_vr_trigger_noise_but_still_catches_real_chatter` (the
      full false-positive reproduction: a synthetic trigger dim dips 10.0 -> 3.0 four times
      within 1s alongside an undisturbed "gripper" actuator dim on one episode, a genuine
      chatter injected directly on the actuator dim via the existing `gripper_chatter_at`
      fixture on another) all fail without this change (confirmed directly -- the dim-match
      tests raise `AttributeError: 'DatasetContext' object has no attribute
      'gripper_chatter_dims'`, and the full reproduction asserts the trigger-noise episode
      is clean and instead gets `'gripper toggled 8x within 1.0s (dim 6)'`, reproducing the
      real dataset's false positive exactly; the genuine-chatter episode is unaffected
      either way). Validated on the real dataset: `demoqc score
      unitreerobotics/G1_Dex1_Arrange_Surgical_Kits --max-episodes 20` went from mean 77.2
      (8/20 below 70, `gripper_chatter` x16) to mean 86.8 (0/20 below 70, 0
      `gripper_chatter` flags) -- the real `smoothness` x19 flags on arm/torso joints are
      unaffected, confirming this only removes the one flag that was never a real
      per-episode defect. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) at their full
      episode counts and got byte-identical mean scores and flag counts to every prior Log
      entry (97.1 / 92.9 / 92.2 / 99.2 / 95.2), plus `BitRobot/HIW-500-LeRobot` (the
      trigger-only fallback case) reproduced its existing validated mean score and flag
      counts exactly (74.2, `smoothness` x23 + `gripper_chatter` x6), confirming the
      fallback path is unchanged and this is a no-op whenever a dataset has no actuator
      dim alongside a trigger/squeeze one. Also ran `pytest -m network`: all network tests
      pass.
- [x] **Fix `check_smoothness` flagging a Cartesian end-effector pose's gimbal-lock swing as
      an abrupt action jump under the "roll"/"pitch"/"yaw" naming convention.** Found while
      hunting for real-dataset bugs beyond the existing validation set (no unchecked item
      remained under "Next up"): running `demoqc score` against several newly-listed Hub
      datasets (`list_datasets(filter="LeRobot", sort="downloads")`, then `demoqc score
      --max-episodes 20`), two Unitree G1 humanoid "whole-body tracking" datasets --
      `unitreerobotics/G1_WBT_Inspire_Plastic_Box_Parts` (17/20 episodes, mean 88.7) and
      `unitreerobotics/G1_WBT_Brainco_Laundry_Basket_Washer` (17/20 episodes, mean 89.3) --
      carried a `smoothness` "abrupt action jump(s)" flag dominated by one dim group each:
      `right_ee_pose_gripper_torso.yaw`/`.roll` and `right_ee_pose_gripper_base.yaw`/`.roll`
      (a Cartesian end-effector pose relative to the torso/base, logged alongside the same
      motion's joint-space `right_arm.*` dims). Per-frame inspection of the flagged frames
      found the already-fixed `_angular_pair_axes` gimbal-lock pattern exactly (2026-11-11,
      found on `RoboCOIN/Agilex_Cobot_Magic_place_towel_flat`): at every flagged frame,
      `.pitch` sits near its own +-pi/2 singularity (e.g. -1.44, -1.21, -1.35 rad) while
      `.roll` and `.yaw` individually swing by 0.3-0.7 rad in one frame, yet `roll + yaw` (or
      `roll - yaw`, sign-convention dependent) moves by under 0.1 rad -- confirmed directly on
      every flagged frame of both datasets -- i.e. the real orientation barely changed. Root
      cause: `_angular_pair_axes` only matches the `<prefix>_x_rad`/`<prefix>_z_rad` naming
      convention (`_AXIS_SUFFIX = re.compile(r"^(.+)_([a-zA-Z])_rad$")`), so a dim named with
      the equally common aerospace/robotics "roll"/"pitch"/"yaw" words instead of bare axis
      letters never matched at all, and the gimbal-lock suppression that already exists for
      this exact artifact never ran on these dims. Fixed by adding `checks._axis_suffix`, a
      small wrapper tried by `_angular_pair_axes` that falls back to a new
      `_RPY_SUFFIX = re.compile(r"^(.+)[._](roll|pitch|yaw)$", re.IGNORECASE)` (mapping
      roll/pitch/yaw to x/y/z, the standard convention, confirmed correct by the data: it's
      `.pitch`, the "y" axis, that sits near the singularity in both real datasets) whenever
      the `_rad`-suffixed convention doesn't match; `_rotation_vector_groups` is intentionally
      left on the narrower `_AXIS_SUFFIX`-only match, since a dataset naming a literal
      axis-angle rotation vector "roll"/"pitch"/"yaw" (words that specifically imply
      independent Euler angles) would be a real naming contradiction, not a convention this
      fix should extend to. New `tests/test_checks.py::test_angular_pair_axes_matches_roll_pitch_yaw_naming`
      (a direct `_angular_pair_axes` assertion) and
      `test_smoothness_ignores_gimbal_lock_pair_cancellation_with_roll_pitch_yaw_names` (the
      full false-positive reproduction, mirroring the existing `_gimbal_lock_dataset` fixture
      with `.roll`/`.yaw` dotted names instead of `_x_rad`/`_z_rad`) both fail without this
      change (confirmed via `git stash` on just `src/demoqc/checks.py` -- the direct test gets
      `[]` instead of `[(0, 2)]`, and the full reproduction asserts `1 == 0` on `jumps`,
      reproducing the real datasets' false positive exactly). Validated on the real datasets:
      `demoqc score unitreerobotics/G1_WBT_Inspire_Plastic_Box_Parts --max-episodes 20` went
      from mean 88.7 (`smoothness` x17) to mean 89.7 (`smoothness` x16); `demoqc score
      unitreerobotics/G1_WBT_Brainco_Laundry_Basket_Washer --max-episodes 20` went from mean
      89.3 (`smoothness` x17, `idle` x2) to mean 91.8 (`smoothness` x15, `idle` x2) -- a third
      real dataset found in the same scan, `unitreerobotics/G1_WBT_Brainco_Collect_Plates_Into_Dishwasher`,
      and a fourth, `unitreerobotics/G1_Dex1_Fasten_The_Belt_To_The_Pants` (flagged on
      genuinely different dims -- duplicated `lower_body.*`/`left_leg.*`/`right_leg.*` leg
      joints, not a pose dim -- tracked as a follow-up below, not touched by this fix),
      reproduced byte-identical mean scores and flag counts before/after (96.3/`smoothness`
      x11 and 85.5/`smoothness` x19), confirming this only removes the one artifact it
      targets. Re-ran the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) plus every dataset from the original
      gimbal-lock, rotation-vector and quaternion-sign-flip fixes
      (`RoboCOIN/Agilex_Cobot_Magic_place_towel_flat`, `_heat_burger`,
      `RoboCOIN/AI2_Alphabot_2_sort_garbage_bag_and_box`,
      `RoboCOIN/Galbot_G1_load_floor_trash_3`, `adityx23/icl-dataset`) and got byte-identical
      mean scores and flag counts to every prior Log entry on all ten (97.1 / 92.9 / 92.2 /
      99.2 / 95.2 / 93.6 / 94.1 / 98.8 / 93.8 / 97.8), confirming this is a no-op whenever a
      dataset has no roll/pitch/yaw-named dim pair to begin with. Also ran `pytest -m
      network`: all network tests pass.
      Follow-up: `unitreerobotics/G1_Dex1_Fasten_The_Belt_To_The_Pants` (85.5, `smoothness`
      x19/20 episodes) and several other Unitree G1 "whole-body tracking"/"Dex1" datasets
      scanned in the same session (`G1_Dex1_Hang_To_Dry_Socks`, `G1_Dex1_Wipe_Table`,
      `G1_WBT_Brainco_Collect_Plates_Into_Dishwasher`) still carry real-looking `smoothness`
      jumps on their `lower_body.*`/`left_leg.*`/`right_leg.*` (hip/knee/ankle) joints --
      confirmed the dataset logs the *same* leg-joint values twice under two different
      feature-group prefixes (`lower_body.left_hip_yaw` and `left_leg.hip_yaw` are
      byte-identical throughout), but the jump counts and locations vary episode-to-episode
      (3-12 per episode, no consistent dataset-wide pattern the way every previously-fixed
      artifact showed), consistent with genuine balance-controller jerkiness on this
      humanoid's legs rather than a representation artifact -- needs more real-dataset
      evidence (or a teleop-domain explanation for why a stationary bimanual task's legs
      move abruptly at all) before treating it as a tool bug.
- [x] **Fix `demoqc score`/`dedupe` silently misattributing frames (and losing whole
      episodes outright under `--max-episodes`/`--episodes`) when a v2.x dataset's
      per-episode file has an `episode_index` column that disagrees with its own
      filename.** Found by scanning real Hub datasets beyond the existing validation set
      (`list_datasets(filter="LeRobot", sort="downloads")`, then `demoqc score
      --max-episodes 20` on each): `jchandru08/so100_press_red_button` (a real SO-100
      community dataset, 29 episodes) carried 3 `metadata` ERROR flags ("metadata says N
      frames, data has M") on 3 of the 20 requested episodes, and loaded only 18 of the 20
      requested episodes outright -- 2 vanished with no error at all. Root cause: this
      dataset's recording tool had deleted some bad takes partway through recording and
      renumbered the remaining per-episode files and `meta/episodes.jsonl` entries
      contiguously (files/metadata both run 0..28), but never rewrote the stale,
      pre-deletion `episode_index` values baked into each file's own rows (confirmed
      directly: `episode_000014.parquet`'s own `episode_index` column reads `16` in every
      row, `episode_000015.parquet` reads `17`, and so on with a growing +2/+3 offset
      further into the file). `_read_frames` grouped frames by that stale column instead of
      the filename -- the whole point of being "format-agnostic across v2.x/v3.0 layouts"
      per this file's own docstring -- so file 14's frames landed in the group for episode
      16 (clobbering episode 16's own, correct frames with the wrong ones and leaving
      episode 14 with none), while `_resolve_episodes`' `want`-filtering silently dropped
      any file whose internal value fell outside the requested range, explaining the 2
      missing episodes under `--max-episodes 20` (their real position was inside the
      window, but their stale internal value wasn't). Fixed by having `_read_frames` treat
      the filename as authoritative for a v2.x file: when `episode_{idx:06d}.parquet`'s own
      `episode_index` column doesn't match `idx`, every row's value is overwritten to `idx`
      before concatenation -- the same assumption `_needed_data_filenames` already makes
      for narrowing (it builds candidate filenames directly from the *requested* indices,
      never consulting the files' own content), and the same thing `meta/episodes.jsonl`,
      episode-stats and video paths are all keyed on. `Dataset.warnings` gains an entry
      naming the corrected files when this fires, so a dataset with this defect isn't
      silently "fixed" with no explanation. New
      `tests/test_dataset.py::test_stale_v2x_episode_index_uses_the_filename_instead` (a new
      `stale_v2x_episode_index` dict param on `tests/conftest.py`'s `write_dataset`/
      `make_dataset` writes two of five v2.x episode files with a different internal
      `episode_index` than their filename, reproducing the real dataset's exact shape) 
      asserts all 5 episodes load with the right index and length and the warning names the
      corrected files; fails without this change (confirmed via `git stash` on just
      `src/demoqc/dataset.py` -- asserts `[0, 1, 2, 3, 4]` and gets `[0, 1, 2, 7, 8]`,
      reproducing the real dataset's episode-loss exactly). Validated on the real dataset:
      `demoqc score jchandru08/so100_press_red_button --max-episodes 20` went from mean
      score computed over only 18/20 episodes with 3 `metadata` ERROR flags (effectively
      53.3 once the 2 silently-dropped episodes are counted as failures) to mean 99.4 over
      the correct 20/20 episodes, 0 `metadata` flags, plus a `demoqc: warning: 6 data
      file(s) had an episode_index column that disagreed with their own filename...`
      message naming exactly the affected files; the full, uncapped 29-episode load also
      now returns all 29 episodes with every `meta_length == length`. Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores and
      flag counts to the most recent prior Log entries on all five (97.0 / 94.6 / 89.3 /
      99.9 / 95.3), confirming this is a no-op whenever a v2.x dataset's files already agree
      with their own filenames. Also ran `pytest -m network`: all network tests pass.
- [x] **Name the file when a dataset's own metadata is invalid JSON.** Found by scanning
      real Hub datasets beyond the existing validation set (`list_datasets(filter="LeRobot",
      sort="downloads")`, then `demoqc score --max-episodes 20` on each):
      `TrossenRoboticsCommunity/trossen_ai_stationary_handover_cube` raised `demoqc:
      Expecting ',' delimiter: line 4 column 5 (char 71)` and nothing else. Root cause:
      its `meta/info.json` is missing a comma between `"trossen_subversion": "v1.0"` and
      `"robot_type": ...` -- genuinely invalid JSON, not something `demoqc` can repair --
      but `dataset.py` called `json.loads` directly at four sites (`meta/info.json`,
      `meta/episodes.jsonl`, `meta/episodes_stats.jsonl`, `meta/tasks.jsonl`) with no
      `try`/`except`, so the bare `json.JSONDecodeError` (a `ValueError` subclass, so it
      was already caught by the CLI's generic load-error handler and printed as a clean
      one-liner, exit code 2 -- no traceback) carried nothing to say which file, or even
      which dataset, was broken. Fixed by adding `dataset._read_json`/`_read_jsonl`
      (`json.loads` wrapped in a `try`/`except json.JSONDecodeError` that re-raises a
      `ValueError` naming the exact file path alongside the original parser message) and
      routing all four call sites through them, the same "say why, name the file" pattern
      already used for a mistyped/unreachable Hub repo id and a stale v2.x `episode_index`.
      New `tests/test_dataset.py::test_malformed_info_json_names_the_file`,
      `test_malformed_v2x_episodes_jsonl_names_the_file`,
      `test_malformed_v2x_episodes_stats_jsonl_names_the_file` and
      `test_malformed_v2x_tasks_jsonl_names_the_file` (each corrupts one metadata file of a
      synthetic dataset from `tests/conftest.py`'s `make_dataset` into invalid JSON) all
      fail without this change (confirmed via `git stash` on just `src/demoqc/dataset.py` --
      each gets a bare `Expecting ','...`/`Expecting value...` message with no file name,
      not matching the new `<file>: invalid JSON` pattern). Validated on the real dataset:
      `demoqc score TrossenRoboticsCommunity/trossen_ai_stationary_handover_cube
      --max-episodes 5` now prints `demoqc: .../meta/info.json: invalid JSON (Expecting ','
      delimiter: line 4 column 5 (char 71))`, exit code 2 preserved. Re-ran the full
      existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got byte-identical mean scores and
      flag counts to every prior Log entry on all five (97.1 / 92.9 / 92.2 / 99.2 / 95.2),
      confirming this is a no-op whenever a dataset's own metadata is valid JSON. Also ran
      `pytest -m network`: all network tests pass.
- [x] **Fix `check_gripper_chatter` flagging a frozen, unused bimanual side's gripper dim
      as rapid toggling.** Found by scanning real Hub datasets beyond the existing
      validation set (`list_datasets(filter="LeRobot", sort="downloads")`, then `demoqc
      score --max-episodes 20` on each): `RoboCOIN/AI2_Alphabot_2_pick_stirring_rod` (a
      single-arm task on a dual-arm robot, mean score 89.7) carried a `gripper_chatter`
      flag on 13/20 episodes, every single one on `left_gripper_open` (never on
      `right_gripper_open`, the arm actually doing the pick). Direct inspection of the raw
      values found the cause: `left_gripper_open` never leaves `{1004, 1005}` across any
      of the 20 episodes loaded -- pure sensor-quantization noise on a gripper this task
      never actuates -- while `right_gripper_open` ranges over 61-1004 with 400+ distinct
      values. Root cause: `check_gripper_chatter`'s per-episode "barely moved" exclusion
      (`span < gripper_active_frac * ctx.action_scale[dim]`) compares an episode's own
      value span against *this same dim's own* dataset-wide robust scale -- which
      degenerates for a dim whose entire range *is* its own noise floor: the dataset-wide
      scale (0.102, a raw-value std dominated entirely by the rare 1004/1005 flips) ends
      up on the same tiny order as the noise itself, so every episode's minimum-possible
      nonzero span (1.0, since it contains at least one 1004 and one 1005 frame) always
      clears the threshold -- no value of `gripper_active_frac` fixes this, since the
      comparison is self-referential. `_unused_side_dims` (2026-11-25, built for the
      matching frozen arm/eef dims on this exact dataset family) already correctly
      identifies `left_gripper_open` as unused (its scale sits ~6800x below
      `right_gripper_open`'s, confirmed directly, the same signature as the other frozen
      "left_*" dims), but `check_gripper_chatter` never consulted it -- only `step_p99`
      did. Fixed by filtering `ctx.gripper_chatter_dims` to drop any dim in
      `unused_side_dims`, computed once in `DatasetContext.build` right alongside the
      existing `step_p99` exclusion. New
      `tests/test_checks.py::test_gripper_chatter_ignores_a_frozen_unused_side_gripper_but_still_catches_real_chatter`
      (a bimanual synthetic dataset: the existing 6 action dims renamed `right_*` with one
      episode's `gripper` given real injected chatter, plus 5 new frozen `left_*` dims
      including a `left_gripper` with isolated single-frame quantization-style blips)
      fails without this change (confirmed via `git stash` on just `src/demoqc/checks.py`
      -- asserts `gripper_chatter` doesn't fire on any episode but `left_gripper`'s noise
      flags 11 of the 12). Validated on the real dataset: `demoqc score
      RoboCOIN/AI2_Alphabot_2_pick_stirring_rod --max-episodes 20` went from mean 89.7
      (`gripper_chatter` x13, `smoothness` x5) to mean 98.5 (`smoothness` x5, 0
      `gripper_chatter` flags) -- every removed flag was on `left_gripper_open`, the
      genuine `smoothness` flags are untouched. Re-ran `RoboCOIN/AI2_Alphabot_2_package_fruit`,
      `_stamp_document`, `_insert_water_pipe` and `_sort_garbage_bag_and_box` (the other
      datasets `_unused_side_dims` was built/validated on) and got the same mean
      scores/flag counts as before this change on all four (98.2 / 100.0 / 99.1 / 98.8, no
      `gripper_chatter` flags either before or after), confirming this only removes the one
      artifact it targets. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry on all five
      (97.1 / 92.9 / 92.2 / 99.2 / 95.2), confirming this is a no-op whenever a dataset has
      no unused-side gripper dim. Also ran `pytest -m network`: all network tests pass.
- [x] **Fix the duplicate-dim dedup reporting several unrelated, always-unpopulated
      placeholder dims as "duplicating" each other.** Found by scanning real Hub datasets
      beyond the existing validation set (`list_datasets(filter="LeRobot",
      sort="downloads")`, then `demoqc score --max-episodes 20` on each):
      `Hannibal52Barca/icl-dataset-joint-space` and `icl-dataset-end-effector-space` (a
      bimanual arm teleop dataset) printed `demoqc: warning: action: 3 structured
      sub-feature dim(s) duplicate another dim's values and were dropped (base_vel.vy same
      as base_vel.vx, base_vel.omega same as base_vel.vx, lift_cmd.lift_cmd same as
      base_vel.vx)`. Direct inspection of the raw values found the cause: this robot has no
      wheeled base or lift mechanism, so `action.base_vel`'s `vx`/`vy`/`omega` and the
      separate `action.lift_cmd` are four physically unrelated, never-populated placeholder
      dims that are all held at a constant 0.0 across every frame of every episode loaded
      (confirmed directly) -- not a signal duplicated under a second, mislabeled name like
      the two real cases `_dedupe_duplicate_columns` was built for (`RoboCOIN/
      Galbot_G1_load_floor_trash_3`'s `base_pos`/`base_vel` and `unitreerobotics/
      G1_Dex1_...`'s `lower_body`/`left_leg`+`right_leg`), where a genuinely varying signal
      is recorded twice. `_dedupe_duplicate_columns` only compared raw values for equality,
      with no notion that a dim with zero variance at all matches *any* other zero-variance
      dim trivially and tells you nothing about a duplicated signal -- the same false-cause
      problem this file's `camera`/placeholder-feature fixes already solved at the
      whole-camera/whole-feature level, just not yet for one dim among several normal ones.
      Re-checking `unitreerobotics/G1_Dex1_Arrange_Surgical_Kits` (already in the validation
      set for the structured-dedup fix) found the same conflation already baked into an
      existing Log entry: its 20 dropped dims lumped 13 genuine duplicated leg joints
      together with 7 `pivot`/`base_command` dims the Log entry's own prose called out as
      "unused, always-zero dims on this dataset" -- the tool's warning never reflected that
      distinction. Fixed by having `_dedupe_duplicate_columns` classify a dropped dim
      separately when it (and, necessarily, its match) never varies (`np.ptp(...) == 0`)
      across the loaded data, returning two lists instead of one; both call sites
      (structured sub-feature and literal) now emit a `"N dim(s) never vary and were dropped
      as unused placeholders (...)"` warning for that group, alongside the existing
      `"duplicate another dim's values"` warning for any genuinely varying duplicates in the
      same batch -- both still dropped the same way (an always-constant dim adds nothing to
      keep around), only the explanation changes. New
      `tests/test_dataset.py::test_placeholder_duplicate_dims_are_dropped_as_unused_not_duplicates`
      (a new `placeholder_duplicate_dim` flag on `tests/conftest.py`'s `write_dataset` appends
      two constant-zero dims, `unused_a`/`unused_b`, to both the literal `action` and
      `observation.state` arrays, reproducing the real dataset's shape) fails without this
      change (confirmed via `git stash` on just `src/demoqc/dataset.py` -- asserts the
      "never vary...placeholders" message and gets the old "duplicate another dim's values"
      one instead). Validated on the real datasets: `demoqc score
      Hannibal52Barca/icl-dataset-joint-space --max-episodes 20` now prints `demoqc: warning:
      action: 3 structured sub-feature dim(s) never vary and were dropped as unused
      placeholders (base_vel.vy, base_vel.omega, lift_cmd.lift_cmd)`, mean score and flag
      counts unchanged (96.1, `smoothness` x5); `icl-dataset-end-effector-space` likewise
      unchanged (97.8, `smoothness` x2). Re-ran `unitreerobotics/G1_Dex1_Arrange_Surgical_Kits
      --max-episodes 20`: the warning now correctly splits into a 13-dim "duplicate" warning
      (the genuine leg-joint duplicates) and a separate 7-dim "unused placeholders" warning
      (`pivot.vy, pivot.angle_z, pivot.pivot_3, pivot.pivot_5, base_command.vx, +2 more`),
      mean score and flag counts unchanged (86.8). Re-ran
      `RoboCOIN/Galbot_G1_load_floor_trash_3` and `RoboCOIN/Leju_Kuavo_4_sensor_card_swiping_17`
      (a new real dataset found in the same scan with 8 genuine duplicate per-finger dims per
      feature) to confirm genuinely varying duplicates still print the original "duplicate"
      wording unchanged: both byte-identical to their prior/expected scores (93.8;
      96.2, `smoothness` x7 + `gripper_chatter` x1). Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts to every prior Log entry on all five
      (97.1 / 92.9 / 92.2 / 99.2 / 95.2), confirming this is a no-op whenever a dataset has no
      always-constant dim coinciding with another. Also ran `pytest -m network`: all network
      tests pass.
- [x] **Fix `action_names`/`state_names` silently keeping a length-mismatched `names` list
      instead of falling back to `None`.** Found by scanning real Hub datasets beyond the
      existing validation set (`list_datasets(filter="LeRobot", sort="downloads")`, then
      `demoqc score --max-episodes 20` on each): `Voxel51/tavis-head-gr1t2-800ep` (a GR1
      humanoid head dataset) declares `action` shape `[19]` in `meta/info.json` with
      `names: ["env", "actions"]` -- 2 entries, not a real per-dim names list at all -- and
      `observation.state` shape `[44]` with `names: ["height", "width", "channels"]`, the
      same shape. `tavis-benchmark/tavis-head-gr1t2` (same dataset family) carries the
      identical malformed shape. Root cause: `load_dataset`'s literal-feature loop already
      checks `arr.shape[1] != len(names)` before deduping a feature's dims ("names length
      disagrees with the actual data; don't guess"), but on a mismatch it only `continue`d,
      leaving the original, mismatched `literal_names[col]` in place for the final
      `action_names`/`state_names` assignment at the end of `load_dataset` -- unlike
      `_structured_subfeature_names` (added 2026-11-14), which already falls back to
      numbered names for exactly this same shape-mismatch case on a *structured*
      sub-feature. Every name-based lookup in `checks.py` (`gripper_dims`,
      `_match_sync_dims`, `_angular_pair_axes`, `_quaternion_action_groups`,
      `_rotation_vector_groups`, `_unused_side_dims`, `_half_quaternion_action_groups`) then
      silently zipped these few wrong-but-real-looking names against only the *first* couple
      of dims of a much wider action/state array instead of leaving every dim unnamed, the
      same misalignment risk already fixed for grouped/wrapped `names` shapes -- a real risk
      of under-covering gripper/quaternion/angular-pair detection, or (on a dataset where a
      truncated name coincidentally matches a keyword like "gripper" at the wrong dim index)
      misattributing it to the wrong physical dim. Fixed by setting `literal_names[col] =
      None` on the same mismatch check, so the final assignment degrades exactly the way it
      already does for a dataset with no `names` metadata at all, rather than guessing. New
      `tests/test_dataset.py::test_mismatched_length_feature_names_are_dropped_not_misaligned`
      (a new `truncated_names` flag on `tests/conftest.py`'s `write_dataset` writes a
      2-element `names` list for a 6-dim action/state feature, reproducing the real
      dataset's shape) fails without this change (confirmed via `git stash` on just
      `src/demoqc/dataset.py` -- asserts `ds.action_names is None` and gets
      `['joint_0', 'joint_1']` instead, the first two real names misapplied to a 6-dim
      array). Validated on the real dataset: `demoqc score Voxel51/tavis-head-gr1t2-800ep
      --max-episodes 20` now loads with `ds.action_names`/`ds.state_names` both `None`
      (previously the mismatched 2/3-element lists); mean score and flag counts are
      unchanged (90.3, `smoothness` x23), since none of this dataset's truncated names
      happen to match a keyword any check acts on -- a correctness fix for the underlying
      risk, not a false-positive fix for this specific dataset. Also checked
      `tavis-benchmark/tavis-head-gr1t2` (same family): `action_names`/`state_names` both
      `None` there too. Re-ran the full existing validation set
      (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
      `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and got
      byte-identical mean scores and flag counts before/after this change on all five
      (97.0 / 94.6 / 89.3 / 99.9 / 95.3 -- these differ from the most recent prior Log
      entry's 97.1 / 92.9 / 92.2 / 99.2 / 95.2 because the real Hub datasets themselves have
      drifted since that entry, confirmed identical with this change stashed out too, not a
      regression from this fix), confirming this is a no-op whenever a dataset's `names`
      list already matches its declared shape. Also ran `pytest -m network`: all network
      tests pass.

- 2026-12-15: Fixed `demoqc dedupe`'s near-duplicate comparison raw-interpolating across a
  wrapped-angle action dim's +-pi crossing instead of unwrapping it first, which could push
  a genuine near-duplicate pair's distance above the dataset's own threshold (a false
  negative) whenever their shared motion crosses the wrap boundary a few frames apart.
  Validated on `RoboCOIN/Agilex_Cobot_Magic_heat_burger` (nearest-neighbor distances shift
  as expected; no duplicates in this particular dataset either way) and the full existing
  validation set (byte-identical scores/flags on all five). See "Next up" for detail.

- 2026-12-16: Fixed `check_smoothness`'s "jerkier than peers" (LDLJ) metric counting a
  gripper dim's deliberate open/close snap as jerk, found on the existing validation set
  itself: `shylee/so100_cube` had 8/200 episodes flagged "much jerkier than peers" purely
  because their gripper grasped twice instead of once, with the arm dims exactly as smooth
  as every other episode's. Excluding `ctx.gripper_dims` from the LDLJ segment (mirroring
  the existing jump/spike exclusion) drops `shylee/so100_cube`'s mean 99.2 -> 99.8 (8
  flags -> 0) and `jccj/so100_block_in_cup`'s mean 95.2 -> 95.8 (2 flags -> 0);
  `docs/benchmarks.md` regenerated. The other three validation datasets are unchanged.
  `pytest -m network` passes. See "Next up" for detail.

- 2026-12-24: Added `hand_cmd` to the gripper-dim name keywords, fixing `check_smoothness`
  flagging a Unitree G1 Inspire-hand `hand_cmd.hand_cmd_N` dexterous-hand command as an
  abrupt action jump. Validated on `unitreerobotics/G1_WBT_Inspire_Take_Plates_Into_Dishwasher`
  (full 300 episodes): mean 80.5 -> 95.9, `smoothness` x302 -> x164. Full existing validation
  set unchanged. See "Next up" for detail.
- [x] **Exclude the same no-usable-signal action dims from `dedupe`'s near-duplicate
      distance that `check_smoothness` already excludes from jump/spike and LDLJ-jerk
      detection.** Found scanning real Hub datasets beyond the existing validation set
      (`list_datasets(filter="LeRobot", search="syringe"/"needle"/"tactile"/...)`, scoring
      ~25 with `demoqc score --max-episodes 15/20`): `inaas/dual_needle_psm2_wrist` (a
      Unity-simulated dual-needle surgical task) carried a `duplicate` "near-duplicate of
      episode 0 (distance 9.325)" flag on episode 4, an oddly large distance for a "near"
      match -- every other real dataset's near-duplicate distances seen so far are well
      under 1. Direct inspection found the cause: two of this dataset's 9 action dims
      (near-constant position axes) have `ctx.step_p99` already `NaN` -- `check_smoothness`
      already excludes them as carrying no usable motion signal, their own frame-to-frame
      step being within noise of 0 once normalized by their equally tiny IQR-based scale --
      but `find_duplicates` divided by `ctx.action_scale` directly, filtered only by
      `np.isfinite(ctx.action_scale)` (a far narrower test: only a dim that's *exactly*
      constant dataset-wide, not just noise-dominated, ever gets `NaN`'d there). Recomputing
      this dataset's near-duplicate distances with those two dims excluded (matching
      `step_p99`'s mask) roughly halved every pairwise nearest-neighbour distance in the
      dataset (9.3-18.75 -> 4.2-6.1, confirmed directly) -- the noise floor from two
      uninformative dims was diluting the genuine relative-similarity signal the adaptive
      threshold depends on, uniformly across every pair. This is the same mechanism already
      fixed for `check_smoothness`'s LDLJ trajectory on `shylee/so100_cube` (excluding a
      gripper's deliberate snap so a second, deliberate re-grip doesn't read as "jerkier"):
      `find_duplicates` never read that exclusion either, so a gripper re-grip timing
      difference between two otherwise-identical demos can inflate their distance past the
      near-duplicate threshold too, a false negative. Fixed by intersecting
      `np.isfinite(ctx.action_scale)` with `np.isfinite(ctx.step_p99)` into one `usable_dims`
      mask before building each episode's near-duplicate vector, reusing the exact dim set
      `check_smoothness` already computes (gripper, velocity-command, unused-side,
      noise/scale-outlier, and near-constant dims) instead of recomputing or guessing a new
      one. New `tests/test_dedupe.py::test_near_duplicate_detected_despite_gripper_regrip_timing`
      (two episodes share the identical joint trajectory but differ in an incidental
      gripper re-grip, against 8 distractor episodes with genuinely different motion)
      fails without this change (confirmed via `git stash` on just `src/demoqc/dedupe.py`):
      the pair's distance (0.688) sits far above the dataset's own adaptive threshold
      (0.035) with the gripper dim included, so `find_duplicates` returns no groups at all,
      missing the pair entirely; with the fix the pair's distance drops to 0.0 (identical
      once the gripper dim is excluded) and is correctly grouped, with no spurious group on
      the genuinely unrelated distractors. Validated on the real dataset: `demoqc score
      inaas/dual_needle_psm2_wrist --max-episodes 15` lost the spurious `duplicate` flag
      entirely (mean score 89.0 -> 90.7, `duplicate` x1 -> none); `demoqc dedupe` on the
      same dataset now finds no duplicate groups, consistent with it being a set of
      genuinely distinct demos, not confirming a new, different pair instead. Re-ran
      `demoqc dedupe` on the full existing validation set (`lerobot/svla_so101_pickplace`,
      `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`,
      `shylee/so100_cube`, `jccj/so100_block_in_cup`) at `--max-episodes 20`: "no duplicate
      episodes found" on every one, unchanged, confirming this is a no-op whenever a
      dataset has no dim `check_smoothness` would otherwise exclude. `pytest -m network`
      passes.

## Needs the owner

- Publish to PyPI (needs a PyPI account and trusted-publisher setup).
- Announce on the LeRobot Discord or the Hugging Face forums once export and dedupe ship.

## Known limitations

- LeRobot writes timestamps as `frame_index / fps`, so the timing check rarely fires on
  LeRobot-recorded data. The `stale_state`, `video_sync` and `idle` checks carry most of
  the signal there.
- Scores are relative within a dataset for the smoothness and length checks. A dataset
  where every demo is bad is caught only by the absolute checks.

## Log

- 2026-10-09: v0.1.0. LeRobot v2.x/v3.0 loader (local or Hub, no videos), checks for
  timing, metadata, video_sync, idle/trim, smoothness, stale_state and length, plus
  JSON/CSV reports, the `demoqc score` CLI, CI and auto-merge. Validated on
  lerobot/svla_so101_pickplace, lerobot/pusht and 5 community SO-100 datasets.
- 2026-10-09: Added the `sync` check (action/observation.state lag via per-dim
  cross-correlation, ±0.5s window); flags a weak peak correlation or a lag that deviates
  from the dataset's median by more than 2 frames. Validated with synthetic-defect tests
  only; the Hugging Face Hub was unreachable from this environment (network policy blocks
  huggingface.co) so real-dataset validation is a follow-up.
- 2026-10-09: Added exact and near-duplicate episode detection (`src/demoqc/dedupe.py`,
  `demoqc dedupe`, `duplicate_groups` in `score`). Validated on
  lerobot/svla_so101_pickplace (50 ep), masato-ka/so100_cutlery_handling_simple (50 ep),
  aaronsu11/so100_lego (100 ep) and shylee/so100_cube (200 ep): no duplicates and no false
  positives on any of them. Synthetic tests cover exact (byte-identical) and near
  (same seed, different duration) duplicates, plus a 40-episode independent-seed check for
  false positives.
- 2026-10-09: Added `demoqc export SOURCE --keep-from report.json -o DIR` (LeRobot v3.0 only,
  `src/demoqc/export.py`). Validated on lerobot/svla_so101_pickplace (50 ep) and
  lerobot/pusht (206 ep), the only v3.0 datasets in the validation set (the so100 community
  ones are v2.1, which export rejects with a clear error). Keeping every episode reproduces
  the data and `meta/episodes` tables exactly and `stats.json` to within 3e-5 (including the
  combined video stats); dropping ~2/7 of the episodes gives contiguous indices, correct
  `dataset_from/to_index` ranges and stats that match a recomputation from the kept frames.
  All four exports load with `LeRobotDataset` from lerobot 0.6.1 (with placeholder files
  for the videos, which LeRobot checks for) and `episodes=[...]` subsets resolve correctly.
  `tests/test_export.py` covers this on synthetic data, including a 3-file layout where one
  file contains only dropped episodes; the lerobot loader test is skipped when lerobot isn't
  installed (CI doesn't install it).
- 2026-10-10: Added `demoqc export --apply-trim`, which cuts each kept episode's idle
  start/end frames per the report's `trim` suggestion, renumbers `frame_index`/`index`, shifts
  `timestamp`, and narrows the per-camera `videos/*/from_timestamp`/`to_timestamp` window by the
  same frame counts (videos are still never read, copied or re-encoded). Also fixed `length` in
  `meta/episodes` to always match the written frame count instead of only warning when it
  disagreed. Validated on lerobot/svla_so101_pickplace (50 ep, v3.0): the Hugging Face Hub was
  reachable this run. 46/50 episodes had a suggested trim; after `--apply-trim`, total frames
  dropped from 11939 to 10528 (1411 trimmed), re-scoring the export dropped `trimmable idle`
  from 71.6s/47 flags to 3.6s/3 flags (the small remainder is the check's own padding, by
  design) and mean score rose from 97.1 to 99.8 with no new flags. Verified per-episode that
  the trimmed frame count and both video-span edges exactly match `start`/`end` from the
  report. Also validated on lerobot/pusht (206 ep, v3.0, no idle episodes): `--apply-trim`
  trimmed 0 frames and the re-scored export is byte-for-byte the same report (mean 100.0, no
  flags), confirming no false positives when there is nothing to trim. The so100 community
  datasets used for earlier validation (masato-ka/so100_cutlery_handling_simple etc.) are
  v2.1, so `export` still rejects them with the existing "v2.x not implemented" error.
- 2026-10-11: Added the `gripper_chatter` check (rapid open/close toggling via feature-name
  lookup + hysteresis-debounced sliding-window toggle counting). Validated on
  lerobot/svla_so101_pickplace (50 ep, max 2 toggles/window, well under the 4-toggle
  threshold; every normal grasp is 1-2 toggles), masato-ka/so100_cutlery_handling_simple
  (50 ep) and aaronsu11/so100_lego (100 ep), both also maxing out at 2 toggles/window, and
  shylee/so100_cube (200 ep), where the gripper barely moves (0 episodes pass the active-range
  filter) — no false positives on any of them. Also ran on lerobot/pusht (206 ep, no gripper
  feature at all) to confirm the check degrades to a no-op rather than erroring when a dataset
  has no feature names or no gripper dim. Synthetic test injects a 15-frame toggle burst on one
  episode's gripper dim and checks it fires there only; confirmed the test fails with
  `KeyError` before the implementation.
- 2026-10-12: `check_sync` now matches action/observation.state dims by feature name
  (`Dataset.state_names`, newly loaded from `info["features"]["observation.state"]["names"]`)
  instead of requiring the two streams to have equal width. Previously, any dataset where
  the two streams had different widths (e.g. an extra, unmatched sensor dim on one side)
  silently disabled the sync check for every episode; a dataset where both streams had the
  same width but a different dim order would get wrong lag/correlation estimates from
  comparing unrelated dims position-by-position. Falls back to positional matching when
  either stream lacks feature names, so nothing changes for datasets without them. Two new
  synthetic tests confirm both bugs: one reorders `observation.state`'s columns relative to
  `action`'s (previously computed near-zero peak correlation for a dataset that is in fact
  tightly synced, risking a false `sync` flag; now correctly reports r>0.8), the other adds
  an action-only `force_sensor` dim with no state counterpart (previously the sync check
  produced no metrics at all; now it still detects an injected 6-frame lag). Both tests fail
  with the pre-fix code (`KeyError` / an assertion on `sync_peak_corr`). Validated on
  lerobot/svla_so101_pickplace (50 ep), masato-ka/so100_cutlery_handling_simple (50 ep) and
  aaronsu11/so100_lego (100 ep): all three have identically-ordered, identically-named
  action/state features, so matched dims are unchanged (`[0..5]`/`[0..5]`) and scores, sync
  metrics and flags are byte-for-byte the same as before this change — no regression.
- 2026-10-13: Added `demoqc score --md report.md` (`format_markdown` in `report.py`), a
  Markdown rendering of the same summary `format_summary` prints to the terminal, for
  pasting into a dataset card or a Hub/GitHub PR. Flag messages are escaped (`|` -> `\|`)
  so a stray pipe can't break a table row. Validated on lerobot/svla_so101_pickplace
  (50 ep, v3.0) and masato-ka/so100_cutlery_handling_simple (50 ep, v2.1): both render as
  clean GitHub-flavoured Markdown tables with no escaping artifacts. Skipped the
  higher-priority `push-report` item this run — no `HF_TOKEN` in this environment to create
  or validate a real Hub PR — and left a note on it pointing back to `format_markdown` as
  the body it should reuse.
- 2026-10-14: Added `--config demoqc.toml` to `demoqc score`/`demoqc dedupe`
  (`Config.from_file`/`Config.with_overrides`), overriding any subset of the threshold and
  penalty fields in `Config` so a different embodiment, fps or operator style doesn't need a
  code change. Unknown keys and wrong-typed values are rejected with an error naming the
  key. `huggingface.co` was reachable this run but there is still no `HF_TOKEN`, so
  `push-report` (which needs to open a Hub PR on someone else's dataset repo) stays blocked;
  picked this item instead. Validated on lerobot/svla_so101_pickplace (50 ep, v3.0: mean
  score 97.13 at defaults, 97.14 with a config loosening `max_idle_fraction`,
  `gripper_chatter_min_toggles` and `sync_min_peak_corr`) and
  masato-ka/so100_cutlery_handling_simple (50 ep, v2.1: 92.92 at defaults, 93.47 tuned),
  confirming thresholds actually move scores end to end and a bad config file exits 2 with a
  clear message on both. New `tests/test_config.py` (8 cases: override/validation on
  `Config` directly, TOML parsing, a synthetic gripper-chatter episode that only flags once
  `gripper_chatter_min_toggles` is lowered via config, and both CLI paths) fails on 7/8
  cases without this change.
- 2026-10-15: Added **`--disable-check NAME`** to `demoqc score` (the follow-up noted under
  the `--config` item). Lets a check that's noise for a particular dataset (no gripper but a
  jittery `sync` from an unsynced third camera clock; intentional near-identical demos that
  shouldn't count as `duplicate`) be turned off instead of fought with thresholds. Split
  `check_metadata` into `check_metadata` (episode length) and the new `check_video_sync`
  (video span) so they're independently disableable; added `checks.CHECK_NAMES` (the
  registry the original follow-up asked for, shared between `EPISODE_CHECKS` and
  `check_relative`'s own `length` flag) and threaded `disabled_checks` through
  `evaluate()`/`check_relative()`. `length` has no `EPISODE_CHECKS` entry (it's peer-only)
  and `duplicate` isn't part of `checks.py` at all (the CLI calls
  `dedupe.find_duplicates`/`flag_duplicates` separately), so both are special-cased in
  `evaluate()` and `cli._score()` respectively; disabling a check removes its metrics too,
  not just its flags. argparse `choices=CHECK_NAMES` rejects a typo'd name up front. 5 new
  tests (disabling suppresses flags+metrics on a real sync defect, the metadata/video_sync
  split stays independent, `length`'s peer-only path, the CLI's `duplicate` path, and the
  argparse rejection) all fail without this change. Validated on
  lerobot/svla_so101_pickplace (50 ep): disabling `gripper_chatter`+`sync` left
  `flags_by_check` and mean score (97.13) byte-for-byte identical to the baseline (neither
  check fires on this dataset) and left no `sync_*`/`gripper_*` metrics in the report. On
  masato-ka/so100_cutlery_handling_simple (50 ep): disabling `duplicate`+`length` dropped
  the 2 `length` flags from `flags_by_check` (`idle: 52, length: 2` -> `idle: 52`) and raised
  mean score from 92.92 to 93.32, with `duplicate_groups` empty either way (none to
  suppress) — confirms the flag removed is exactly the one disabled, nothing else moves.
- 2026-10-16: Added **`--episodes SPEC`/`--max-episodes N`** to `demoqc score`/`demoqc
  dedupe` (the roadmap's "scale to large datasets" slice 1), so trying the tool on a huge
  dataset doesn't require loading all of it first. Validated on
  masato-ka/so100_cutlery_handling_simple (50 ep, v2.1): a full `score` downloads all 54
  files (588 KiB, ~24s on this run); `--episodes 0-2` downloads only 4 meta files + 3
  episode parquet files (204 KiB, ~1.7s) and scores exactly episodes 0-2. Confirmed the
  score/metrics for those 3 episodes match a full-dataset load almost exactly (idle penalty
  6.13 vs 6.07 for episode 0) — the tiny difference is `DatasetContext`'s robust stats
  (e.g. `idle_speed`) being computed over the loaded subset rather than all 50 episodes,
  which is the documented "thresholds are relative to the dataset" behavior, not a bug;
  noted as a caveat in the README. Also validated on lerobot/svla_so101_pickplace (50 ep,
  v3.0, single data file since the dataset is smaller than one chunk): `--episodes 0-2`
  loads exactly 3 episodes; narrowing is a no-op here since there's only one file to begin
  with, which is the expected fallback, not a bug. New tests in `tests/test_dataset.py`
  corrupt the data file(s) a requested `--episodes` subset doesn't need (both v3.0
  multi-file and v2.1 per-episode-file layouts) and confirm loading still succeeds with
  exactly the requested episodes, proving those files are never opened; plus CLI spec
  parsing, `--max-episodes`, combining both, and an unknown-episode error. 10 of the 14 new
  tests fail with `TypeError`/`SystemExit` without this change (confirmed via `git stash`
  on just the implementation files).
- 2026-10-17: Added the **`camera` check** (video checks slice 1), flagging a camera
  that's near-black for an entire episode using the per-episode pixel mean/std LeRobot
  already writes to its own metadata (`meta/episodes` on v3.0, `meta/episodes_stats.jsonl`
  on v2.x) — no video file is ever downloaded or opened, so this needed no new dependency
  and the `push-report`/"benchmark" items below stayed next in line, not this. `HF_TOKEN`
  is still unset in this environment, so `push-report` stays blocked. Validated on
  lerobot/svla_so101_pickplace (50 ep, v3.0, 2 cameras), masato-ka/so100_cutlery_handling_simple
  (50 ep, v2.1, 1 camera), aaronsu11/so100_lego (100 ep, v2.1, 2 cameras) and shylee/so100_cube
  (200 ep, v2.1, 3 cameras): per-episode pixel mean/std load correctly from both metadata
  formats (confirmed by printing `Episode.camera_stats`) and no episode on any of the four
  is flagged — all real cameras here are well above the near-black threshold (lowest
  real per-episode mean seen: 0.45; lowest std: 0.14), and mean scores are unchanged from
  before this change (97.1 / 92.9 / 92.2 / 99.2). New `tests/test_checks.py::test_camera_dead`
  (parametrized over v3.0 and v2.1) injects a near-black `camera_dead` episode via a new
  `EpisodeSpec` field and `tests/conftest.py` now also writes `meta/episodes_stats.jsonl`
  for synthetic v2.x datasets (it previously wrote none, so this check's v2.x path was
  untestable); both parametrizations fail with `AssertionError` before this change. Also
  fixed a bug caught by the v3.0 test while building this: parquet round-trips the nested
  per-channel video stats as a ragged (non-rectangular) array, which `np.asarray` rejects
  with `ValueError`, so the first version of `_image_stat_scalar` silently returned `None`
  for every v3.0 episode; it now flattens the nesting recursively instead.
- 2026-10-18: Added `scripts/benchmark.py` and `docs/benchmarks.md` (the "benchmark the
  community" item). Scores a curated list of real datasets and renders a Markdown table
  (episodes, frames, mean/median score, trimmable idle, duplicate groups, top flags);
  each dataset is scored independently and a failure becomes an error row instead of
  aborting the run. Ran it end to end against all 6 datasets in `DEFAULT_REPOS`
  (lerobot/svla_so101_pickplace, lerobot/pusht, masato-ka/so100_cutlery_handling_simple,
  aaronsu11/so100_lego, shylee/so100_cube, jccj/so100_block_in_cup): all 6 scored with no
  errors and no new flags beyond what earlier validation runs already found (mean scores
  97.1/100.0/92.9/92.2/99.2/95.2), confirming the script reproduces the existing,
  already-validated numbers rather than introducing new false positives. `tests/test_benchmark.py`
  covers `score_repo` on synthetic local datasets (clean, `--max-episodes`-capped, a real
  injected idle defect, and a missing/unreadable dataset producing an error row instead of
  raising) and `format_benchmark_markdown` on both a normal and an error row, all against
  the existing `EpisodeSpec` fixtures — no network needed for the test suite.
- 2026-10-19: Added **v2.x export** (`demoqc export`'s highest-priority follow-up: most
  community datasets, including every so100 one used for validation, are v2.1, and export
  previously rejected them outright). `src/demoqc/export.py` now dispatches on
  `codebase_version`: `_export_v3` is the existing (refactored, behaviour-unchanged) v3.0 path,
  and the new `_export_v2` handles v2.x's different layout (one parquet per episode, JSONL
  episode/stats metadata instead of `meta/episodes` parquet columns) — renumbering episodes,
  rewriting `meta/episodes.jsonl` and `meta/episodes_stats.jsonl` (including each episode's own
  `index`/`episode_index` stats, which describe the new numbering), updating `meta/info.json`
  totals (`total_chunks`, `total_videos` included), and recomputing `meta/stats.json` (exact for
  tabular features, count-weighted combination of per-episode stats for video features, same as
  v3.0) when the source has one — some real datasets ship none, which export now detects and
  leaves a warning for instead of guessing. The stats-combination math was extracted into a
  shared `_combine_from_arrays` helper used by both formats, so the v3.0 behaviour is provably
  unchanged (all pre-existing v3.0 export tests still pass unmodified). This is slice 1 only: no
  `--apply-trim` yet (v2.x needs its own trim implementation; passing `--apply-trim` on a v2.x
  source now errors out clearly instead of silently misbehaving) — tracked as a new follow-up
  above. Also surfaced and documented a real correctness gap videos never need: a v2.x video
  file is named after its episode's index directly, so renumbering episodes invalidates
  `videos/`'s filenames (unlike v3.0, where chunk/file indices in `meta/episodes` still point at
  the right file); `demoqc export` now prints a warning with the exact renaming rule instead of
  the (wrong, for v2.x) "copy videos/ unchanged" message. Validated on real datasets: scoring
  and exporting masato-ka/so100_cutlery_handling_simple (50 ep, `--min-score 90`, 45 kept, no
  `meta/stats.json` in the source — export correctly warns and writes none) and re-scoring the
  export reproduced the original per-episode scores almost exactly (max diff 0.07, from
  `DatasetContext`'s robust stats over a smaller episode set, the same documented caveat as
  `--episodes`); aaronsu11/so100_lego (100 ep, `--min-score 95`, 27 kept, this dataset *does*
  ship `meta/stats.json`, with `mean`/`std`/`min`/`max`/`q01`/`q99` but no `count` key — a real-
  world stats-key variant the synthetic fixtures didn't cover, confirmed it recomputes
  correctly anyway since exact tabular recompute doesn't need `count`) — the recomputed
  `action` mean/min/max matched a direct recomputation from the exported frames, `index`/
  `episode_index` maxed out at the correct new values (14985 / 26), and `info.json`'s
  `total_videos` (54 = 27 kept episodes * 2 cameras) and `total_chunks` (1) were both right;
  also ran on shylee/so100_cube (200 ep, `--min-score 97`, 191 kept). New
  `tests/test_export.py` cases (mirroring the existing v3.0 coverage) fail without this change;
  `tests/conftest.py`'s synthetic v2.x writer also had its `data_path`/`video_path` templates
  fixed to the real v2.x convention (`episode_chunk`/`episode_index` placeholders; it had been
  silently reusing v3.0's template, untested until this export path needed it).
- 2026-10-20: Added **`--min-score N`** to `demoqc export` as an alternative to `--keep-from`
  (an export follow-up: previously every export needed a separate `demoqc score --json` run
  just to produce the keep list). `--keep-from`/`--min-score` are now a mutually exclusive,
  required argparse group; `--min-score` scores the dataset in-process at default thresholds
  (`evaluate` + duplicate detection + `build_report`, the same path `demoqc score` uses) and
  feeds the resulting keep/trim lists straight into `export_dataset`, reusing the existing
  report-derived logic via two new pure helpers (`keep_from_report_dict`/`trim_from_report_dict`
  in `src/demoqc/export.py`) that the file-based `keep_from_report`/`trim_from_report` now also
  call. `push-report` stayed blocked again this run (`HF_TOKEN` is still unset in this
  environment) even though the Hugging Face Hub itself was reachable. Validated on
  masato-ka/so100_cutlery_handling_simple (50 ep, v2.1): `export --min-score 90` and
  `export --keep-from <score --json output> --min-score 90` produced byte-for-byte identical
  output directories (`diff -rq`), both dropping the same 5 episodes. Also validated on
  lerobot/svla_so101_pickplace (50 ep, v3.0) with `--apply-trim` added: both paths trimmed the
  same 1411 idle frames and again produced byte-identical directories. New tests in
  `tests/test_export.py` (`test_export_command_min_score_matches_a_separate_score_json_run`,
  `test_export_command_requires_exactly_one_keep_source`) fail without this change (confirmed
  via `git stash` on just `src/demoqc/cli.py`/`src/demoqc/export.py`).
- 2026-10-21: Added **v2.x `--apply-trim`** (the export follow-up: v2.x is most of the real
  validation set, and `--apply-trim` previously errored out on it unconditionally, so no v2.x
  export could ever cut idle frames). `_export_v2` now accepts the same `trim` mapping as
  `_export_v3`: for each kept episode it slices the parquet rows to the suggested `[start, end)`
  range, renumbers `frame_index`/`index` and shifts `timestamp` by `start`, and rewrites
  `meta/episodes.jsonl`'s `length` to the trimmed count (this now also always matches the data
  even when a trim isn't applied, the same correctness fix `--apply-trim` made for v3.0's
  `meta/episodes` `length` on 2026-10-10). Unlike v3.0, a v2.x video file has no per-episode
  `from_timestamp`/`to_timestamp` span in its metadata to narrow -- it's simply the whole
  original episode -- so trimming only the tabular data would leave a trimmed export's (still
  uncut) video longer than its data; `demoqc export` now appends a warning to the existing
  video-renaming one spelling this out, naming the `trim` frame range from the report as what
  the video itself must be cut to. Validated on two real v2.x datasets:
  masato-ka/so100_cutlery_handling_simple (50 ep, 47/50 episodes with a suggested trim) --
  `--apply-trim` dropped total frames from 29853 to 25052 (4801 trimmed, 160.0s at 30 fps), and
  re-scoring the export gave mean score 100.0 with 0 remaining trimmable idle and no new flags;
  aaronsu11/so100_lego (100 ep, `--min-score 95`, 27 kept) -- trimmed 978 idle frames (32.6s),
  re-scoring the export gave mean score 99.75 (up from the dataset's usual ~92, per the
  2026-10-19 Log entry) with 0 remaining trimmable idle. Also re-ran the existing v3.0
  `--apply-trim` validation on lerobot/svla_so101_pickplace (50 ep) to confirm no regression:
  still 1411 frames / 47.0s trimmed, byte-identical to the 2026-10-10 numbers. New tests in
  `tests/test_export.py` (`test_v2_apply_trim_cuts_frames_shifts_timestamps_and_updates_length`,
  `test_v2_apply_trim_rejects_out_of_range_trims`, `test_v2_apply_trim_for_a_dropped_episode_is_ignored`,
  `test_v2_export_command_apply_trim_warns_about_cutting_videos`) replace the old
  "rejected with a clear message" tests and fail without this change (confirmed via `git stash`
  on just `src/demoqc/export.py`/`src/demoqc/cli.py`).
- 2026-10-22: Added **`--episodes`/`--max-episodes` to `demoqc export`** (the "scale to large
  datasets" follow-up: previously only `score`/`dedupe` could narrow a huge dataset, so trying
  `export` on one meant downloading and scoring every episode first). `cli.py`'s export
  subparser now calls the existing `_add_episode_args` helper; `_load()` already threaded
  `episodes`/`max_episodes` through to `load_dataset` for every subcommand, so no change was
  needed in `export.py` itself — episodes outside the requested subset are simply never loaded,
  so neither `--min-score` scoring nor a `--keep-from` report can keep them, and `export_dataset`
  then runs against whatever got downloaded/read for that subset. Validated on real datasets:
  `demoqc export masato-ka/so100_cutlery_handling_simple --episodes 0-4 --min-score 0 -o out`
  (v2.1) downloaded only 9 files (5 episode parquets + metadata) instead of all 54 and wrote
  exactly 5 episodes / 2981 frames, matching a direct check of the source; also ran on
  `lerobot/svla_so101_pickplace --episodes 0-9 --min-score 80` (v3.0, single data file, so no
  download savings there since everything lives in one chunk — the documented best-effort
  fallback, not a bug) and got 10 kept episodes as expected. New tests in `tests/test_export.py`
  cover `--episodes`/`--max-episodes` restricting the keepable set even with a permissive
  `--min-score`, a `--keep-from` report rejected when it doesn't match the `--episodes` subset,
  and (mirroring `test_dataset.py`'s narrowing tests) a v2.x export succeeding when the data
  files for episodes outside `--episodes` are missing entirely, simulating a Hub download that
  was itself narrowed; all 4 fail with `SystemExit`/"unrecognized arguments" before this change.
- 2026-10-23: Added **`demoqc export --copy-videos`** (the export follow-up: previously every
  export left videos untouched and printed a warning telling the user to copy/rename them by
  hand, so a cleaned v2.x export wasn't directly trainable without a manual step). For v3.0,
  `export_dataset(..., copy_videos=True)` copies the source's `videos/` directory into the
  export unchanged (file indices stay valid, same as the existing manual instructions). For
  v2.x, it copies and renames each kept episode's video file (every camera) from
  `episode_<old index>.mp4` to `episode_<new index>.mp4` using `meta/info.json`'s `video_path`
  template, replacing the old "copy this by hand" warning entirely; a trimmed v2.x export still
  warns that the copied video's content itself (not just its filename) must be cut to the
  `trim` range, since this tool copies bytes but never decodes or re-encodes video. The CLI
  rejects `--copy-videos` for a Hub source up front (`ds.repo_id is not None`), since videos are
  never downloaded by this tool and there would be nothing on disk to copy. Video bytes are
  always copied as-is (`shutil.copyfile`/`copytree`), so this needed no new dependency and
  stays in the core path. Validated on two real datasets: `masato-ka/so100_cutlery_handling_simple`
  (50 ep, v2.1, `--min-score 90` dropping 5) — a script comparing every copied, renamed video's
  bytes against the original file for its old index confirmed all 45 kept videos matched
  exactly and the 5 dropped episodes' videos were not carried over under any name; and
  `lerobot/svla_so101_pickplace` (50 ep, v3.0, `--min-score 80`, keeping all 50) — `diff -rq`
  between the source and exported `videos/` directories reported no differences. New tests in
  `tests/test_export.py` (8 cases covering the v3.0 whole-directory copy, the v2.x rename
  mapping, a missing video file producing a warning instead of a crash, both CLI paths, the
  `--apply-trim` + `--copy-videos` interaction, and the Hub-source rejection) all fail without
  this change (confirmed via `git stash` on just `src/demoqc/export.py`/`src/demoqc/cli.py`).
- 2026-10-24: Added **`demoqc export --symlink-videos`** (the `--copy-videos` follow-up: on a
  large dataset, `--copy-videos` doubles the on-disk video size, which can be prohibitive). Does
  the same job as `--copy-videos` (copy the whole `videos/` directory for v3.0 since it's
  unmodified by export; copy-and-rename each kept episode's video for v2.x) but with symlinks
  (`Path.symlink_to`, resolved to the source's absolute real path) instead of byte copies, so it
  uses no extra disk space. Mutually exclusive with `--copy-videos` at the CLI (argparse
  mutually-exclusive group) and defensively in `export_dataset` itself (`ValueError` if both are
  passed to the library function directly). Added `ExportResult.videos_symlinked` alongside the
  existing `videos_copied`, and parallel warnings (missing video file, trimmed-but-uncut v2.x
  video content) worded for symlinks. Validated on two real datasets with their actual videos
  downloaded locally (`snapshot_download`, not just the metadata+parquet this tool normally
  fetches): `masato-ka/so100_cutlery_handling_simple` (50 ep, v2.1, `--min-score 90` dropping 5)
  — `--symlink-videos` produced a 1.8 MiB export vs. 325 MiB for the same export with
  `--copy-videos`, and a script comparing every one of the 45 kept, renamed videos' bytes against
  the `--copy-videos` output found zero mismatches, confirming the symlinks resolve to the right
  (renamed) content; and `lerobot/svla_so101_pickplace` (50 ep, v3.0, `--min-score 90
  --apply-trim`) — the single `videos/` symlink resolves to the source's `videos/` directory
  exactly (`Path.resolve()` equality) and the export is 448 KiB total vs. the source's own 28 KiB
  `du` for `videos/` alone (no extra video bytes either way). New tests in `tests/test_export.py`
  (9 cases mirroring the existing `--copy-videos` coverage, plus mutual-exclusion checks at both
  the library and CLI level) fail without this change — 8/9 with `SystemExit`/`AttributeError`,
  the 9th incidentally passing either way since an unrecognized flag and a mutual-exclusion error
  both exit 2 (confirmed via `git stash` on just `src/demoqc/export.py`/`src/demoqc/cli.py`).
- 2026-10-25: Fixed a near-duplicate-detection memory bug (the `duplicate` check's own
  follow-up, which claimed the pairwise distance computation was "fine up to a few
  thousand episodes" -- it undercounted by 2-3 orders of magnitude). `find_duplicates`
  built an `(n, n, D)` broadcast intermediate (`mat[:, None] - mat[None, :]`) to get the
  `(n, n)` distance matrix, where `D` is the resample length times active action dims
  (hundreds, typically); at a "few thousand episodes" that intermediate alone is tens of
  GB, long before the actual `(n, n)` result is a problem, so `demoqc score`/`demoqc dedupe`
  would OOM on any dataset big enough for this tool's own `--episodes`/`--max-episodes`
  support to matter. `dedupe.py` now has `_pairwise_mean_sq_l2`, which computes the same
  values via the Gram-matrix identity `||a-b||^2 = ||a||^2 + ||b||^2 - 2*a.b` (one BLAS
  matrix multiply), cutting peak memory from O(n²D) to O(n²+nD) with no change to the
  result. New `tests/test_dedupe.py` cases: one checks the new helper against a brute-force
  broadcast on a small matrix (values match to 1e-6; the tiny diagonal float-cancellation
  noise never matters since the caller overwrites the diagonal with `inf` right after); the
  other uses `tracemalloc` to assert peak memory for a 300x300 input stays under 20 MB --
  confirmed the naive broadcast actually peaks at ~413 MB for the same input (measured
  directly, not estimated), and the test fails both that way and via `ImportError` on the
  unmodified module (confirmed via `git stash` on just `src/demoqc/dedupe.py`). Validated on
  all 4 real datasets in the existing validation set (lerobot/svla_so101_pickplace,
  masato-ka/so100_cutlery_handling_simple, aaronsu11/so100_lego, shylee/so100_cube): mean
  scores (97.1/92.9/92.2/99.2) and `duplicate_groups` (0 on all 4) are byte-for-byte
  unchanged from the existing validated numbers, confirming the optimization changed no
  output.
- 2026-10-26: Added the **`video_freeze` check** (`--decode-video`, the `camera` check's
  highest-priority follow-up: it only ever reads LeRobot's own per-episode pixel mean/std,
  so a camera that goes black or a video that fails to decode *partway through* an episode
  -- a loose cable, a brief occlusion, a corrupted download -- averages out across the whole
  episode and is invisible to it). New optional `demoqc[video]` extra (`av`/PyAV, lazily
  imported only when `--decode-video` is passed and never touched by the default code
  path) and `src/demoqc/video.py`: samples up to 20 evenly-spaced frames per camera,
  downscaled to grayscale, and flags a contiguous near-black run covering >=15% of the
  samples (`video_dark_run_min_frac` in `Config`), or a file that raises on decode at all,
  as a decode error. Skips a camera the (cheaper, metadata-only) `camera` check already
  flagged dead for the whole episode, so the same defect isn't penalized twice. Scoped to
  **local LeRobot v2.x datasets only** this round -- a v2.x video's path is deterministic
  from its episode index (`Dataset.video_path_template`/`chunks_size`, now loaded from
  `info.json`), while v3.0 needs its own per-camera chunk/file-index lookup, not yet
  implemented (new follow-up on the `camera` check item above). The CLI rejects
  `--decode-video` for a Hub source (videos are still never downloaded, even with this
  flag) and for a missing `av` install, and warns and no-ops on a v3.0 dataset rather than
  erroring. Validated on a real dataset: downloaded `masato-ka/so100_cutlery_handling_simple`
  episodes 0-4's actual video files (`av1`-encoded, decoded fine via `libdav1d`) and ran
  `demoqc score --episodes 0-4 --decode-video`; the report was byte-for-byte identical to
  the same run without `--decode-video` (mean score 90.4 either way) -- no false positives
  on real, clean footage. Also truncated one real episode's video file to 2000 bytes to
  simulate a corrupted download: `video_freeze` fired on exactly that episode (ERROR
  severity, "failed to decode") and every other episode scored unaffected, confirming a
  bad video file doesn't abort the whole `score` run. New `tests/test_video.py` (13 cases):
  pure-Python tests of `longest_dark_run`/`resolve_v2_video_path` run in CI with no
  dependency; `av`-dependent tests (real tiny synthetic `.mp4`s, skipped via
  `importorskip("av")` when the extra isn't installed, which is always true in CI since
  `.[dev]` doesn't pull it in) cover a mid-episode dark run, an undecodable file, the
  check staying silent by default (`decode_video=False`), not double-flagging a
  `camera`-caught episode, and the CLI's three validation paths (Hub rejection, `av`
  missing, v3.0 warning). All fail without this change (confirmed via `git stash` on the
  implementation files, including an `ImportError` for the module itself).
- 2026-10-27: Added **LeRobot v3.0 support to `video_freeze`** (`--decode-video`'s
  highest-priority follow-up from yesterday: v3.0 datasets, including the project's own
  reference dataset, couldn't use the check at all). Unlike v2.x (one video file per
  episode, resolved directly from the episode index), a v3.0 video file holds several
  consecutive episodes' footage back to back, addressed by the `chunk_index`/`file_index`
  each episode's `meta/episodes` row names per camera (`videos/{camera}/chunk_index`/
  `file_index`, now loaded onto `Episode.video_chunk_file` in `dataset.py`) and resolved to
  a path with the new `video.resolve_v3_video_path`. `video.decode_samples` gained an
  optional `time_range` to narrow decoding to one episode's own
  `from_timestamp`/`to_timestamp` span within that shared file (seeking near the start
  first) instead of decoding the whole thing; `check_video_freeze` picks this path whenever
  an episode has a `video_chunk_file` entry for a camera, falling back to the existing v2.x
  per-episode-file path otherwise. The CLI's old "v3.0 not supported yet" warning is gone;
  `DatasetContext.build` now sets `video_root` for any local dataset, not just v2.x.
  Validated on a real dataset with its actual videos downloaded locally
  (`snapshot_download`, not just the metadata+parquet this tool normally fetches):
  `lerobot/svla_so101_pickplace` (50 ep, v3.0, 2 cameras, one shared video file per camera
  holding all 50 episodes) — `demoqc score --decode-video` produced a report byte-for-byte
  identical to the same run without `--decode-video` (mean score 97.13 either way, 0
  `video_freeze` flags) in 59s, confirming no false positives on real, clean footage and
  that the new per-episode seek-and-decode path doesn't change anything when there's
  nothing to find. Then truncated one camera's shared video file to 1/3 of its original
  byte length to simulate a corrupted/incomplete download: `video_freeze` fired a decode
  error on exactly the 33 episodes (17-49) whose `from_timestamp` falls past the truncation
  point, scoring each down by the check's fixed 40-point penalty, while all 17 earlier
  episodes sharing that same (now-truncated) file scored byte-for-byte identical to the
  clean baseline — confirming the per-episode time window is resolved and decoded
  independently, a corrupted tail doesn't propagate backward to episodes whose footage is
  still intact in the same file, and a bad shared file still doesn't abort the whole `score`
  run. New `tests/test_video.py` cases (`resolve_v3_video_path` pure-path tests,
  `decode_samples`'s `time_range` narrowing on a real tiny synthetic multi-segment `.mp4`,
  and a full two-episode-sharing-one-file `check_video_freeze` integration test) all fail
  without this change (confirmed via `git stash` on the implementation files -- the
  integration test fails with `AttributeError` since `Episode` had no `video_chunk_file`
  yet, and the CLI no-video-files test fails because the old code still printed and exited
  via the removed v3.0 warning path).
- 2026-10-28: Added **frozen-frame detection to `video_freeze`** (the `camera`/`video_freeze`
  check's last open follow-up: a camera or recorder that stalls and repeats the same frame
  without ever going dark -- a dropped/duplicated frame, not a disconnect -- previously had
  normal-looking pixel mean/std and no partial dark run, so it was invisible to every
  existing check). `video.FrameSample` now also carries a 32x32 block-averaged thumbnail of
  each sampled frame; `video.longest_frozen_run` finds the longest run of consecutive
  samples whose largest per-block difference stays below `Config.video_freeze_max_abs_diff`
  (0.03). `check_video_freeze` only flags a frozen run when the dataset's own action data
  shows the robot was *continuously* commanding motion throughout that span (the same
  "clearly moving" bar `check_staleness` uses via the new `_episode_moved` helper): a frozen
  frame during genuine idle time (the lead/trail idle almost every demo has) looks identical
  and isn't a defect on its own, so flagging it regardless would mean flagging ordinary,
  well-compressed footage. Dark and frozen detection are mutually exclusive per
  camera/episode (frozen is only checked when no dark run fired) so the same incident is
  never flagged twice.
  Validating this on real data caught two real false-positive bugs before they shipped, both
  found by running `--decode-video` against `masato-ka/so100_cutlery_handling_simple` (the
  dataset this project already uses for calibration) and diffing against the same run
  without the flag, exactly as this file asks: (1) the first version used mean squared
  thumbnail difference on an 8x8 thumbnail, which flagged 4 of the first 5 episodes --
  a camera positioned so the moving robot occupies only a small part of the frame makes the
  *average* pixel change negligible over a couple of seconds even with real, confirmed motion
  (checked directly: the `max abs diff` on the actual frames was 0.97-1.0, while the mean was
  as low as 7e-7). Switched to the *maximum* per-block difference on a 32x32 thumbnail
  (small moving regions still move at least one block noticeably; real validation found the
  smallest real-motion max-diff at this resolution was 0.058, comfortably above the 0.03
  threshold). (2) Even after that fix, one episode still false-positived: the frozen-run
  window (coarse, only ~3 of the 20 sampled frames) happened to span an episode's
  idle-to-moving transition, and checking the *max* speed anywhere in that window caught the
  tail end just crossing into motion even though the window was almost entirely idle.
  Switched `_episode_moved` to the *minimum* speed in the window, requiring motion for the
  *entire* span, not just somewhere in it -- re-validated and the false positive was gone
  with no loss of detection on the synthetic defect test. Final validation, after both
  fixes: `masato-ka/so100_cutlery_handling_simple` (20 episodes, their actual downloaded
  video files) and `aaronsu11/so100_lego` (10 episodes) both produced byte-for-byte identical
  reports with and without `--decode-video` (mean scores 94.59 and 88.6 unchanged); re-ran
  the full `lerobot/svla_so101_pickplace` (50 ep, v3.0, 2 cameras) validation from the
  2026-10-27 Log entry and got the same byte-for-byte identical report (mean 97.13) and the
  same 0 `video_freeze` flags on this clean reference dataset, confirming no regression to
  the existing dark-run/decode-error detection. Runtime on that dataset rose from the
  2026-10-27 baseline's 59s to 140s (`--decode-video` is opt-in and already the slow path;
  `_thumbnail` is a vectorized `np.add.reduceat` block-reduce, not a per-cell Python loop,
  to keep this overhead down). New `tests/test_video.py` cases: pure tests of
  `longest_frozen_run` (partial run, too-short run, no run, a whole-clip run, and the
  no-thumbnail fallback), an integration test with a real synthetic video frozen mid-episode
  while the (synthetic) robot keeps moving throughout (flags `video_freeze` as an error), and
  one with the same frozen frame placed during the episode's idle lead-in instead (stays
  silent) -- proving the false-positive guard this whole investigation was about. All of the
  pure tests and the moving-while-frozen integration test fail without this change (confirmed
  via `git stash` on the implementation files); the idle-guard test passes either way by
  design, since it's asserting the *absence* of a flag. Existing tests' "clean" synthetic
  video fixtures (constant solid-colour frames, fine when only pixel mean/std mattered) had
  to gain frame-to-frame variation (`_varying`, a 7-frame period chosen to not alias with
  `decode_samples`' sampling stride) so they aren't themselves mistaken for a frozen feed by
  the new detection -- real footage is never pixel-for-pixel static, so this is a fixture gap
  this change exposed, not new unrelated noise.
- 2026-10-29: Added the **`integrity` check** and fixed a real silent-corruption bug found
  while reviewing `checks.py` (the "Data-integrity check" item above). `DatasetContext.build`
  used plain `np.percentile`/`.std` to compute the dataset-wide `action_scale`; both
  propagate `NaN` across an entire column when even one value in it is non-finite, so a
  single corrupted frame in one episode's `action` (sensor glitch, truncated write) silently
  set that whole dimension's scale to `NaN` for *every other* episode too, not just the bad
  one -- quietly disabling `idle`/`smoothness` on that dimension and, worst, `gripper_chatter`
  (needs a finite scale, watches only one or two dims) dataset-wide, with nothing in the
  report pointing at why. Switched to `np.nanpercentile`/`np.nanstd` and added `integrity`
  (flags the actual corrupted episode: ERROR, non-finite value count per stream) so the real
  defect is visible on its own rather than only as unexplained collateral damage elsewhere;
  also made `dedupe._trimmed_action` skip a non-finite trajectory instead of feeding `NaN`
  into `np.interp`. New `tests/test_checks.py` cases (`integrity` on an injected NaN in
  `action`, separately in `observation.state`, plus a regression test reproducing the exact
  cross-episode `gripper_chatter` blinding above) all fail without this change (confirmed via
  `git stash` on `src/demoqc/checks.py`). Validated on real data: `lerobot/svla_so101_pickplace`
  (50 ep), `aaronsu11/so100_lego` (100 ep) and `shylee/so100_cube` (200 ep) all reproduced
  their existing validated mean scores and flag counts exactly (97.1 / 92.2 / 99.2) with zero
  `integrity` flags, confirming this is a no-op on real, clean data.
- 2026-10-30: Bounded `find_duplicates`' peak memory to a small constant instead of O(n^2) in
  episode count (the `duplicate` check's last open follow-up from 2026-10-25: that fix removed
  the O(n^2*D) broadcast intermediate but still built the full (n, n) distance matrix itself,
  which becomes the actual ceiling at a large enough episode count -- exactly the datasets this
  tool's own `--episodes`/`--max-episodes` support exists for). `HF_TOKEN` is still unset in
  this environment (confirmed via `HfApi().whoami()` raising `LocalTokenNotFoundError`, same as
  every prior run), so `push-report` stays blocked for the same reason as every earlier Log
  entry. `src/demoqc/dedupe.py` now has `_nearest_neighbor_distances`/`_pairs_within`, which
  compute the same Gram-matrix identity `_pairwise_mean_sq_l2` uses but one row block at a time
  (`_block_rows_for` sizes the block so each block's (block_rows, n) slab stays under a fixed
  element cap, so memory no longer grows with n at all); `find_duplicates` now calls these
  instead of building the full matrix, and only runs the O(n^2) `_pairwise_mean_sq_l2` on a
  single duplicate group's own (always small) rows, to get that group's max pairwise distance.
  This also replaces the old nested *Python* double loop (`for i: for j in range(i+1, n)`) that
  scanned the full matrix for pairs under threshold with a per-row-block vectorized scan, so
  it's faster as well as smaller, not just a memory/speed tradeoff. New tests in
  `tests/test_dedupe.py`: `_nearest_neighbor_distances`/`_pairs_within` exactly match a
  brute-force scan of the full `_pairwise_mean_sq_l2` matrix across block sizes smaller than,
  around, and far above `n*n` (so the blocking never changes the result, including at block
  boundaries); a `tracemalloc` test with a forced tiny block cap confirms peak memory for a
  2000-episode matrix stays under 4 MB against the 32 MB the full (n, n) matrix alone would
  need. All fail without this change (confirmed via `git stash` on just `src/demoqc/dedupe.py`
  -- `ImportError` on the new names). Validated on all 4 real datasets in the existing
  validation set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`): ran `demoqc score --json` before and after this
  change (via `git stash` on just `dedupe.py`) and diffed the two JSON reports for all four --
  byte-for-byte identical, including `duplicate_groups` (empty on all 4, as in every earlier
  validation run), confirming the blocking changed no output, only how it's computed.
- 2026-10-31: Added **`demoqc push-report <repo_id>`** (the roadmap's top "Next up" item,
  repeatedly skipped on prior runs because there is no `HF_TOKEN` in this environment to open
  a real Hub PR). Scores the repo in-process and opens a pull request on it
  (`HfApi.create_commit(..., create_pr=True)`) adding `demoqc/report.json` and
  `demoqc/report.md`, with a shields.io score badge in the PR description for the owner to
  paste into their dataset card. `HF_TOKEN` is still unset here (confirmed via
  `HfApi().whoami()` raising `LocalTokenNotFoundError`), so the actual PR-opening call itself
  couldn't be run against a real repo -- attempting it against a real public dataset was in
  fact refused by this environment's own sandbox policy as a write/PR-opening action against
  public infrastructure, consistent with there being no token to do it with anyway. Everything
  else was validated for real: new `tests/test_push.py` mocks `HfApi.create_commit` to check
  the uploaded files, commit kwargs and PR-url handling (9 cases, all failing without this
  change), and `demoqc push-report lerobot/svla_so101_pickplace --dry-run` ran against the
  real, reachable Hub and reproduced the dataset's existing validated mean score (97.1) in the
  written report files. See the ROADMAP item above for the full validation notes.
- 2026-11-01: Fixed a real bug found while trying `demoqc score` against real Hub datasets
  beyond the existing validation set (the roadmap's "query the Hub for real most-downloaded
  small/medium teleoperation datasets" follow-up, done manually via `list_datasets(filter=
  "LeRobot", sort="downloads")` this run rather than as a shipped feature). Scoring
  `kmg0620/so101_bomb_pick_place_v1` (150 episodes, v3.0) gave a nonsensical result: 22
  episodes scored exactly 0.0 with `timing` ("hundreds of non-increasing timestamp steps"),
  `metadata` (declared length far below the data's actual length) and `video_sync` errors,
  plus bogus `length`/`smoothness`/`sync` flags riding along -- on a dataset whose other 128
  episodes were clean. Traced it to the dataset's own `meta/episodes/chunk-000/*.parquet`
  files: episode indices 81-102 each appear in *two* different meta chunk files with two
  different `length`/`data/file_index` values (confirmed by concatenating all 12 meta files
  and sorting by `episode_index` -- a second recording/upload session had renumbered from 0
  instead of continuing from 150's actual end). `load_dataset` groups frames by
  `episode_index` precisely so it doesn't care which physical file a frame came from, so for
  each affected index it silently summed two unrelated recordings' frames into one "episode"
  (e.g. episode 81: 564 + 380 = 944 frames, confirmed by reading both data chunk files'
  `episode_index`/`frame_index` columns directly) -- hence the "944 frames" that didn't match
  any sane `length` and the hundreds of non-increasing timestamp steps where the second
  recording's `frame_index`/`timestamp` restarted from 0 partway through. Fixed by detecting
  any `episode_index` that appears more than once across a dataset's own metadata (both the
  v3.0 `meta/episodes/*.parquet` path and the v2.x `meta/episodes.jsonl` path) and excluding
  it -- there's no principled way to tell which of the two recordings is the real one, so
  guessing or merging are both wrong; the fix surfaces a clear `Dataset.warnings` entry
  instead. New tests in `tests/test_dataset.py`
  (`test_duplicate_episode_index_v3_is_excluded_not_merged`, the v2.x equivalent, and a test
  that explicitly requesting one of the affected indices via `--episodes` raises a specific
  error) construct this exact scenario synthetically (two meta files and two data files both
  claiming `episode_index=1`) and all three fail without this change (confirmed via
  `git stash` on just `src/demoqc/dataset.py`). Validated on the real dataset: before the fix,
  `demoqc score kmg0620/so101_bomb_pick_place_v1` reported 150 episodes, mean score 83.5, 22
  episodes at 0.0; after, it reports 128 episodes (the 22 ambiguous ones correctly excluded
  with a printed warning naming them), mean score 97.9, and the *real* remaining defects on
  this dataset become visible instead of being drowned out: 7 genuine `video_sync` errors
  (video span far longer than the episode's own data duration) and a couple of real
  smoothness/length outliers. Also re-ran the full existing validation set
  (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`) and got the same
  mean scores as every prior Log entry (97.1, 92.9) with zero new warnings, confirming this is
  a no-op on datasets that don't have the defect.
- 2026-11-02: Fixed `check_idle` silently missing a dataset-wide frozen action stream (see
  the "Next up" item above for the full root-cause and validation details). Found by
  scoring a real Hub dataset beyond the existing validation set
  (`omkarmayekar555/robot-learning-tutorial-data`, 1 episode, every action dim bit-identical
  for the whole episode): previously scored 90.0 with no flag mentioning the actual defect
  and a `RuntimeWarning` on stderr; now scores 30.0 with `[error] idle: no motion detected
  in the whole episode` and no warning. `_speed()` now returns 0 instead of NaN for a frame
  where every action dim is excluded from the dataset's scale (constant dataset-wide);
  `check_idle` now floors `idle_speed` at `1e-9` like `check_staleness`/`_episode_moved`
  already did; `DatasetContext.build` skips `nanpercentile` on `step_p99` dims that are
  already all-NaN instead of calling it and discarding a warning-raising NaN. New
  `tests/test_checks.py::test_frozen_action_whole_dataset_flags_no_motion` fails on the
  pre-fix code exactly as the real dataset did (confirmed via `git stash` on
  `src/demoqc/checks.py`). Re-validated the full existing dataset set
  (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`): byte-identical mean scores to every prior
  Log entry (97.1 / 92.9 / 92.2 / 99.2), confirming no regression on normal data.
- 2026-11-03: Fixed `gripper_chatter` and `sync` silently breaking on ALOHA-format datasets
  (see the "Next up" item above for the full root-cause and validation details). Found by
  scoring real Hub datasets beyond the existing validation set
  (`lerobot/aloha_static_cups_open`, `lerobot/aloha_static_battery`), whose
  `meta/info.json` groups per-dim feature names under a single motor key
  (`{"motors": [...]}`) instead of a flat list -- `demoqc`'s loader read that shape as-is,
  so `gripper_dims`' name search silently found nothing (no `gripper_chatter` detection at
  all on either dataset) and `_match_sync_dims` silently matched only 1 of 14 real dims
  (`sync` comparing a single joint instead of both arms). `dataset.py` now flattens a
  dict-shaped `names` into the flat per-dim list both checks already expected; a flat list
  passes through unchanged. `cups_open` went from mean 95.3 (7 spurious `sync` warnings)
  to 100.0; `battery` went from 90.7 (6 spurious `sync` warnings alongside 13 real
  `smoothness` ones) to 94.7 (spurious warnings gone, real ones unchanged). Re-validated
  the full flat-`names` set (`lerobot/svla_so101_pickplace`,
  `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`, `shylee/so100_cube`):
  byte-identical mean scores to every prior Log entry (97.1 / 92.9 / 92.2 / 99.2).
- 2026-11-04: Fixed `check_idle` silently skipping 1- and 2-frame episodes (see the "Next
  up" item above for the full root-cause and validation details). Found by scoring a real
  Hub dataset beyond the existing validation set (`lerobot/svla_so100_stacking`): a
  1-frame episode (presumably an aborted recording) scored 90.0 with only an unrelated
  `length` warning, while three sibling episodes with the exact same bit-identical,
  zero-motion action but a few more frames correctly scored 20.0-30.0 with
  `idle: no motion detected`. `check_idle`'s `ep.length < 3` early return skipped its own
  absolute no-motion fallback along with the lead/trail profile it was meant to guard, so
  the shortest, most obviously broken episodes were the only ones left unflagged. New
  `tests/test_checks.py::test_very_short_frozen_episode_flags_no_motion` fails on the
  pre-fix code exactly as the real dataset did (confirmed via `git stash` on
  `src/demoqc/checks.py`). Re-validated the full existing dataset set
  (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`): byte-identical mean scores to every prior
  Log entry (97.1 / 92.9 / 92.2 / 99.2), confirming no regression on episodes with 3+
  frames.
- 2026-11-05: Fixed `check_smoothness` flagging a wrapped-angle rotation (an Euler angle
  crossing the `+-pi` boundary) as an abrupt action jump (see the "Next up" item above for
  the full root-cause and validation details). Found by scoring a real Hub dataset beyond
  the existing validation set (`RoboCOIN/Agilex_Cobot_Magic_heat_burger`, a dual-arm teleop
  dataset): nearly every episode carried spurious `smoothness` flags from its
  `eef_rot_euler_x/z_rad` action dims wrapping during otherwise smooth wrist motion.
  `checks.DatasetContext.build` now detects, from the data alone, which action dims are a
  radian angle wrapped to `[-pi, pi]` (bounded within it *and* reaching close to both ends),
  and both the `step_p99` baseline and `check_smoothness` itself diff those dims on the
  circle instead of linearly. New
  `tests/test_checks.py::test_smoothness_ignores_wrapped_angle_crossings` fails on the
  pre-fix code exactly as the real dataset did (confirmed via `git stash` on
  `src/demoqc/checks.py`). `demoqc score RoboCOIN/Agilex_Cobot_Magic_heat_burger
  --max-episodes 20` went from mean 71.0 (6/20 below 70) to mean 88.9 (1/20 below 70), with
  only the four actual wrapping dims detected as angular. Re-validated the full existing
  dataset set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`) plus two ALOHA joint-space datasets with no
  wrapped dims (`lerobot/aloha_static_cups_open`, `lerobot/aloha_static_battery`):
  byte-identical mean scores and flag counts on all six, confirming no regression.
- 2026-11-06: Fixed `check_smoothness` flagging an Euler-angle gimbal-lock flip (a paired
  `_x_rad`/`_z_rad` axis swap near the un-exported pitch axis's own +-pi/2 singularity) as
  an abrupt action jump (see the "Next up" item above for the full root-cause and
  validation details). Found by scoring real Hub datasets beyond the existing validation
  set (`RoboCOIN/Agilex_Cobot_Magic_place_towel_flat`, and a residual flag on
  `_heat_burger` itself that yesterday's wrap fix had assumed was unrelated real
  jerkiness): both axes jump by a large, nearly identical amount in the same frame, with
  `x - z` barely moving even though each axis's own step is huge. New
  `tests/test_checks.py::test_smoothness_ignores_gimbal_lock_pair_cancellation` fails on
  the pre-fix code exactly as the real datasets did (confirmed via `git stash` on
  `src/demoqc/checks.py`). `place_towel_flat` (15 ep) went from mean 90.8 (3 `smoothness`
  flags) to 93.1 (0); `heat_burger` (20 ep) went from mean 88.9 (`smoothness` x9) to 94.1
  (`smoothness` x1, confirmed genuinely unrelated). Re-validated the full existing
  dataset set (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) plus both ALOHA
  joint-space datasets: byte-identical mean scores and flag counts on all seven,
  confirming no regression.
- 2026-11-07: Fixed `check_smoothness` counting every frame of one sustained, smooth
  motion as a separate "abrupt action jump" (see the "Next up" item above for the full
  root-cause and validation details). Found by scoring a real Hub dataset beyond the
  existing validation set (`zekaiwang/trex_dataset`, a dual-arm dexterous-hand
  manipulation dataset): a finger joint sits still almost the whole episode, so its
  dataset-wide step baseline is tiny, and a single smooth, monotonic, 20-frame grasp-
  closing ramp was reported as "20 abrupt action jump(s)" even though none of those steps
  is actually discontinuous. `check_smoothness` now counts contiguous *runs* of leftover
  big-step frames (via the existing `_runs` helper) instead of every frame in the run
  separately. New `tests/test_checks.py::test_smoothness_counts_a_sustained_ramp_as_one_jump`
  fails on the pre-fix code exactly as the real dataset did (confirmed via `git stash` on
  `src/demoqc/checks.py`). `demoqc score zekaiwang/trex_dataset --max-episodes 50` went
  from mean 94.3 to 95.2 with the same 19 episodes flagged but far more accurate jump
  counts (e.g. 32 -> 8 on episode 12). Re-validated the full existing dataset set
  (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) plus both ALOHA
  datasets: byte-identical on all but `aloha_static_battery`, whose mean rose from 93.3 to
  95.0 with the same 46 flags (more accurate severity, not a different diagnosis).
- 2026-11-08: Fixed `check_smoothness` flagging a noise-dominated dim (an unused torso/
  neck joint moved by nothing but its own sensor noise) as abrupt action jumps (see the
  "Next up" item above for the full root-cause and validation details). Found by scoring
  a real Hub dataset beyond the existing validation set
  (`RoboCOIN/AI2_Alphabot_2_insert_water_pipe`): its torso barely moves through the whole
  task, so `step_p99` for those dims reflects only sensor noise, and that noise -- scattered
  as separate single-frame blips across almost every episode, not one sustained ramp -- was
  flagged as a dataset-wide pile of "abrupt action jump(s)" (19/20 episodes, mean 85.1, 1
  below 70). A dim is now excluded from spike/jump detection if its `step_p99` is a robust
  log-space outlier (z > `smoothness_dim_outlier_z`, 4.0) among the dataset's *other* dims.
  New `tests/test_checks.py::test_smoothness_ignores_a_noise_dominated_dim` fails on the
  pre-fix code exactly as the real dataset did (confirmed via `git stash` on
  `src/demoqc/checks.py`). `demoqc score RoboCOIN/AI2_Alphabot_2_insert_water_pipe
  --max-episodes 20` went from mean 85.1 (1/20 below 70, `smoothness` x19 episodes) to mean
  94.1 (0/20 below 70, `smoothness` x4 episodes, a smaller related residual tracked as a
  follow-up). Re-validated the full existing dataset set
  (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`), both ALOHA
  datasets, both Agilex datasets (`heat_burger`, `place_towel_flat`, via `git stash`
  before/after) and `zekaiwang/trex_dataset` (58 action dims, the real safety test for a
  cross-dim outlier check): byte-identical mean scores and flag counts on all seven.
- 2026-11-09: Fixed the `ldlj_z` "jerkier than peers" smoothness flag firing on a moderate,
  probably-insignificant LDLJ gap purely because the peer group's own MAD happened to be
  tiny -- `check_relative` now also requires the gap from the median to exceed
  `Config.min_ldlj_diff` (1.0 nat) before flagging, the same "material difference, not
  just a large z on a tiny spread" guard the `length` check already had. Found on
  `EPITECH-LILLE/eval_training`: see the "Next up" entry above for the full root-cause and
  before/after numbers.
- 2026-11-10: Fixed `check_smoothness` flagging an ordinary gripper grasp/release as an
  abrupt action jump (see the "Next up" item above for the full root-cause and validation
  details). Found by scoring a real Hub dataset beyond the existing validation set
  (`allenai/MolmoAct2-BimanualYAM-Dataset`): every one of 13/20 episodes' spurious
  `smoothness` flags was on a gripper dim, never a joint. A gripper's rare, deliberate,
  full-range snap is invisible to the dataset-wide 99th-percentile step baseline (it's
  brief and rare relative to the episode), so any percentile-based outlier threshold flags
  every ordinary grasp. `DatasetContext.build` now excludes `ctx.gripper_dims` from
  spike/jump detection entirely (`checks._exclude_gripper_dims`), the same NaN-the-
  `step_p99` mechanism already used for constant and noise-dominated dims;
  `check_gripper_chatter` (hysteresis-based, not `step_p99`-based) is unaffected and still
  owns detecting real gripper misbehaviour. New
  `tests/test_checks.py::test_smoothness_ignores_gripper_snap` fails on the pre-fix code
  exactly as the real dataset did (confirmed via `git stash` on `src/demoqc/checks.py`).
  `demoqc score allenai/MolmoAct2-BimanualYAM-Dataset --max-episodes 20` went from mean
  88.2 (13/20 episodes, `smoothness` x13) to mean 92.9 (0 `smoothness` flags). Re-validated
  the full existing dataset set (`lerobot/svla_so101_pickplace`,
  `masato-ka/so100_cutlery_handling_simple`, `aaronsu11/so100_lego`, `shylee/so100_cube`,
  `jccj/so100_block_in_cup`) plus every gripper-bearing dataset from the smoothness-fix
  series (`RoboCOIN/Agilex_Cobot_Magic_heat_burger`, `_place_towel_flat`,
  `lerobot/aloha_static_cups_open`, `RoboCOIN/AI2_Alphabot_2_insert_water_pipe`) and the
  two without a gripper dim (`lerobot/aloha_static_battery`, `zekaiwang/trex_dataset`):
  byte-identical mean scores on all nine, confirming no regression.
- 2026-11-11: Fixed `check_staleness` flagging every episode of a dataset whose
  `observation.state` publishes slower than the 30 fps logging rate
  (`RoboCOIN/Galbot_G1_bag_table_trash_1`, a wheeled-base humanoid): all 15/15 episodes had
  a tight, consistent ~22% stale-state fraction (all 38 action/state dims simultaneously
  bit-identical to the previous frame on the same fraction of frames) against the check's
  fixed `stale_state_max_fraction` (0.1) -- the same tiny-spread/fixed-cutoff instability
  the `length` and `ldlj_z` checks were already guarded against, just not extended to
  `stale_state`. `DatasetContext.stale_state_baseline` (the dataset's own median per-episode
  stale fraction) now has to be exceeded by a material margin before flagging, a no-op on
  every dataset without this characteristic. `demoqc score
  RoboCOIN/Galbot_G1_bag_table_trash_1 --max-episodes 15` went from mean 77.3 (`stale_state`
  x15) to 97.8 (0 `stale_state` flags). See the Log entry under "Next up" for full details.
- 2026-11-12: Fixed `gripper_dims` (and therefore `_exclude_gripper_dims` and
  `check_gripper_chatter`) matching only a literal `*gripper*` feature name, missing a
  VR-teleop controller's `trigger`/`squeeze` axis driving the same open/close actuation
  (`BitRobot/HIW-500-LeRobot`, a Unitree G1 humanoid): 19/20 episodes carried a spurious
  `smoothness` "abrupt action jump" flag on `right_trigger`/`right_squeeze`, the same
  near-binary-snap false positive the literal-`gripper` case was already fixed for.
  `checks._GRIPPER_NAME_KEYWORDS` now also matches `trigger`/`squeeze`. `demoqc score
  BitRobot/HIW-500-LeRobot --max-episodes 20` went from mean 76.0 (`smoothness` x27) to
  mean 74.2 (`smoothness` x23, `gripper_chatter` x6 newly visible and confirmed genuine);
  byte-identical on the full existing validation set plus every other gripper-bearing
  dataset from earlier Log entries. See the Log entry under "Next up" for full details.
- 2026-11-13: Fixed `find_duplicates` flagging nearly every episode of a dataset with no
  literal `action`/`observation.state` feature as an exact duplicate of episode 0
  (`yaak-ai/L2D`, a car-driving dataset storing its data under structured per-key names
  like `action.continuous`/`observation.state.vehicle` instead): every episode's
  `action`/`state` loaded as `None`, so `_content_hash` produced the same empty digest for
  all of them. An episode with both `None` is now excluded from exact-duplicate hashing,
  and `load_dataset` adds a `Dataset.warnings` entry naming the missing feature instead of
  leaving every check silently empty. `demoqc score yaak-ai/L2D --max-episodes 15` went
  from mean 53.3 (`duplicate` x14) to 100.0 (0 flags, warning printed). See the Log entry
  under "Next up" for full details.
- 2026-11-14: Follow-up to the above: `load_dataset` now reconstructs a flat `action`/
  `observation.state` array for a dataset with no literal feature but a structured,
  dotted per-key representation (`action.continuous`/`action.discrete`,
  `observation.state.vehicle`/`.waypoints`/`.road`/...), instead of only suppressing the
  false duplicate flag and leaving every other check blind. `_structured_subfeatures`
  picks the numeric (non-`string`, non-`video`) sub-feature keys for `action`/
  `observation.state` from `meta/info.json`; `_concat_structured_columns` stacks and
  concatenates them per frame, skipping (not crashing on) any sub-feature whose declared
  `shape` doesn't actually hold row-to-row -- found on `yaak-ai/L2D` itself:
  `observation.state.waypoints` declares `shape: [10, 2]` but is stored as an Arrow
  variable-length nested list that round-trips ragged (`ValueError`/`TypeError` from
  `np.stack`/`np.asarray` without this guard, confirmed via a direct
  `load_dataset("yaak-ai/L2D", max_episodes=1)` call before the guard was added). `demoqc
  score yaak-ai/L2D --max-episodes 15` went from mean 100.0 (0 flags -- correct for
  "nothing was checked", but nothing to find either) to mean 87.4 (`idle` x15,
  `smoothness` x2, `length` x1, 3/15 below 70), all plausible real signal for a
  car-driving dataset (idle at red lights, mid-episode operator pauses, one aborted short
  demo) and no new `duplicate` false positives. New
  `tests/test_dataset.py::test_structured_action_state_is_concatenated_from_numeric_subfeatures`
  (asserts the reconstructed `ep.action`/`ep.state` and prefixed per-dim names against a
  new `structured_action_state` flag on `tests/conftest.py`'s `write_dataset`, which splits
  the existing flat action/state into two numeric dotted sub-features plus one `string`
  one, reproducing `yaak-ai/L2D`'s shape) and
  `tests/test_checks.py::test_structured_action_state_feeds_real_checks` (a frozen-action
  episode's `idle` flag now fires on a structured-feature dataset exactly as it would on a
  flat one); both fail without this change (confirmed via `git stash` on
  `src/demoqc/dataset.py` -- the dataset test gets the "no action or observation.state
  feature" warning instead of `[]`, and the checks test gets no `idle` flag since
  `ep.action` is `None`). Re-ran the full existing validation set
  (`lerobot/svla_so101_pickplace`, `masato-ka/so100_cutlery_handling_simple`,
  `aaronsu11/so100_lego`, `shylee/so100_cube`, `jccj/so100_block_in_cup`) and `pytest -m
  network`: byte-identical mean scores to every prior Log entry (97.1 / 92.9 / 92.2 / 99.2
  / 95.2), confirming this is a no-op whenever a dataset already has a literal `action`/
  `observation.state` feature.
  Follow-up: a `string`-typed structured sub-feature (road surface, lighting, etc.) is
  still never read by any check; turning a dataset's categorical state into a signal
  (e.g. a check for a stuck/constant categorical reading) is open but likely low value.
- 2026-11-15: Fixed `demoqc score`/`dedupe` crashing (`AttributeError: 'list' object has
  no attribute 'lower'`) on a dataset whose `meta/info.json` wraps its flat per-dim
  `names` list in an extra outer list (`flex-pi/self_repair_gripper_dagger`), a third
  shape beyond the flat list and the ALOHA-style grouped dict `_flatten_feature_names`
  already handled. `demoqc score flex-pi/self_repair_gripper_dagger --max-episodes 20`
  went from an unhandled crash to mean 99.8 (`smoothness` x1); the full existing
  validation set reproduced byte-identical scores. See the "Next up" entry for the
  full root cause.
- 2026-11-16: Fixed `check_smoothness` splitting one continuous, noisy sustained motion
  (e.g. a slow base rotation logged as a near-pinned quaternion component) into many
  separate "abrupt action jump" flags instead of the one real event it is.
  `RoboCOIN/Galbot_G1_load_floor_trash_3 --max-episodes 20` went from mean 89.8
  (`smoothness` x14, 7-24 jumps on the worst episodes) to mean 90.8 (same 14 episodes,
  much smaller, more accurate counts); `zekaiwang/trex_dataset --max-episodes 50` (the
  original sustained-ramp fix's own dataset) went from 95.2 to 97.3 with further-reduced
  jump counts on 11 of its 19 flagged episodes. See the "Next up" entry for the full root
  cause and the torso/head follow-up this run also found but didn't fix.
- 2026-11-17: Fixed `check_smoothness` flagging a dexterous hand's finger-joint grasp
  (`left/right_hand_joint_1..7_rad`, no literal gripper dim at all) as an abrupt action
  jump, by adding `"hand_joint"` to `checks._GRIPPER_NAME_KEYWORDS`.
  `RoboCOIN/Unitree_G1edu_u3_place_bread_1 --max-episodes 10` went from mean 95.0
  (`smoothness` x5, all on hand-joint dims) to mean 98.0 (`smoothness` x1, a genuine
  arm-joint jump); the full existing validation set reproduced byte-identical scores. See
  the "Next up" entry for the full root cause.
- 2026-11-18: Resolved the torso/head scale-outlier follow-up from 2026-11-16: added
  `checks._exclude_scale_outlier_dims`, excluding an action dim from `smoothness`
  spike/jump detection when its own raw `scale` (not just its `step_p99` ratio) is a wild
  low outlier among the dataset's other dims. `RoboCOIN/AI2_Alphabot_2_insert_water_pipe
  --max-episodes 20` went from mean 94.8 (`smoothness` x7) to mean 99.1 (0 `smoothness`
  flags); `RoboCOIN/Galbot_G1_load_floor_trash_3 --max-episodes 20` (the same pattern on a
  different robot) rose from 90.8 to 91.2. The full existing validation set and every
  other previously-fixed smoothness dataset reproduced byte-identical scores. See the
  "Next up" entry for the full root cause.
- 2026-11-19: Fixed `demoqc score` crashing (`pyarrow.lib.ArrowTypeError`) on a dataset
  whose parquet files mix `float32` and `float64` for the same `action`/
  `observation.state` column across files, by switching `_read_frames`'s
  `pa.concat_tables` call from `promote_options="default"` to `"permissive"` (pyarrow's
  own superset that unifies mismatched column types instead of raising).
  `demoqc score RoboCOIN/Agilex_Cobot_Magic_place_towel_flat` (the full 962-episode
  dataset, previously an unhandled crash) now scores to completion (mean 92.8); the full
  existing validation set reproduced byte-identical scores. See the "Next up" entry for
  the full root cause.
- 2026-11-20: Fixed `check_sync` flagging roughly half of two real datasets
  (`lerobot/LIBERO-Cosmos3`, `lerobot/LIBERO_10-Cosmos3`) as "weak correlation" because
  their action encoding (an absolute end-effector pose in a different representation than
  `observation.state`) never reaches a high correlation at all, by adding
  `DatasetContext.sync_corr_baseline` and requiring a material drop below it
  (`Config.sync_corr_min_drop`). `lerobot/LIBERO-Cosmos3 --max-episodes 20` went from mean
  96.0 (`sync` x8) to 100.0 (0 flags); `lerobot/LIBERO_10-Cosmos3 --max-episodes 20` lost
  all 12 `sync` flags, keeping only an unrelated `length` one. The full existing
  validation set reproduced byte-identical scores. See the "Next up" entry for the full
  root cause.
- 2026-11-21: Fixed `check_sync`/`_sync_corr_baseline` leaking `_best_lag`'s internal
  sentinel as an impossible `r=-2.00` correlation (plus a stray `RuntimeWarning`) on an
  episode too short, at every search lag, to measure one at all -- found on
  `IPEC-COMMUNITY/kuka_lerobot` (`sync` x3 including the bogus flag -> x2, no warning).
  See the "Next up" entry for the full root cause.
- 2026-11-22: Fixed `check_smoothness` reading a quaternion sign flip (`q`/`-q`, the same
  orientation) as every component dim jumping by its full range at once -- found on
  `adityx23/icl-dataset` (`smoothness` x4 -> x2, keeping only its one genuine
  erratic-rotation episode). See the "Next up" entry for the full root cause.
- 2026-11-23: Fixed `gripper_dims` silently disabling smoothness spike/jump detection on 24
  continuous end-effector pose dims because "gripper" appears in their shared
  reference-frame qualifier (`"left_ee_pose_gripper_base.x"`, the pose *in the gripper's own
  frame*), not because any of them is an actuator -- found on
  `unitreerobotics/G1_Dex1_Hang_Pants`. Added `checks._is_pose_axis_group_member` so a
  `x`/`y`/`z`/`roll`/`pitch`/`yaw` pose group sharing a dotted prefix is excluded from the
  gripper-keyword match regardless of what that prefix contains. No real-dataset score
  changed (every sampled dataset's pose dims happen to stay smooth), but a new synthetic
  test reproduces the exact silent gap and confirms the fix closes it. See the "Next up"
  entry for the full root cause.
- 2026-11-24: Scanned ~300 real Hub datasets beyond the existing validation set for crashes
  and false positives; found and fixed `dataset.py` giving no explanation when a dataset's
  action/observation.state feature is present but bit-identical across every frame of the
  whole dataset (see the "Next up" entry above for the full root cause, found on
  `wake-inc/wake-egocentric-10h-sample`). No real-dataset score changed; this only adds a
  `Dataset.warnings` entry naming the cause.
- 2026-11-25: Fixed `check_smoothness` flagging an ordinary, modest base turn as an abrupt
  action jump because it's logged as a *half* unit quaternion (`base_orient_quat_w`/
  `quat_z`, `w = cos(theta/2)` barely moving near `theta=0` while its own dataset-wide scale
  is equally tiny) -- the real remaining cause (not torso/head joints) behind
  `RoboCOIN/Galbot_G1_load_floor_trash_3` staying stuck at mean 91.2 after the 2026-11-18
  scale-outlier-dim fix. Added `checks._half_quaternion_action_groups`, which recovers the
  actual rotation angle via `atan2` and uses its own well-scaled diff instead of either raw
  component. `RoboCOIN/Galbot_G1_load_floor_trash_3 --max-episodes 20` went from mean 91.2
  (`smoothness` x14) to 93.8 (`smoothness` x11, 3 episodes now fully clean). See the "Next
  up" entry for the full root cause and validation details.
- 2026-11-26: Fixed `demoqc export` printing every dropped episode index with no cap when
  narrowing a dataset via `--episodes`/`--max-episodes` (the "DROID-scale and up" workflow
  README.md documents) -- found while re-validating an earlier fix on
  `RoboCOIN/Agilex_Cobot_Magic_heat_burger` (819 episodes), which printed all 814
  non-requested indices on one line. Capped the printed list at 20 indices plus a
  `", ... and N more"` suffix and a total count; the export itself is unchanged, only the
  console output. See the "Next up" entry for the full root cause and validation details.
- 2026-11-27: Fixed `check_smoothness` flagging scattered noise on a whole unused bimanual
  side (e.g. a single-arm task on a dual-arm robot) as abrupt action jumps -- the existing
  per-dim noise/scale-outlier exclusions break down once that side is too large a minority
  of the dataset's dims, and on one real dataset this also masked a second, smaller,
  genuine torso-noise defect underneath. `RoboCOIN/AI2_Alphabot_2_package_fruit` went from
  mean 94.5 to 98.2, `_stamp_document` from 95.5 to 100.0. See the "Next up" entry for the
  full root cause, the still-open residual, and validation details.
- 2026-11-28: Fixed `demoqc score`/`dedupe`/`export`/`push-report` crashing with a raw
  Python traceback (instead of a one-line `demoqc: ...` error) on a mistyped, private/gated,
  or unreachable Hub repo id -- `dataset.py`'s `_download` called `snapshot_download` with
  no exception handling at all. See the "Next up" entry for the full root cause and
  validation details.
- 2026-11-29: Fixed `check_camera` flagging a camera that's never populated for a whole
  dataset (e.g. an unused IR stream) as a per-episode "disconnected camera" on every single
  episode -- `unitreerobotics/G1_Dex1_Assembling_Motor` went from mean 40.3 (20/20 episodes
  below 70, `camera` x20) to mean 90.3 (1/20 below 70, 0 `camera` flags). See the "Next up"
  entry for the full root cause and validation details.
- 2026-11-30: Fixed `check_smoothness` flagging an axis-angle rotation vector's sign flip at
  its θ=π singularity as an abrupt action jump -- a dim named like a per-axis Euler angle
  (`eef_rot_euler_x/y/z_rad`) can actually be a 3-component rotation vector whose sign is
  ambiguous right at π radians. `RoboCOIN/AI2_Alphabot_2_sort_garbage_bag_and_box` went from
  mean 95.8 (6/20 episodes, `smoothness` x6) to 98.8 (0 `smoothness` flags). See the "Next
  up" entry for the full root cause and validation details.
- 2026-12-01: Fixed `check_smoothness`/`check_gripper_chatter` not recognizing a dexterous
  hand's per-finger-name action dims (`hand_thumb_S1`..`hand_pinky_S4`) as the
  gripper-equivalent dims they are -- found on
  `louis-shadow/ur10e_wuji_2_pipette_subset_noarmq_trimmed` (mean 99.2, `smoothness` x3 ->
  100.0, 0 flags). See the "Next up" entry for the full root cause and validation details.
- 2026-12-02: Fixed `check_gripper_chatter` flagging a VR controller's trigger/squeeze
  command axis as rapid toggling when the actual gripper it drives never reacted -- found
  on `unitreerobotics/G1_Dex1_Arrange_Surgical_Kits` (mean 77.2, 8/20 below 70,
  `gripper_chatter` x16 -> mean 86.8, 0/20 below 70, 0 `gripper_chatter` flags). See the
  "Next up" entry for the full root cause and validation details.
- 2026-12-03: Fixed `check_smoothness` flagging a dexterous hand's grasp snap as an abrupt
  action jump under three more naming conventions (bare `finger_N` commands, a vendor
  `fig6d` 6-DOF hand-pose group, and CamelCase per-finger names) -- found on
  `unitreerobotics/G1_WBT_Brainco_Pickup_Pillow` (mean 83.2, `smoothness` x22 -> mean 93.2,
  `smoothness` x10) and `n1robotics/G1_Brainco_StackCups_Dataset` (mean 93.8 -> 94.5, same
  19 episodes but with the false-positive hand jump removed from each). See the "Next up"
  entry for the full root cause and validation details.
- 2026-12-04: Fixed `check_smoothness` flagging a scripted/simulated policy's identical
  episode-start settling motion as an abrupt action jump on every single episode of the
  dataset -- found on `lerobot/aloha_sim_insertion_scripted` (mean 91.4, `smoothness` x15
  -> mean 96.5, 0 `smoothness` flags) and `lerobot/aloha_sim_transfer_cube_scripted` (mean
  95.0, `smoothness` x15 -> 100.0, 0 flags). Also resolved a long-standing residual on
  `lerobot/aloha_static_battery` (46/49 episodes, open since the 2026-11-16 sustained-ramp
  fix, unreachable by any name-based gripper exclusion since this dataset has no per-dim
  feature names at all): mean 95.0, `smoothness` x46 -> 99.7, 0 `smoothness` flags. See the
  "Next up" entry for the full root cause and validation details.
- 2026-12-05: Fixed `check_smoothness` flagging a Cartesian end-effector pose's gimbal-lock
  swing as an abrupt action jump when the pose is named with the "roll"/"pitch"/"yaw"
  convention instead of `_x_rad`/`_z_rad` -- found on
  `unitreerobotics/G1_WBT_Inspire_Plastic_Box_Parts` (mean 88.7, `smoothness` x17 -> mean
  89.7, `smoothness` x16) and `unitreerobotics/G1_WBT_Brainco_Laundry_Basket_Washer` (mean
  89.3, `smoothness` x17 -> mean 91.8, `smoothness` x15). See the "Next up" entry for the
  full root cause and validation details.
- 2026-12-06: Fixed `demoqc score`/`dedupe` misattributing frames between episodes (and
  silently losing whole episodes under `--max-episodes`/`--episodes`) when a v2.x dataset's
  per-episode parquet file has an `episode_index` column that disagrees with its own
  filename -- found on `jchandru08/so100_press_red_button` (mean score computed over only
  18/20 requested episodes with 3 bogus `metadata` errors -> mean 99.4 over the correct
  20/20 episodes, 0 `metadata` flags). See the "Next up" entry for the full root cause and
  validation details.
- 2026-12-07: Fixed the "jerkier than peers" (`ldlj_z`) smoothness flag firing on a peer
  group too small (5-6 episodes) for its own median/MAD to be trustworthy, even past the
  existing `min_ldlj_diff` floor -- found on `RoboCOIN/Galbot_G1_fold_clothes_1` scored with
  `--max-episodes 5`/`6` (mean 100.0 -> still 100.0, now agreeing with `--max-episodes
  7`/`8`/`20`'s already-clean result instead of disagreeing with it). See the "Next up"
  entry for the full root cause and validation details.
- 2026-12-08: Fixed `check_smoothness` flagging a scripted multi-phase policy's mid-episode
  phase transition as an abrupt action jump when the release magnitude varies too much
  per episode for the existing magnitude-threshold start-transient check to catch -- found
  on `lerobot/metaworld_mt50` (mean 96.0, `smoothness` x6/20 at `--max-episodes 20` -> mean
  97.5, 0 `smoothness` flags). Scoped the new check per episode task (`Episode.task`)
  rather than dataset-wide, since a multi-task dataset like this one never shares a value
  across *all* loaded episodes once more than one task is mixed in. See the "Next up"
  entry for the full root cause and validation details.
- 2026-12-09: Fixed the structured `action`/`observation.state` reconstruction
  double-counting a dim declared under two different dotted sub-feature groups (e.g.
  `action.lower_body` and `action.left_leg`/`action.right_leg` reporting the same leg
  joints twice), found on `unitreerobotics/G1_Dex1_Arrange_Surgical_Kits` and seven more
  `unitreerobotics/G1_Dex1_*`/`G1_WBT_*` humanoid datasets. `load_dataset` now drops a
  later sub-feature dim that's byte-identical to an earlier one and warns about it, so
  `check_idle`/`check_length`'s RMS speed and `dedupe`'s near-duplicate distance no longer
  over-weight a duplicated signal relative to every other action dim. No-op on every
  dataset in the existing validation set. See the "Next up" entry for the full root cause
  and validation details.
- 2026-12-10: Generalized that dedup fix to a literal (not structured) `action`/
  `observation.state` feature, found on `RoboCOIN/Galbot_G1_load_floor_trash_3` (a
  wheeled-base humanoid): its own flat `meta/info.json` `names` list declared a base
  position dim and a separately-named "velocity" dim (`base_pos_x_m`/`base_vel_x_m_s`,
  etc.) that turn out to be byte-identical duplicates, not a derivative relationship,
  across all 3 base axes and both `action` and `observation.state`. `load_dataset` now
  runs the same byte-for-byte dedup directly on a literal feature's own columns, not just
  on sub-features reconstructed from a structured one. Confirmed non-placebo: `sync`/
  `ldlj` metrics shift measurably on the real dataset even though its flag counts don't
  (an OR-reduction coincidence specific to this dataset, not the fix). No-op on every
  dataset in the existing validation set; `pytest -m network` passes. Also resolved the
  `mliu48/telearms-yam-cube-v5-realistic` follow-up from the same scan as a genuine
  exact-duplicate dataset, not a false positive. See the "Next up" entry for full details.
- 2026-12-11: Fixed a bare, file-less `demoqc: Expecting ',' delimiter: ...` error when a
  dataset's own `meta/info.json`/`episodes.jsonl`/`episodes_stats.jsonl`/`tasks.jsonl` is
  invalid JSON (found on `TrossenRoboticsCommunity/trossen_ai_stationary_handover_cube`,
  whose `info.json` is missing a comma). `dataset._read_json`/`_read_jsonl` now wrap every
  `json.loads` call site and re-raise with the file's path folded into the message. No-op
  on every dataset in the existing validation set; `pytest -m network` passes. See the
  "Next up" entry for full details.
- 2026-12-12: Fixed `check_gripper_chatter` flagging a frozen, unused bimanual side's
  gripper dim (found on `RoboCOIN/AI2_Alphabot_2_pick_stirring_rod`: `left_gripper_open`
  never leaves `{1004, 1005}` across the whole dataset, pure sensor-quantization noise on
  a gripper this single-arm task never actuates, yet 13/20 episodes carried a
  `gripper_chatter` flag on it). `ctx.gripper_chatter_dims` now also drops any dim
  `_unused_side_dims` already identifies as an unused bimanual side's, reusing the same
  exclusion `step_p99` has used since 2026-11-25. Mean score on the real dataset went from
  89.7 to 98.5 with the genuine `smoothness` flags untouched; no-op on every dataset in the
  existing validation set and on the other `_unused_side_dims` datasets re-checked;
  `pytest -m network` passes. See the "Next up" entry for full details.
- 2026-12-13: Fixed `_dedupe_duplicate_columns` reporting several unrelated,
  never-populated placeholder dims (e.g. a bimanual arm's unused `base_vel.vy`/`omega` and
  `lift_cmd.lift_cmd`, all constant 0.0) as "duplicating" each other, found on
  `Hannibal52Barca/icl-dataset-joint-space`/`icl-dataset-end-effector-space`; now reported
  as a separate "N dim(s) never vary and were dropped as unused placeholders" warning
  instead of the misleading "duplicate another dim's values" framing (still dropped the
  same way either way). Re-checking `unitreerobotics/G1_Dex1_Arrange_Surgical_Kits` found
  the same conflation in an already-shipped warning (7 of its 20 previously-lumped
  "duplicate" dims are actually unused placeholders). No-op on every other dataset in the
  validation set, including ones with genuine varying duplicate dims (`RoboCOIN/
  Galbot_G1_load_floor_trash_3`, `RoboCOIN/Leju_Kuavo_4_sensor_card_swiping_17`); `pytest -m
  network` passes. See the "Next up" entry for full details.
- 2026-12-14: Fixed `load_dataset` keeping a length-mismatched `names` list for the literal
  `action`/`observation.state` feature instead of falling back to `None`, found on
  `Voxel51/tavis-head-gr1t2-800ep` (action shape `[19]` with 2-entry `names`,
  observation.state shape `[44]` with 3-entry `names` -- not real per-dim names at all).
  The existing shape-mismatch check already skipped *deduping* such a feature but let the
  mismatched names flow into `ds.action_names`/`state_names` anyway, risking every
  name-based check (gripper, sync, angular-pair, quaternion, unused-side detection)
  misaligning a few wrong-but-real-looking names against the wrong dims of a wider array.
  Now falls back to `None` the same way a structured sub-feature's own mismatched names
  already did. No-op on this dataset's score/flags and on the full validation set; `pytest
  -m network` passes. See the "Next up" entry for full details.
- 2026-12-17: Fixed `check_smoothness` flagging a commanded-velocity action dim's
  legitimate instant start/stop as an "abrupt action jump", found on
  `BitRobot/HIW-500-LeRobot` (its `pivot_vx`/`pivot_vy`/`pivot_vyaw` mobile-base velocity
  command dims, not caught by any existing gripper/name or statistical-outlier
  exclusion): mean score 74.2 (`smoothness` x23, 7/20 below 70) -> mean 90.4 (`smoothness`
  x7, 2/20 below 70). New `ctx.velocity_dims`/`_is_velocity_command_dim` exclude a
  `*_v<axis>`/`*vel*`-named dim from spike/jump detection and the LDLJ trajectory the same
  way a gripper dim already is. See the "Next up" entry for full details.
- 2026-12-18: Fixed `check_smoothness` flagging an OpenArm-family robot's gripper
  actuator as an abrupt action jump when its name carries no gripper-related word at all
  (a bare per-side numbered joint index, e.g. `RJ8.pos`/`LJ8.pos`), found on
  `ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam`: mean score 92.8
  (`smoothness` x20, every loaded episode) -> 100.0 (0 flags). New
  `checks._numbered_joint_last_dim_candidates`/`_is_near_binary_numbered_joint_dim`
  propose the highest-numbered dim of a complete, contiguous numbered-joint sequence
  (covering three different real naming conventions found across independent OpenArm
  datasets) and only merge it into `ctx.gripper_dims` once the data itself confirms a
  near-binary actuator, so an ordinary last joint in a numbered sequence with a genuine
  gripper named separately (`Syanyizhe/openarm_move`, `gtgando/openarm_cube_
  pickplace_v4`) is correctly left alone. See the "Next up" entry for full details.
- 2026-12-19: Fixed `check_gripper_chatter` never looking at a numbered-joint-sequence
  gripper (e.g. `RJ8.pos`), the deferred follow-up from the 2026-12-18 entry above:
  `ctx.gripper_chatter_dims` was computed from the name-matched `gripper_dims` list
  *before* `DatasetContext.build` merged in a numbered-joint-sequence gripper confirmed
  from the data, so the check returned immediately regardless of how chattery that
  gripper's data was. Moved the `_gripper_chatter_dims` call to after the merge. New
  tests inject real rapid toggling into the existing numbered-joint-gripper fixture and
  confirm `evaluate()` now flags it. No real dataset with this specific defect has been
  found yet, so this closes a detection gap rather than fixing an observed false
  negative; the three known real numbered-joint-gripper datasets
  (`ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam`,
  `largrobotics/openarm_pick_place`, re-checked this run) still score 100.0/0 flags, as
  expected since neither has a chattery gripper. See the "Next up" entry for full details.

- 2026-12-20: Fixed `_is_near_binary_numbered_joint_dim` merging a frozen (barely-moving)
  joint into `gripper_dims`, since a handful of distinct rounded values can come from
  sensor noise around a fixed resting position just as easily as a real gripper's snap.
  Found on `PraneethSomisetty1/bimanual-widowxai-handover-cube1`/`-cube8` (2-episode
  test/dry-run recordings): `right_joint_5.pos`, an ordinary wrist joint with a
  0.0015 rad whole-dataset range, was wrongly treated as a gripper and flagged
  `gripper_chatter` on pure noise (mean score 76.5/67.5). Requiring a candidate to also
  span `Config.numbered_joint_gripper_min_range` (0.1 rad) fixes both (90.0/87.5,
  `gripper_chatter` gone) with no change to `ethanCSL/openarm_pringles_lerobot_real_10_
  v01_to_sim_3cam`/`largrobotics/openarm_pick_place` (still 100.0/0 flags) or the rest of
  the validation set. `pytest -m network` passes. See "Next up" for detail.

- 2026-12-21: Fixed `check_gripper_chatter` flagging a dexterous hand's finger joint whose
  per-episode open/close span is itself dominated by its own sensor jitter, not a
  deliberate two-position snap. Found on `unitreerobotics/G1_Dex3_Pouring_Dataset`: its
  `kLeftHandMiddle0`/`kLeftHandIndex0` finger dims only ever move ~0.01-0.04 rad per
  episode, so the span-derived hysteresis band ends up as narrow as the dim's own ordinary
  per-frame noise, causing 4/15 episodes to carry a spurious `gripper_chatter` flag.
  Requiring the band to be at least `Config.gripper_chatter_band_noise_ratio` (8x) the
  dim's own median per-frame step in that episode fixes it (mean 98.0, `gripper_chatter`
  gone; `length`/`duplicate` flags on the same dataset unaffected) with byte-identical
  scores/flags on the full existing validation set plus
  `unitreerobotics/G1_Dex1_Assembling_Motor`, `RoboCOIN/AI2_Alphabot_2_pick_stirring_rod`
  and `PraneethSomisetty1/bimanual-widowxai-handover-cube1`. `pytest -m network` passes.
  See "Next up" for detail.

- 2026-12-21: Fixed `check_gripper_chatter` flagging a bimanual gripper's own scripted
  end-of-episode release gesture, present in nearly every episode of a real dataset, as
  per-episode chatter. Found on `murobotics/handumi-towel-piper-562-640` (a bimanual
  towel-folding task): 137/562 episodes carried a `gripper_chatter` flag, every one on the
  same two-stage open-close-open-close "put it down and let go" gesture a few seconds
  before the episode ends, present in every episode but landing inside the 1.0s counting
  window only some of the time. Excluding a toggle cluster that recurs within the final
  6.0s of nearly every episode (`_dataset_wide_gripper_release_tail_dims`) drops the
  flagged count to 1/562 (mean 96.9 -> 99.8) with the full existing validation set and
  every prior real gripper_chatter validation dataset unchanged. `pytest -m network`
  passes. See "Next up" for detail.

- 2026-12-23: Fixed `check_smoothness` flagging a single-frame, first-sample glitch at the
  start of nearly every episode as an "abrupt action jump," when it lands on a different
  action dim each time. Found on `unitreerobotics/G1_WBT_Inspire_Sort_Fruit` (a bimanual
  whole-body-tracking humanoid with a heavily redundant, 78-dim action space): 10/15
  episodes (130/200 on the full dataset) carried the flag, always at step-index 0, but on a
  different redundant pose dim each time, so the existing per-dim
  `_dataset_wide_start_transient_dims` fix (which requires the *same* dim to recur) never
  caught it. Adding `_dataset_wide_start_frame_glitch`, which looks for a big step on *any*
  dim at step-index 0 across a lower `min_frac` (0.5, vs. the per-dim test's 0.9) of
  episodes, drops the full-dataset mean from 96.5 (`smoothness` x130) to 99.7 (`smoothness`
  x8, all genuine mid-episode flags) with byte-identical scores/flags on the full existing
  validation set and six prior real smoothness/gripper_chatter validation datasets.
  `pytest -m network` passes. See "Next up" for detail and a follow-up found on
  `unitreerobotics/G1_Dex1_Insert_Electronic_Components`.
- 2026-12-25: Recover per-dim names for a literal `action`/`observation.state` feature from
  its own structured sub-features when its own declared `names` are unusable (e.g. a bare
  per-dim index). Fixes `check_smoothness` flagging `lookas/astra_grab_floor_toys_base_cmd_
  pos`'s nameless gripper dim (found only by its structured sub-feature key, `gripper_r`) as
  an abrupt action jump. Validated on the real dataset (full 50 episodes): mean 80.2 -> 90.8,
  `smoothness` x50 -> x48. Full existing validation set unchanged. See "Next up" for detail.
- 2026-12-26: Fixed the loader crashing on a stray non-LeRobot `.parquet` file under `data/`
  (`_read_frames` globbed every `*.parquet` file there with no filtering). Found on a real
  Hub dataset (`jackvial/koch_test`): a stray `data/train-00000-of-00001.parquet` left over
  from an older upload inflated frame counts and crashed `demoqc score` with `ValueError:
  cannot convert float NaN to integer` on its phantom episode's unpopulated `task_index`.
  Now filters files against `meta/info.json`'s own `data_path` naming convention and warns
  about anything skipped. Validated on the real dataset (now loads 2 episodes/1192 frames,
  matching `meta/info.json` exactly) and the full existing validation set (byte-identical).
  `pytest -m network` passes. See "Next up" for detail.
- 2026-12-27: Fixed `check_staleness` flagging nearly every moving frame as a stale
  sensor read when `observation.state` is a dataset-wide-constant placeholder (the
  bit-for-bit repeat test trivially fires on every transition when the whole column
  never varies, same as the already-handled constant-*action* case, just for the other
  column). Found on `lerobot/cmu_franka_exploration_dataset`: mean 89.3 (`stale_state`
  x89) -> 100.0 (0 flags) on the full 199 episodes. Full existing validation set
  unchanged; scanned 20 other real datasets beyond it with no other issue found.
  `pytest -m network` passes. See "Next up" for detail.
- 2026-12-28: Fixed a corrupted Parquet file crashing `demoqc score`/`dedupe`/`export`/
  `push-report` with a bare, pathless `pyarrow.lib.ArrowInvalid` message instead of the
  one-line, file-naming `demoqc: ...` error every other load failure already gets. Found
  on a real Hub dataset (`bangboomtata/humanoid-pick-cube`): its `meta/episodes/chunk-000/
  file-000.parquet` is genuinely truncated as uploaded (right size per the Hub's own
  metadata, correct leading magic bytes, missing the trailing footer magic). Every direct
  Parquet read in `dataset.py` now goes through new `_read_parquet_schema`/
  `_read_parquet_table` wrappers that fold the file's path into the error, the same
  pattern already used for a malformed JSON metadata file. Full existing validation set
  byte-identical (confirmed via `git stash`); scanned ~90 other real datasets across three
  sessions this run (humanoids, drones, tactile sensors, spacemouse teleop, LeKiwi mobile
  bases, MimicGen-style generated trajectories) with no other crash and no other clearly
  miscalibrated check found -- one ambiguous finding (a MimicGen dataset,
  `iantc104/RPL-UR5-PegInsert-Mimic-v0`, whose 6D-rotation action dims carry a recurring
  but per-episode-varying mid-episode orientation jump) was investigated but not acted on:
  even a deliberately loose dataset-wide "any dim, first few frames" test falls short of
  this tool's own existing confidence floor (7/15 episodes, 47%, vs. the 50% floor
  `_dataset_wide_start_frame_glitch` already uses for an analogous case), and the jump
  could equally be a real trajectory-generation artifact or a genuine defect worth
  flagging -- left alone rather than guessed at, consistent with how this file already
  defers similarly ambiguous single-dataset findings elsewhere. `pytest -m network`
  passes. See "Next up" for detail.

- 2026-12-29: Scoped `check_smoothness`'s "jerkier than peers" (LDLJ) peer comparison by
  task instead of across the whole dataset, fixing a false positive on
  `villekuosmanen/kitchen_interactions` (17 kitchen tasks): a single-arm task's episodes
  were flagged "much jerkier than peers" purely for being compared against a different,
  multi-step bimanual task's own typical jerk. `demoqc score --max-episodes 15` went from
  mean 95.8 (`smoothness` x4) to mean 99.4 (0 flags); `--max-episodes 20/25/30/40` all
  similarly fixed. Full existing validation set unchanged. `pytest -m network` passes. See
  "Next up" for detail.
- 2026-12-30: Scoped `check_relative`'s "unusually short/long" `length` comparison by
  task too, the deferred follow-up from the LDLJ fix above. Fixed a false positive on
  `villekuosmanen/move_objects_multitask` (58 tasks): a 3-episode "pick up the large pot"
  task's longest episode was flagged "unusually long" purely for being compared against
  57 much quicker tasks' dataset-wide median. `demoqc score` on the full 140 episodes went
  from mean 98.1 (`length` x1, the false positive) to mean 98.0 (`length` x3, confirmed
  genuine within-task aborts/overruns the old comparison was masking). Full existing
  validation set unchanged. `pytest -m network` passes. See "Next up" for detail.
- 2026-12-30: Excluded a dim whose step is big somewhere in the final few seconds of
  nearly every episode (the mirror image of the existing start-of-episode transient
  exclusion, anchored by time rather than frame count, and by "some dim, different each
  time" rather than one specific dim). Fixed a false positive on
  `etince11e/bi_arx5_quest_webxr_test` (a VR/WebXR-teleoperated bimanual arm): all 15/15
  episodes carried an "abrupt action jump(s)" flag from the end-effector's commanded pose
  snapping back toward a near-upright orientation the instant the VR controller is
  released, mean score 88.4 -> 93.4 (`smoothness` x15 -> x1, the one remaining flag a
  genuine, unrelated mid-episode jump). Full existing validation set unchanged.
  `pytest -m network` passes. See "Next up" for detail.
- 2026-12-31: Fixed `_dataset_wide_start_frame_glitch`'s suppression leaving a residual
  "abrupt action jump" when the artifact is a same-dim reversal spanning step-index 0 and
  1 (a corrupted single sample that reverts by the next frame) instead of a one-sided jump
  at step-index 0 alone. Found on `unitreerobotics/G1_WBT_Inspire_Push_Wheelchair`: its
  `base_command.vx` spikes for exactly one frame near the start of 8/15 episodes and
  reverts on its own, mean score 94.1 -> 96.7 (`smoothness` x9 -> x2, the two remaining
  flags genuine mid-episode jumps). Full existing validation set unchanged.
  `pytest -m network` passes. See "Next up" for detail.
- 2027-01-01: Fixed `find_duplicates`'s near-duplicate distance including action dims
  `check_smoothness` already excludes as carrying no usable motion signal (gripper,
  velocity-command, unused-side, noise/scale-outlier and near-constant dims). Found on
  `inaas/dual_needle_psm2_wrist`: two near-constant position dims alone roughly doubled
  every pairwise nearest-neighbour distance, diluting the signal the adaptive
  near-duplicate threshold depends on and masking a spurious "near-duplicate of episode 0
  (distance 9.325)" flag as a plausible-looking number; fixing it drops the mean score
  89.0 -> 90.7 (`duplicate` x1 -> none). Also closes the gripper-re-grip false negative
  this shares with the already-fixed LDLJ case (`shylee/so100_cube`). `demoqc dedupe` on
  the full existing validation set is unchanged ("no duplicate episodes found" on all
  five). `pytest -m network` passes. See "Next up" for detail.
