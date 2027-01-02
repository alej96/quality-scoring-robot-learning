# demoqc: quality scoring for robot-learning datasets

Community teleoperation datasets are full of jerky demos, dropped frames, idle time,
bad syncs and near-duplicate episodes. Training on them wastes compute and teaches
policies to hesitate. `demoqc` scores every episode of a
[LeRobot](https://github.com/huggingface/lerobot)-format dataset, explains what is wrong,
and tells you what to trim or drop.

- Works on a local dataset directory or straight from the Hugging Face Hub
- Reads only metadata and parquet data; videos are never downloaded, except for the
  opt-in `--decode-video` check on an already-local dataset
- Supports LeRobot v2.x (per-episode files) and v3.0 (consolidated files)
- Thresholds adapt to each dataset (robust statistics across its episodes), so the same
  defaults work for an SO-101 arm at 30 fps and a 2-D PushT agent at 10 fps

## Install

```bash
pip install git+https://github.com/alej96/quality-scoring-robot-learning
```

## Usage

```bash
demoqc score lerobot/svla_so101_pickplace
demoqc score ./my_dataset --json report.json --csv report.csv --min-score 80
demoqc score user/dataset --fail-under 85   # non-zero exit for CI gates
demoqc score user/dataset --md report.md    # Markdown summary for a dataset card or PR
demoqc dedupe user/dataset --json dupes.json  # exact and near-duplicate episodes

# score user/dataset and open a Hub PR on it with the report (needs a write token)
demoqc push-report user/dataset
demoqc push-report user/dataset --dry-run -o ./preview  # write the files locally instead

# write a cleaned copy (LeRobot v3.0) without the episodes below --min-score
demoqc score user/dataset --json report.json --min-score 80
demoqc export user/dataset --keep-from report.json -o ./clean_dataset

# or skip the separate score --json run and score+export in one step
demoqc export user/dataset --min-score 80 -o ./clean_dataset

# also cut each kept episode's idle start/end frames
demoqc export user/dataset --keep-from report.json --apply-trim -o ./clean_dataset

# also copy (and, for v2.x, rename) the source's video files -- local datasets only
demoqc export ./my_dataset --min-score 80 --copy-videos -o ./clean_dataset

# or symlink them instead, to avoid duplicating video data on disk
demoqc export ./my_dataset --min-score 80 --symlink-videos -o ./clean_dataset
```

Example (real output, abridged):

```
masato-ka/so100_cutlery_handling_simple  (LeRobot v2.1, so100, 30 fps)
50 episodes, 29853 frames
score: mean 93.3, median 94.1; 0 below 70
trimmable idle: 181.6s
flags: idle x52

lowest-scoring episodes (top 3):
  ep    37  score  80.8    19.9s
      [info] idle: 10.2s idle at start/end (lead 1.2s, trail 9.0s); trim to frames [28, 336)
      [warn] idle: idle 58% of the episode
```

The JSON report (`schema_version: 1`) contains, per episode, a 0-100 `score`, every
`flag` with its severity and penalty, raw `metrics`, and a suggested `trim` frame range.
`summary.keep` lists the episodes at or above `--min-score`.

`--md report.md` writes the same summary as a Markdown file: score and flag tables, the
duplicate-group counts, and a table of the lowest-scoring episodes, ready to paste into a
Hugging Face dataset card or a GitHub/Hub pull request.

## Exporting a cleaned dataset

`demoqc export <source> --keep-from report.json -o <dir>` writes a LeRobot dataset (**v3.0**
or **v2.x**, matching the source) that contains only the episodes in the report's
`summary.keep`. Pass `--min-score N` instead of `--keep-from` to score the dataset in the
same command (at default thresholds) and keep everything scoring `N` or above, without a
separate `demoqc score --json` run first; `--keep-from` and `--min-score` are mutually
exclusive and exactly one is required. It does what filtering rows by hand gets wrong:
episodes are renumbered `0..k-1`, the global `index` stays contiguous, per-episode metadata
gets the new indices,
`meta/info.json` totals and `splits` are updated, and `meta/stats.json` (plus any per-episode
`index`/`episode_index` stats) is recomputed for the kept episodes, so the normalisation
statistics no longer include the episodes you dropped. Tabular features are recomputed
exactly; video features are combined from the per-episode stats, when the source has them
(some real datasets ship no `meta/stats.json` at all; export leaves a warning and writes none,
rather than guessing).

Only tabular data and metadata are written by default; videos are never read or copied. For
**v3.0**, their time spans and file indices are unchanged, so copy the source `videos/`
directory into the output to train on it. For **v2.x**, a video file is named after its
episode's index directly (`episode_<n>.mp4`), so renumbering episodes means each kept
episode's video files (every camera) must be renamed from `episode_<old index>.mp4` to
`episode_<new index>.mp4` before training on the export; `demoqc export` prints a warning
with the exact rule (new index = position in `kept`) since it never touches the video files
itself. The report must come from the same dataset (episode and frame counts are checked).

Pass `--copy-videos` to have `demoqc export` do this itself for a **local** source: it copies
(and, for v2.x, renames) each video file next to the export, as raw bytes — never reading,
decoding or re-encoding them, so no video dependency is needed. It's a no-op (with a warning)
if the source has no `videos/` directory on disk, and the CLI rejects it for a Hub source
up front, since videos are never downloaded by this tool. With `--apply-trim`, a copied v3.0
video is already aligned (its per-episode time span was narrowed in the metadata); a copied
v2.x video still covers the whole original episode and must still be cut to the `trim` frame
range from the report, as `demoqc export` warns.

`--symlink-videos` does the same job (copy for v3.0, copy+rename for v2.x) but with symlinks
instead of byte copies: a single `videos/` symlink for v3.0 (its directory is unchanged, so one
link is enough), or one symlink per kept-and-renamed video file for v2.x. This uses no extra
disk space — useful on a large dataset where `--copy-videos` would double the video size on
disk — but makes the export depend on the source directory staying where it is; move or delete
the source and the exported videos stop resolving. `--copy-videos` and `--symlink-videos` are
mutually exclusive.

`--apply-trim` additionally cuts each kept episode's idle start/end frames, using the same
`trim` range `demoqc score` suggests: `frame_index` and `index` are renumbered and `timestamp`
is shifted so the episode still starts near 0. Episodes with no suggested trim are kept in
full. For **v3.0**, `meta/episodes`' `length` and each camera's
`videos/*/from_timestamp`/`to_timestamp` are also narrowed by the same number of frames, so the
(uncopied, unmodified) video file's window for that episode still lines up with the trimmed
data. For **v2.x**, `meta/episodes.jsonl`'s `length` is updated the same way, but a v2.x video
file has no per-episode time span stored in its metadata to narrow instead -- it simply covers
the whole original episode -- so `demoqc export` prints an additional warning: the video itself
must be cut to the same `trim` frame range (on top of being renamed) before training on the
export, or it will run longer than the now-trimmed data.

## Duplicate episode indices in the source metadata

A real community dataset can end up with the same `episode_index` assigned to two
unrelated recordings -- usually a second recording/upload session that renumbered from 0
instead of continuing from where an earlier version of the dataset left off. Grouping
frames by `episode_index` (how this loader stays agnostic to each format's file layout)
would otherwise silently concatenate the two recordings into one nonsense "episode": wrong
length, a pile of non-increasing timestamp steps, and a cascade of bogus flags on every
other check. `demoqc` detects this in the dataset's own metadata (`meta/episodes/*.parquet`
on v3.0, `meta/episodes.jsonl` on v2.x) up front, drops every episode index that appears
more than once (there's no way to tell which recording is the real one) instead of merging
or guessing, and prints a warning naming the affected indices so the rest of the dataset
still scores cleanly. Explicitly requesting one of those indices via `--episodes` raises a
clear error instead of the generic "not in the dataset" one.

## A v2.x episode file whose `episode_index` disagrees with its own filename

LeRobot v2.x stores one episode per parquet file, named `episode_<index>.parquet` directly
from that episode's index -- `meta/episodes.jsonl` and every other piece of metadata
(episode stats, video paths) are keyed on that same, filename-derived numbering. A real
dataset's recording tool can delete a bad take and renumber the remaining files and
`episodes.jsonl` entries contiguously afterwards, without rewriting the stale,
pre-deletion `episode_index` values baked into each file's own rows -- so a file named
`episode_000014.parquet` can carry `episode_index=16` in every one of its rows. Grouping
frames by that stale column instead of the filename silently misattributes whole files'
worth of frames to the wrong episode: some episodes vanish from the loaded set entirely
(none of their real frames match any requested index) while others gain another file's
frames, producing bogus `metadata` flags ("metadata says N frames, data has M") and losing
episodes outright under `--episodes`/`--max-episodes`. `demoqc` treats the filename as
authoritative for a v2.x data file -- the same assumption every other part of the dataset's
own metadata already makes -- and prints a warning naming the affected files instead of
scoring a dataset with misattributed frames.

## Datasets with a structured `action`/`observation.state` feature

Some real datasets (e.g. a car-driving dataset with a mixed continuous/discrete action
space, or structured per-signal state) have no flat `action`/`observation.state` feature in
`meta/info.json` at all; instead they store this data under per-key dotted feature names
like `action.continuous`/`action.discrete`/`observation.state.vehicle`. `demoqc`
reconstructs a flat `action`/`observation.state` array by concatenating every such
sub-feature (in `meta/info.json`'s own order), so every check gets the same real signal it
would on a dataset with the literal feature. A `string`-typed sub-feature (e.g. a
categorical road-surface or lighting label) can't be concatenated into a numeric array and
carries no signal any check reads, so it's skipped; a sub-feature whose declared `shape`
doesn't actually hold row-to-row (e.g. a variable-length list that round-trips ragged) is
also skipped rather than crashing the load, so one malformed sub-feature doesn't lose every
other, well-formed one. If a dataset has no literal feature *and* no numeric structured
sub-features to reconstruct from, every episode loads with no action/state data at all, and
a `demoqc score` on it prints a warning naming it (`no action or observation.state feature
in meta/info.json; ...`) instead of silently scoring as if the dataset were clean. Most
checks need this data and are silently skipped, same as they already are per-episode when a
value is missing; duplicate detection in particular is excluded from this rather than
comparing nothing to nothing, which previously flagged nearly every episode of such a
dataset as an "exact duplicate" of the first one.

Some real datasets go further and declare the *same* physical signal twice under two
different structured sub-features (e.g. a humanoid's `action.lower_body` group and its
separate `action.left_leg`/`action.right_leg` groups both carrying the same leg joints).
Concatenating every sub-feature unconditionally would count each duplicated dim twice in
the reconstructed array -- doubling a real `smoothness` jump's flag count, and skewing any
check that averages across all action dims (idle speed, near-duplicate distance) toward the
duplicated signal. `demoqc` drops a later sub-feature dim that's byte-identical to an
earlier one (by `meta/info.json`'s own feature order) and prints a warning naming the
dropped and kept dim, instead of silently double-counting it.

A real dataset can carry the same defect even with a perfectly ordinary, literal (not
structured) `action`/`observation.state` feature: its own `meta/info.json` `names` list can
name a mobile-base position dim and a separately-named "velocity" dim (e.g.
`base_pos_x_m`/`base_vel_x_m_s`) that turn out to carry the exact same recorded values
throughout -- not an independent measurement or its derivative, just a column duplicated
under a second, mislabeled name. `demoqc` runs the same byte-for-byte dedup on a literal
feature's own dims, not just on sub-features reconstructed from a structured one, and warns
the same way.

A dim that never varies at all (every value in the whole loaded dataset is the same, almost
always 0) can trivially "match" another always-constant dim with no real signal behind the
coincidence: a real dataset's `action.base_vel` (`vx`/`vy`/`omega`) and a separate
`action.lift_cmd`, on a bimanual arm with no wheeled base or lift mechanism, are four
physically unrelated, never-populated placeholder dims that all happen to sit at the same
constant value. Reporting that as "dim X duplicates dim Y" would wrongly imply the same
mislabeled/duplicated-signal defect as the two real cases above; `demoqc` still drops these
inert dims (an always-constant dim adds nothing to keep around), but names them separately as
unused placeholders (`N dim(s) never vary and were dropped as unused placeholders`) rather
than duplicates, so the warning matches what's actually wrong (or not wrong) with the data.

A real dataset can have a literal `action`/`observation.state` feature whose own `names`
are present but unusable (e.g. a bare per-dim index like `[0, 1, ..., 17]`, read the same
as no `names` at all) while *also* declaring named structured sub-features
(`action.gripper_r`, `action.base`, ...) that it was itself assembled from. `demoqc`
recovers real per-dim names for the literal column from those sub-features, walking them in
`meta/info.json`'s own declared order and accepting one only once its own data is
byte-for-byte equal to the next slice of the literal column -- so a sub-feature that isn't
actually part of the literal data at all (e.g. a redundant forward-kinematics-derived pose
declared alongside the real joint command) is skipped rather than misaligning everything
after it, and nothing is ever guessed from name alone. Found on a real Hub dataset
(`lookas/astra_grab_floor_toys_base_cmd_pos`): with no usable name anywhere, its one real
gripper dim (`gripper_r`, named only by position before this fix) stayed in `smoothness`
spike/jump detection like an ordinary joint, since gripper exclusion is name-based; 48/50
episodes carried a spurious "abrupt action jump(s)" flag from its own ordinary, if coarsely
time-sampled, open/close motion (mean score 80.2 -> 90.8 once named and excluded like any
other recognized gripper).

## A placeholder `action`/`observation.state` feature

Some real datasets (e.g. an egocentric hand-tracking recording) declare a real
`action`/`observation.state` feature with real per-dim names, and it loads fine -- but every
value in it, across every episode, is bit-identical (an unpopulated placeholder shipped as
all zero, say, because the real signal lives in a video or sensor stream `demoqc` doesn't
read). `idle`'s absolute "no motion detected" fallback correctly flags every single episode
as a result, since nothing in that data ever moves; without an explanation, that reads as
every demo independently failing to record, rather than the actual cause. `demoqc score`
prints a warning naming it (`action and observation.state never vary across any frame in
this dataset; ...`) so a dataset-wide wall of `idle` flags isn't mistaken for a pile of
unrelated recording failures.

A real dataset can have this placeholder on `observation.state` alone, with `action`
carrying real signal (e.g. `lerobot/cmu_franka_exploration_dataset`). `stale_state` looks
for `observation.state` repeated bit-for-bit while `action` moves, and a `state` that never
varies anywhere in the dataset trivially "repeats" on every single transition -- so instead
of a handful of genuinely frozen frames, the flag fires on nearly every moving frame of
nearly every episode. `demoqc score` excludes `stale_state` entirely once `observation.state`
is this dataset-wide constant, the same way `idle` is already explained rather than
misread as a per-episode defect.

## A camera that's never populated

Some real datasets configure a camera (e.g. an IR stream alongside the main RGB cameras)
that LeRobot's own per-episode pixel mean/std reports as exactly zero mean and zero std in
**every** episode, while every other camera in the dataset has ordinary, varying, non-zero
stats throughout. `camera`'s "disconnected camera or lens cap?" framing assumes an
independent, per-recording hardware failure, and that explanation falls apart when the same
camera is "disconnected" on literally every single episode -- there's no one episode to fix
or drop. `demoqc score` excludes a camera from the `camera` check once it's near-black in
every episode that reports stats for it, so an unused/unpopulated sensor stream doesn't bury
an otherwise-clean dataset's score under a problem no episode can be trimmed or dropped to
fix. If *every* camera in the dataset would qualify, none are excluded, since a dataset with
no working camera at all is a real, dataset-wide defect worth surfacing loudly.

## What it checks

| Check | Detects | How |
|---|---|---|
| `timing` | dropped frames, non-monotonic or missing timestamps | timestamp gaps vs `1/fps`, `frame_index` continuity |
| `metadata` | episode length in metadata ≠ frames in data | `meta/episodes` vs data |
| `integrity` | corrupted write or sensor glitch: NaN/Inf in `action` or `observation.state` | non-finite values per episode |
| `video_sync` | video segment duration ≠ data duration (v3.0) | `videos/*/from_timestamp`, `to_timestamp` |
| `camera` | a camera near-black for a whole episode (disconnected, lens cap) | per-episode pixel mean/std LeRobot already writes to its metadata; no video is ever opened; a camera near-black in *every* episode of the dataset is excluded as an unused/unpopulated sensor rather than a per-episode disconnection |
| `video_freeze` | a camera going black, freezing on one frame while the robot moves, or a video file failing to decode, partway through an episode | decode sampled frames and look for a partial near-black run, a near-identical run of frames during commanded motion, or a decode error; opt-in (`--decode-video`), see below |
| `idle` | dead time at start/end (trimmable), long pauses, mostly-idle demos | action speed below 10% of the dataset's 75th-percentile speed |
| `smoothness` | single-frame glitches, abrupt jumps, demos far jerkier than their peers | per-dimension step size vs dataset p99; log dimensionless jerk (LDLJ) robust z-score; a dim found to be a radian angle wrapped to [-π, π] (e.g. `eef_rot_euler_z`) is diffed on the circle, so a normal wrap-around crossing isn't mistaken for a jump; paired `_x_rad`/`_z_rad` axes of the same Euler-angle rotation whose combined step cancels out aren't mistaken for a jump either (a gimbal-lock representation artifact, not real motion); a dim whose own typical step size is a wild outlier among the dataset's other dims (e.g. an unused torso/neck joint, moved by nothing but its own sensor noise) is excluded from spike/jump detection entirely, and so is a dim whose own range (not just its step size) is a wild outlier -- a barely-used joint whose tiny noise, once divided by its own equally tiny range, can otherwise look like a normal dim's step size; on a bimanual robot, a whole unused "left"/"right" side (every one of its dims' own range decisively, consistently smaller than its named counterpart on the other side, e.g. a single-arm task on a dual-arm robot) is excluded the same way even though it's too large a fraction of the dataset's dims for those two tests alone to separate out; a gripper dim (named `*gripper*`, a VR-teleop controller's `*trigger*`/`*squeeze*`, a dexterous hand's `*hand_joint*`, a bare `*finger*` command, a vendor `*fig6d*` hand-pose group, a plain `*hand_cmd*` actuator command, or a per-finger `*hand_thumb*`/`*hand_index*`/`*hand_middle*`/`*hand_ring*`/`*hand_pinky*` under any mix of underscore or CamelCase separators) is excluded from spike/jump detection too, since its rare, deliberate full-range snap during a grasp/release is invisible to a percentile-based baseline and `gripper_chatter` already covers real gripper misbehaviour (found on `unitreerobotics/G1_WBT_Inspire_Take_Plates_Into_Dishwasher`, whose `hand_cmd.hand_cmd_0`/`hand_cmd_3`/`hand_cmd_4` dims -- a structured `hand_cmd` sub-feature numbered plainly, with no "finger"/"fig6d"/per-finger-name word in it -- alone caused every one of its first 15 episodes to carry a spurious "abrupt action jump(s)" flag, mean score 83.5 -> 88.8 once excluded) (the same gripper dim is also excluded from the "jerkier than peers" LDLJ trajectory below, since one snap's near-instantaneous jerk dwarfs any continuous joint's and an episode that simply grasps twice instead of once would otherwise read as drastically jerkier with no change to how smoothly the arm itself moved); the highest-numbered dim of a contiguous, same-prefix numbered-joint sequence of at least 5 members (e.g. `RJ1.pos`..`RJ8.pos`, `openarm_joint1`..`openarm_joint8`, `left_motor_1.pos`..`left_motor_8.pos`) is excluded the same way once the data itself confirms it's a near-binary actuator (at most 8 distinct values across the whole dataset, spanning a real range of at least 0.1 rad -- a joint that merely sits still for the whole dataset can round down to a handful of distinct values from its own sensor noise alone, which isn't a deliberate open/close snap; found wrongly merged this way on `PraneethSomisetty1/bimanual-widowxai-handover-cube1`, a 2-episode recording where every joint barely moves, producing a spurious `gripper_chatter` flag on pure noise) rather than an ordinary last joint in the sequence (e.g. a genuine wrist roll) -- found on several real OpenArm-family Hub datasets (a 7-DOF arm plus one gripper joint, named with nothing but a per-side sequential joint index and no word like "gripper" at all), e.g. `ethanCSL/openarm_pringles_lerobot_real_10_v01_to_sim_3cam`, whose `RJ8.pos`/`LJ8.pos` dims alone caused 20/20 episodes to carry a spurious "abrupt action jump(s)" flag (mean score 92.8); a commanded-velocity dim (named with the terse `*_v<axis>` convention, e.g. `pivot_vx`/`pivot_vyaw`, or the spelled-out `*vel*`/`*velocity*` convention, e.g. `base_vel_x_m_s`) is excluded from spike/jump detection and the LDLJ trajectory the same way, since a human instantly starting or stopping a commanded rate (a teleop joystick tapping a mobile base's drive controls) is normal operator behaviour, not jerkiness, unlike the same instantaneous change on a position/pose dim -- found on `BitRobot/HIW-500-LeRobot`, whose `pivot_vx` dim alone caused 19/20 episodes to carry a spurious "abrupt action jump(s)" flag (mean score 74.2, up to 70 "jumps" in a single episode); a group of 4 action dims found to be a unit quaternion (e.g. `left_ee.qw`/`qx`/`qy`/`qz`, confirmed by their sum-of-squares staying at 1 across the whole dataset, not just by name) has its sign made continuous frame-to-frame, so an arbitrary sign flip between two frames -- `q` and `-q` represent the exact same orientation -- isn't mistaken for all 4 dims jumping by their full range at once; a pair of dims found to be a *half* unit quaternion (e.g. a wheeled base's yaw stored as `base_orient_quat_w`/`quat_z`, with no `qx`/`qy` feature at all) has its step replaced by the actual rotation angle recovered via `atan2`, so an ordinary, modest, perfectly smooth turn isn't mistaken for an abrupt jump just because `cos(theta/2)` barely moves near `theta=0` while its own dataset-wide scale is equally tiny; a group of 3 dims (e.g. `eef_rot_euler_x/y/z_rad`) found to be an axis-angle *rotation vector*, not independent Euler angles (confirmed by its combined norm staying bounded by and reaching close to π, not just by name), can have its sign flip outright whenever the rotation angle it encodes passes through π -- a rotation by θ about an axis is the same orientation as θ about the negated axis only at θ=π, so a vector held near `+π·axis` and then `-π·axis` isn't mistaken for the robot spinning its wrist by a full rotation; consecutive big-step frames on the same dim are one "jump" rather than one per frame (a sustained, continuous motion), and a short same-direction gap in that run (ordinary frame-to-frame measurement noise, not a pause) is bridged rather than splitting one real event into several; a dim whose step is big somewhere in the first few frames of *nearly every* episode in the dataset (e.g. a scripted/simulated policy resetting to the same fixed pose before each recording and snapping to the task's real start pose) has that start-of-episode step excluded, since it recurs identically across the dataset rather than in any one demo -- a later jump on the same dim, once the episode has settled into its own task, is unaffected, and a dataset where only some episodes start mid-motion still flags those; the mirror image at the other end of the episode -- a dim whose step is big somewhere in the final few seconds of *nearly every* episode (e.g. a VR/teleop controller's end-effector target snapping back toward a home/neutral pose the instant the operator releases it, still inside the recorded episode) -- is excluded the same way, using a time window rather than a fixed frame count since this kind of ending settles over a variable number of frames depending on how fast it happens; found on `etince11e/bi_arx5_quest_webxr_test` (a bimanual arm teleoperated via a VR/WebXR headset), whose 6D continuous-rotation `*_tcp.r1`..`r6` dims carried an "abrupt action jump(s)" flag on all 15/15 episodes, always within 0.6-3.1s of each episode's own last frame but on a different, inconsistent subset of the six rotation dims each time (mean score 88.4 -> 93.4 once excluded, smoothness flags x15 -> x1 -- the one remaining flag is a genuine, unrelated mid-episode jump); separately, a dim whose raw *value* (not just its step) is nearly identical across nearly every episode of the same task for a leading run of frames (e.g. a scripted multi-phase policy's deterministic reach-and-settle motion before it releases into the task's randomised target) has that whole shared run excluded too, regardless of how large any one episode's release happens to be -- this catches a scripted lead-in whose *release magnitude* varies enough per episode that only some of them would ever cross the step-size threshold on their own, and is scoped per task (grouped by each episode's own `task` string, when the dataset has one) so it still helps on a multi-task dataset, not just a single-task subset; the "jerkier than peers" (LDLJ) comparison itself is scoped per task the same way, so a task whose own motion is simply shorter or simpler isn't judged against a different task's typical jerk (found on `villekuosmanen/kitchen_interactions`, 17 kitchen tasks: a single-arm "pick up the microwave lid" task's episodes were flagged jerkier purely for being compared against a different, multi-step bimanual task loaded alongside them) |
| `stale_state` | `observation.state` frozen while the action moves (stale sensor reads) | bit-identical consecutive states during motion; flagged only if an episode's stale fraction materially exceeds the dataset's own baseline, so a robot whose state publishes slower than the logging fps (holding state for a frame on every episode) isn't flagged dataset-wide |
| `length` | demos with far less (aborted?) or far more activity than peers | robust z-score of active (trimmed) duration, scoped per task (grouped by each episode's own `task` string, when the dataset has one) so a task whose own demos are simply shorter or longer isn't judged against a different task's typical duration |
| `sync` | bad action/state sync (USB latency spikes, recorder bugs) | match action/`observation.state` dims by feature name (falls back to position if either stream lacks names; `names` grouped under a motor key, as ALOHA datasets do, is flattened first), cross-correlate per-dim velocities over ±0.5s; flag low peak correlation or a lag far from the dataset median -- a low-correlation flag also needs a material drop below the dataset's own median peak correlation once there are 5+ episodes to establish one, so an action encoding that never reaches a high correlation (e.g. an absolute end-effector pose in a different representation than `observation.state`) isn't flagged dataset-wide |
| `duplicate` | exact (re-run upload) and near-duplicate (repeated demo) episodes | hash of raw action/state for exact matches; L2 distance of resampled, trimmed, scaled action trajectories vs. the dataset's own nearest-neighbour distance distribution for near matches; a wrapped-angle dim (the same one `smoothness` excludes from plain diffing, e.g. `eef_rot_euler_z_rad`) is phase-unwrapped before resampling, so two near-identical demos whose shared motion happens to cross the +-π boundary a few frames apart aren't pushed apart by that crossing alone; a dim `smoothness` already excludes as carrying no usable motion signal (a gripper/velocity-command/unused-side dim, a noise- or scale-dominated outlier, or one that never moves beyond its own scale's noise floor) is excluded from this distance too, so it can't dilute or inflate how similar two episodes read -- found on a real Hub dataset (`inaas/dual_needle_psm2_wrist`), where two near-constant dims alone roughly doubled every pairwise distance in the dataset, and on the same `shylee/so100_cube`-style gripper re-grip case already fixed for `smoothness`'s jerk metric: an incidental second grasp must not make an otherwise-identical repeated demo read as less similar than it is |
| `gripper_chatter` | rapid open/close toggling (anxious squeeze, not a deliberate grasp) | find gripper dim(s) by feature name (`gripper`, `trigger`, `squeeze`, `hand_joint`, `finger`, `fig6d`, `hand_cmd`, or a per-finger `hand_thumb`/`hand_index`/`hand_middle`/`hand_ring`/`hand_pinky`, matched regardless of underscore or CamelCase separators, in `meta/info.json`'s `names`, flattened first if grouped under a motor key) plus the same numbered-joint-sequence gripper `smoothness` finds from the data itself (e.g. `RJ8.pos`, see below), since a dataset naming its gripper with nothing but a sequential joint index can chatter just like any literally-named one; hysteresis-debounced open/closed state, flag 4+ toggles within any 1s window; when a dataset logs both a VR controller's `trigger`/`squeeze` command axis and the actual gripper actuator position it drives, only the actuator is used, since the command axis's own transmission noise can dip across the hysteresis band without the gripper itself ever reacting; a gripper belonging to a whole unused bimanual side (the same "left"/"right" side `smoothness` already excludes, e.g. a single-arm task on a dual-arm robot) is excluded here too, since a raw actuator reading parked at its own sensor-quantization noise floor for the entire dataset can cross the hysteresis band on every quantization flip with no deliberate grasp ever happening; a dim whose per-episode hysteresis band isn't comfortably wider than its own median frame-to-frame step in that episode is skipped too, since a dexterous hand's finger joint can move continuously by small amounts (fine grip adjustment, not a two-position snap) with no real open/close at all -- found on `unitreerobotics/G1_Dex3_Pouring_Dataset`, whose `kLeftHandIndex0`/`kLeftHandMiddle0` finger dims only ever moved ~0.01-0.04 rad per episode, comparable to their own sensor jitter, causing 4/15 episodes to carry a spurious `gripper_chatter` flag |

The score starts at 100 and subtracts each flag's penalty. Info-level flags (such as
trimmable idle) cost little because they can be fixed automatically.

`demoqc score` includes a `duplicate_groups` summary and flags every episode in a group
except the lowest-indexed (kept) one. `demoqc dedupe <source>` runs duplicate detection on
its own and prints the groups (`--json` writes them out).

## Pushing a report to the Hub

`demoqc push-report <repo_id>` scores a Hub dataset and opens a pull request on its own
repo (`create_pr=True`, so nothing lands on the default branch without the owner's review)
adding `demoqc/report.json` and `demoqc/report.md` to it, so a dataset owner gets actionable
quality feedback without installing or running `demoqc` themselves. The PR description
includes a shields.io score badge (green ≥90, yellow ≥70, red below) linking to the uploaded
`report.md`, ready to paste into the repo's `README.md`:

```bash
demoqc push-report user/dataset                 # score at defaults and open the PR
demoqc push-report user/dataset --min-score 80 --token hf_...
demoqc push-report user/dataset --dry-run -o ./preview  # write demoqc/report.{json,md} locally
```

It takes the same `--config`, `--disable-check`, `--episodes`/`--max-episodes` and
`--min-score` options as `demoqc score`. Opening the PR needs a token with write access to
`repo_id` (`HF_TOKEN`, a cached `huggingface-cli login`, or `--token`); `--dry-run` writes
the same two files to `--output` instead, to preview the report (or run in an environment
with no write access) without touching the Hub at all.

## Configurable thresholds

Every threshold and penalty is a field of `demoqc.checks.Config`
(`src/demoqc/checks.py`), calibrated on public SO-100/SO-101 datasets. A different
embodiment, fps or operator style can warrant different values, so `score` and `dedupe`
take `--config FILE.toml` to override any subset of them:

```toml
# demoqc.toml
max_idle_fraction = 0.6          # this robot's task legitimately has long idle holds
gripper_chatter_min_toggles = 6  # this gripper is driven by a noisy analog stick
```

```bash
demoqc score user/dataset --config demoqc.toml
```

Unknown keys or values of the wrong type are rejected with an error naming the key, so a
typo fails loudly instead of being silently ignored. Keys not listed in the file keep their
default.

To turn off a check entirely (e.g. a dataset with no gripper but a noisy `sync` check
from an unsynced third camera clock, or duplicate detection on a dataset where every demo
is intentionally similar), pass `--disable-check NAME` to `demoqc score` once per check:

```bash
demoqc score user/dataset --disable-check gripper_chatter --disable-check sync
```

Valid names are `timing`, `metadata`, `integrity`, `video_sync`, `camera`, `video_freeze`,
`idle`, `smoothness`, `stale_state`, `sync`, `gripper_chatter`, `length` and `duplicate`; an
unknown name is rejected up front.
Disabling a check removes both its flags and its metrics from the report, and (for
`duplicate`) skips `duplicate_groups` and the duplicate-detection pass entirely.

## Scoring a subset of episodes

`demoqc score`, `demoqc dedupe`, `demoqc export` and `demoqc push-report` take `--episodes SPEC` (e.g. `0-99` or
`5,10,20-30`, comma-separated indices and/or ranges) and `--max-episodes N` to load only some
of a dataset's episodes, for trying the tool on a huge dataset (DROID-scale and up) without
loading all of it:

```bash
demoqc score user/huge-dataset --episodes 0-199 --json report.json
demoqc score user/huge-dataset --max-episodes 500   # just the first 500
demoqc export user/huge-dataset --episodes 0-199 --min-score 80 -o preview  # export just these
```

On `export`, episodes outside `--episodes`/`--max-episodes` are dropped unconditionally, even
if `--min-score` or a `--keep-from` report would otherwise keep them (they were never loaded,
so there is nothing to keep); a `--keep-from` report must have been produced by a `demoqc score`
run over the same subset, or it's rejected as made for a different dataset. The printed
`dropped episodes` list is capped at 20 indices (plus a count of the rest), since narrowing to
a small `--episodes` subset of a huge dataset can drop tens of thousands of episodes at once.

From the Hugging Face Hub, only the data file(s) that actually contain the requested
episodes are downloaded (metadata is always small and downloaded in full); locally, data
files that contain none of the requested episodes are never opened. On a v2.x dataset
(one file per episode) this is close to proportional: scoring 3 of 50 episodes of
`masato-ka/so100_cutlery_handling_simple` downloads 3 episode files instead of 50. The
narrowing is best-effort and falls back to reading everything if a dataset's layout can't
be mapped from its metadata alone; either way the episodes loaded are exactly the ones
requested.

Checks and thresholds are relative to whatever is loaded (see "Configurable thresholds"
above), so a score or flag computed from a small `--episodes` subset is relative to that
subset, not the full dataset, and can differ slightly from a full-dataset run; checks that
need 5+ episodes (`length`, sync outlier comparisons) are silently skipped below that, and
the "jerkier than peers" (`ldlj_z`) smoothness comparison needs 10+ (`min_ldlj_peers`), since
fewer peers aren't enough for their own median/MAD to be trustworthy.

## Frame-level video checks (`--decode-video`)

Every other check reads only metadata and tabular data; videos are never downloaded or
opened by default. `demoqc score --decode-video` is the one opt-in exception: it decodes
each episode's video to catch a camera that goes black, or a video file that fails to
decode, **partway through** an episode -- a disconnected cable or a brief occlusion that
the metadata-only `camera` check can't see, since that check only has one pixel mean/std
for the *whole* episode.

```bash
pip install 'demoqc[video]'   # pulls in the optional `av` (PyAV) dependency
demoqc score ./my_dataset --decode-video
```

It needs a **local** dataset (LeRobot **v2.x or v3.0**) with its video files already on
disk (videos are still never downloaded from the Hub, even with this flag); scoring a Hub
repo id with `--decode-video` errors out, since there's no local source to read from. For
each camera, up to 20 evenly-spaced frames are sampled and downscaled to grayscale; for
v3.0, where several episodes share one video file, decoding is narrowed to that episode's
own `from_timestamp`/`to_timestamp` span first. A contiguous near-black run covering at
least 15% of the samples is flagged as `video_freeze`, and a video that can't be decoded at
all (corrupted or truncated) is flagged as a decode error. A camera already flagged dead
for the whole episode by the `camera` check is skipped, so the same defect isn't penalized
twice.

The same sampled frames are also diffed against each other (a small block-averaged
thumbnail per frame) to catch a camera or recorder that stalls and keeps emitting the same
frame without going dark -- a dropped/duplicated frame a video codec can otherwise hide
completely from the pixel-mean/std the `camera` check relies on. This only fires while the
robot was actually commanding motion throughout that span: a frozen frame during genuine
idle time (the start/end of almost every demo, or a very static scene) looks identical and
isn't a defect, so it's left alone rather than risk flagging ordinary, well-compressed
footage.

## A mistyped, private or unreachable Hub repo id

Loading `user/dataset` from the Hub when the id is mistyped, the dataset is private/gated
with no token configured, or the Hub itself can't be reached raises some
`huggingface_hub`-specific HTTP error (`RepositoryNotFoundError`, `GatedRepoError`, a plain
connection error, ...) with a long, HTTP-flavored message and no `demoqc` context.
`demoqc score`/`dedupe`/`export`/`push-report` catch this and print a one-line
`demoqc: could not load 'user/dataset' from the Hugging Face Hub: ...` error (exit code 2)
instead of letting it surface as an unhandled multi-frame Python traceback.

## A dataset whose own metadata file is invalid JSON

A real community dataset's `meta/info.json`, `meta/episodes.jsonl`, `meta/episodes_stats.jsonl`
or `meta/tasks.jsonl` can itself be invalid JSON -- a hand-edited file missing a comma, a
truncated upload, and so on. `json.loads` on its own raises something like `Expecting ','
delimiter: line 4 column 5`, with no indication of which file -- or which dataset -- it came
from. `demoqc` catches this and prints `demoqc: <path>: invalid JSON (...)` (exit code 2)
naming the exact file, instead of a bare parser error with nothing to go debug or report with.

## A dataset whose own metadata or data file is a corrupted Parquet file

A real community dataset's `meta/episodes/*.parquet` (v3.0), `meta/tasks.parquet` or a
`data/*.parquet` file can itself be truncated or otherwise corrupted as stored on the Hub
-- not a stray or misnamed file (see below), just broken bytes. `pyarrow`'s own error for
this (`ArrowInvalid: Could not open Parquet input source '<Buffer>': ...`) names neither
the file nor the dataset. `demoqc` catches this and prints
`demoqc: <path>: invalid Parquet file (...)` (exit code 2) naming the exact file, the same
way an invalid-JSON metadata file already is. Found on a real Hub dataset
(`bangboomtata/humanoid-pick-cube`): its `meta/episodes/chunk-000/file-000.parquet` starts
with the correct Parquet magic bytes but is missing the trailing footer magic (confirmed
directly: its own last 4 bytes aren't `PAR1`), genuinely corrupted as uploaded.

## A stray file under `data/` that isn't part of the dataset

A real dataset's `data/` directory can hold more than the LeRobot-format data files it
declares in `meta/info.json`'s `data_path` -- e.g. a stray `data/train-00000-of-00001.parquet`
left behind by an older upload or by the Hub's own dataset-viewer/export tooling, sitting
alongside the real `data/chunk-000/episode_*.parquet` files. Globbing every `.parquet` file
under `data/` with no filtering reads that stray file's own, unrelated rows as if they were
real episode data: its `episode_index`/`task_index` values are whatever it happens to carry,
not a real recording at all. `demoqc` only reads files whose name matches `meta/info.json`'s
own `data_path` naming convention and prints a warning naming any other `.parquet` file under
`data/` that it skipped, instead of silently corrupting the loaded episode set with a stray
file's data -- or, if that file's `task_index` is unpopulated (`NaN`), crashing outright.
Found on a real Hub dataset (`jackvial/koch_test`, a 2-episode/596-frame-each koch-arm
dataset): its stray `data/train-00000-of-00001.parquet` added 297 bogus frames under a
phantom `episode_index=2` (never declared in `meta/episodes.jsonl`), with an all-NaN
`task_index` column that crashed `demoqc score` with `ValueError: cannot convert float NaN to
integer` before this fix.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
pytest -m network   # end-to-end against public Hub datasets
```

`scripts/benchmark.py` scores a curated list of real community datasets and writes
[docs/benchmarks.md](docs/benchmarks.md) (mean/median score, trimmable idle, duplicate
groups, top flags per dataset). Re-run it after changing a check or threshold and diff
the file against the previous commit to see exactly which real datasets moved, and by
how much — it doubles as a regression check for the heuristics:

```bash
python scripts/benchmark.py                        # default dataset list -> docs/benchmarks.md
python scripts/benchmark.py --repo user/dataset     # add/replace datasets (repeatable)
python scripts/benchmark.py --max-episodes 0        # disable the per-dataset episode cap
```

See [ROADMAP.md](ROADMAP.md) for what's next (pushing reports to the Hub, disabling
individual checks, scaling to large datasets).

## License

MIT
