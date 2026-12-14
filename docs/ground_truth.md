# Ground truth

This page documents every set of reference tracks used to evaluate TrainTracks: where each came from, what it
contains, what it can and cannot be used for, and its current status. Update it whenever a set changes.

Last updated: 2026-12-07.

## Overview

| Set | Role in the benchmark | Movies | Tracks | Status |
|---|---|---|---|---|
| **Full manual GT** (new) | Reference ("arm A"): every particle a trained observer can follow in the raw movie | 1 of 32 done | 59 so far (movie 1) | In progress, started 2026-12-07 |
| **Old validated GT** | Curated Kalman tracks ("arm C"); recall-only checks | 32 of 32 | 294 (4040 detections) | Complete, frozen |
| Kalman, unedited | Automated baseline ("arm B") | - | - | To be re-run on the TrainTracks detections |
| TrainTracks, ILP without flow | Isolates the effect of optical flow ("arm D") | - | - | Not implemented yet |
| TrainTracks, ILP with flow | The method ("arm E") | 32 of 32 | 41268 raw, 2903 clean | Complete (`tracks.geff`, `tracks_clean.geff`) |

Only the first two rows are reference data; the rest are tracker outputs scored against the full manual GT.
The 32 movies are the experiment's four wells per condition: sg100 (reference) wells 1, 3, 5, 7 and sg1035
(BORC1 KD) wells 2, 4, 6, 8, four movies per well (`sg100_Well1_1001` to `sg1035_Well8_1032`).

## 1. Full manual GT (new)

**Location.** `<experiment>/20261207_FullManualGT/<movie>.csv`, outside the repository next to `raw_data/` and
`results/`. Verdicts from the old-GT review (below) go in the same folder as `old_gt_review_<movie>.csv`.

**How it is made.** Every particle is annotated by hand, from scratch, with no tracker output shown, using the
napari plugin in `Particle_tracking_plugin/napari-particle-tracker` ("Add Manual Track", continuous Add spot with
auto-advance). The annotator works on the **raw** movie, not the background-subtracted one, so the reference does
not depend on the LoG detector or its preprocessing. Display contrast is adjusted by eye.

**File format.** One CSV per movie, one row per spot.

| Column | Meaning |
|---|---|
| `frame` | 0-based frame index |
| `y`, `x` | position in pixels, as clicked (sub-pixel, not Kalman-filtered) |
| `particle` | track id, unique within the file only |
| `track_source` | `manual_annotation` |
| `image_image_name` | movie name; empty in files exported before 2026-12-07 (an export bug, now fixed), so identify movies by file name |

Coordinates and frame numbering match the old GT, so the same scoring code applies.

**Annotation protocol.** Written down before annotating the remaining movies.

Decided or observed:
- Annotate on the raw movie of the puncta channel (channel 0; confirm).
- Annotate moving particles; ignore stationary or near-stationary puncta (confirmed 2026-12-08). The observed
  minimum net displacement of annotated tracks is 13 px, and most are above 34 px.
- "Moving" is a track-level rule (provisional, 2026-12-08): extent of at least 30 px and at least 3 moving steps
  above 2 px per frame; pauses inside a moving track are kept (`TrainTracks.moving`).
- Scope (observer, 2026-12-08): the annotation covers clearly moving, longer-range particles. There are many
  particles that move only short distances; the observer does not annotate them and believes the pipeline detects
  them better than a person can. They are therefore outside the manual GT. Hypothesis, not yet tested: the
  pipeline's unmatched short-range tracks are mostly real. Test by reviewing a random, stratified sample of them
  (`scripts/review_gt_discrepancies.py --source clean --sample N`), ideally blind with decoy tracks mixed in, and
  report precision for that class from the review; its recall cannot be measured from this GT (a simulated-particle
  spike-in would be needed). Report cotracking separately for long-range, short-range and stationary tracks.
  **Decision (2026-12-08):** for now the paper states that the manual GT covers clearly moving, longer-range
  particles, and that short-range tracks are reported without a recall estimate. Exhaustive annotation of
  short-range puncta is not planned (too many hours). Revisit if a reviewer or the results require it; the options
  then are the review-sample precision estimate, a simulated spike-in for recall, or small exhaustive crops.
- Confidence (from sg1035_Well2_1006, 2026-12-08): only tracks the observer felt confident about were annotated
  (9 tracks, against 50 to 68 in the sg100 movies), so uncertain candidates are omitted, not marked. Decide whether to
  record them as a separate "uncertain" tier (for example in a second CSV), so recall can be reported against
  confident tracks and against all plausible ones, and so the sg100 and sg1035 counts use the same bar.
- Annotation started 2026-12-07; the tool was not blinded to condition (the movie name shows the condition).
- Shortest track annotated so far: 4 frames (sg100_Well5_1018; movie 1 had none under 7), so no minimum length
  has been applied consistently. Decide whether there is one.

Still to decide and record here:
- Is there a minimum track length, and was 7 frames deliberate? (TrainTracks keeps tracks of at least 5 frames.)
- What counts as a particle: an explicit rule for "moving" (for example a net displacement threshold or a minimum
  speed), pausing particles inside a moving track, particles entering or leaving the field, merges and splits.
- The annotated region (whole field, or neurites only). Precision is only meaningful inside this region.
- The contrast rule (a fixed percentile stretch per movie is recommended; applying a different rule per condition
  would bias counts). Record the limits used.
- Time spent per movie (needed for the "human effort versus automated" comparison).
- Whether 1018 counts as a tuning movie or is dropped from the held-out numbers (see the split above).
- Whether a second observer annotates a few movies for inter-annotator agreement.

**Train/test split (set 2026-12-08).** Split by well, so movies from one well never fall on both sides. Each
condition has four wells; two per condition are for tuning and two are held out.

| Role | sg100 (reference) | sg1035 (BORC1 KD) | Movies |
|---|---|---|---|
| Tune | Well 1 (1001 to 1004), Well 3 (1009 to 1012) | Well 2 (1005 to 1008), Well 4 (1013 to 1016) | 16 |
| Held-out test | Well 5 (1017 to 1020), Well 7 (1025 to 1028) | Well 6 (1021 to 1024), Well 8 (1029 to 1032) | 16 |

Rules for using it:
- Choose every rule and parameter (LoG threshold, density filter, minimum span, turn cut, moving-track rule, link
  limits) on tuning movies only.
- Do not run analyses on held-out movies until those rules are frozen. Annotating them is fine; scoring or
  exploring them is not. Report the final numbers on the held-out wells.
- Exception already on record: `sg100_Well5_1018` is in a held-out well but was examined closely on 2026-12-08
  (detection sweeps, filter emulation, track review) before the split was set. It is no longer unseen, so either
  treat it as a tuning movie (and say so in the methods) or leave it out of the final held-out numbers. Decide
  before the final scoring.
- Movie 1 (`sg100_Well1_1001`) is a tuning movie.

**Progress.**

Annotation plan (set 2026-12-08, user's wording): the FIRST PASS is 16 movies, two per well. The eight in the table
below are the first movie per well; the second movie per well is drawn at random (seed 20261209): tuning wells first,
sg100_Well1_1002, sg1035_Well2_1008, sg100_Well3_1009, sg1035_Well4_1013; then held-out wells, sg100_Well5_1020,
sg1035_Well6_1023, sg100_Well7_1028, sg1035_Well8_1029. After the first pass, a SECOND PASS decides how many more to
add: bootstrap over movies, and if the 95% interval on clean-track recall (held-out) is wider than about plus or minus
0.05, add movies where it is widest (probably sg1035, which yields only 9 to 16 tracks per movie).

First pass (planned 2026-12-08): one movie per well, 8 in total, then a check before annotating more. Done:
sg100_Well1_1001 and sg100_Well5_1018. The other six were drawn at random (seed 20261208) so the choice is not
cherry-picked: sg1035_Well2_1006, sg100_Well3_1012, sg1035_Well4_1016, sg1035_Well6_1022, sg100_Well7_1026,
sg1035_Well8_1030. Annotate the tuning wells (2, 3, 4) first; the check uses tuning movies only, and the
held-out wells (6, 7, 8, and 5) stay unexamined.

| Movie | Annotated | Tracks | Spots | Notes |
|---|---|---|---|---|
| sg100_Well1_1001 | 2026-12-07 | 59 | 1204 | Frames 0 to 32, track length 7 to 33 (median 21); no duplicate frames |
| sg100_Well3_1012 | 2026-12-08 | 67 | 958 | Frames 0 to 32, track length 4 to 32 (median 12); tuning movie |
| sg100_Well5_1018 | 2026-12-08 | 68 | 985 | Frames 0 to 32, track length 4 to 28 (median 13); the heavily tested single movie |
| sg100_Well7_1026 | 2026-12-08 | 50 | 666 | Frames 0 to 32, track length 4 to 33 (median 12); held-out well, not yet scored or examined |
| sg1035_Well2_1006 | 2026-12-08 | 9 | 142 | Frames 0 to 31, track length 7 to 29 (median 16); tuning movie; only tracks the observer felt confident about |
| sg1035_Well4_1016 | 2026-12-08 | 16 | 216 | Frames 0 to 32, track length 6 to 33 (median 11); tuning movie |
| sg100_Well1_1002 | 2026-12-09 | 30 | 501 | Frames 0 to 33, track length 4 to 32 (median 16); tuning; one 3-spot track removed on 2026-12-09 (original in `_edits/`) |
| sg1035_Well2_1008 | 2026-12-09 | 20 | 328 | Frames 0 to 32, track length 5 to 33 (median 13.5); tuning |
| sg100_Well3_1009 | 2026-12-09 | 43 | 551 | Frames 0 to 32, track length 4 to 30 (median 11); tuning |
| sg1035_Well4_1013 | 2026-12-09 | 21 | 325 | Frames 0 to 32, track length 6 to 33 (median 15); tuning |
| sg1035_Well6_1022 | 2026-12-09 | 29 | 398 | Frames 0 to 32, track length 4 to 31 (median 12); held-out well, not examined |
| sg100_Well5_1020 | 2026-12-09 | 61 | 826 | Frames 0 to 32, track length 4 to 33 (median 11); held-out well, not examined |
| sg1035_Well6_1023 | 2026-12-09 | 21 | 335 | Frames 0 to 32, track length 4 to 33 (median 14); held-out well, not examined |
| sg1035_Well8_1029 | 2026-12-09 | 18 | 292 | Frames 0 to 32, track length 6 to 33 (median 12); held-out well, not examined |
| sg100_Well7_1028 | 2026-12-09 | 36 | 478 | Frames 0 to 32, track length 4 to 33 (median 12); held-out well, not examined; one double-click row removed on 2026-12-09 (original in `_edits/`) |
| sg1035_Well8_1030 | 2026-12-09 | 17 | 237 | Frames 0 to 32, track length 6 to 27 (median 14); held-out well, not examined; file renamed from `sg1035_Well6_1030.csv` |

All other movies: not yet annotated.

**Checks done on movie 1.** Along tracks, 5.1% of steps span a gap of more than one frame; the median step is 8.6
px per frame and 1.2% of steps exceed 30 px per frame, the ILP's link limit. 37 spots repeat the previous
frame's coordinates, and they follow very slow steps, consistent with paused particles.

## 2. Old validated GT

**Location.** `ground_truth/<movie>_valid_tracks.csv` in this repository. See `ground_truth/README.md` for the
file format.

**Provenance.** Output of the earlier pipeline (preprocess, LoG detection, Kalman linking, track filters),
followed by manual removal of bad tracks and subjective editing of the remainder. The original files in
`tracking_results_old/` record the parameters used. Over all 32 movies they were:

| Setting | Value |
|---|---|
| Background | median filter (size 10) of the temporal mean projection, subtracted from each frame |
| LoG threshold | **varied per movie**, from 0.00013 to 0.00021 (TrainTracks uses a fixed 0.00017) |
| LoG sigma | 1 to 3 |
| Density filter | 5 px bins, drop bins with 5 or more detections |
| Kalman | maximum link distance 25 px, up to 5 missed frames |
| Track filters | net displacement above 10 px with at least 5 frames; at most 10 self-intersections |

The recorded positions are filter outputs, not raw detections. Earlier in this project I suspected the
displacement filter was set to 50 px; the parameter columns show it was 10 px, so that suspicion was wrong.

**What it is good for.** Recall of known-good tracks and checking that the cull does not remove them.

**What it is not.** It contains only tracks that survived the old pipeline and a manual pass. It is not
exhaustive, precision against it is not meaningful, and it was built on the background-subtracted movie, so it
favors what the detector and Kalman linking found. Its LoG thresholds were also more sensitive than the
fixed one TrainTracks uses.

## 3. How the two sets compare (movie 1 only)

| Quantity | Value |
|---|---|
| Old-GT tracks in the movie | 19 |
| Old tracks with at least 40% of nodes matched by a manual spot within 15 px | 13 |
| Old tracks with no manual counterpart | 6 (ids 11, 102, 240, 384, 713, 775) |
| Manual tracks that overlap an old track (at least 50% of nodes within 15 px) | 6 of 59 |
| Median distance, matched nodes | about 2 px (no frame or axis offset) |
| Median speed, manual vs old tracks | 9.4 vs 5.2 px per frame |

The six unmatched old tracks were reviewed on 2026-12-07 with `scripts/review_gt_discrepancies.py`, which shows
each one in the raw and the preprocessed movie. The observer would reject all six as not real particles
(verdicts in `old_gt_review_sg100_Well1_1001.csv`, recorded from the observer's statement rather than from
keypresses). So on this movie, 6 of the 19 "validated" old tracks (32%) were not accepted on review, and none
fell in the "real but only visible after preprocessing" category. Check whether the pattern holds on other movies
before drawing conclusions. This is one movie, and the review has not been repeated by a second observer.

## 4. First look: ILP tracks against the manual GT (movie 1, exploratory)

Run on 2026-12-07 with throwaway code (not saved in the repo), one movie, one-to-one matching per frame within
10 px. Treat as a first look, not a result. Recall is the reliable column; precision is capped because the
observer annotates moving particles that stay visible for several frames, so stationary or short-lived
particles that the detector finds count as false positives.

| Level | Recall of the 1204 manual spots | Precision |
|---|---|---|
| LoG detections after the density filter (2489) | 0.27 | 0.13 |
| Raw ILP nodes (1512, 441 tracks) | 0.21 | 0.17 |
| Clean ILP nodes (292, 39 tracks) | 0.12 | 0.51 |

- 73% of manual spots have no detection within 10 px (the median nearest detection is about 95 px away), so
  detection, not linking, sets the ceiling here. Another 6% are detected but not in a raw track, 9% are lost in
  cleaning, and 12% survive.
- Edge recall is 0.14 for raw and 0.10 for clean tracks. No manual track is covered 80% or more by a single ILP
  track.
- Linking given detection (consecutive manual spots that both have a detection within 10 px, 174 pairs): 94% are
  linked in the same raw ILP track and 66% in the same clean track. Of spots that do have a detection, 79% end up
  in a raw track and 46% in a clean track. So the low end-to-end numbers come mainly from detection and from
  cleaning, not from the ILP linking itself. Caveat: detected spots are probably the easier (brighter, slower)
  ones, so this is optimistic for linking; the linking-only benchmark with all manual spots as detections is the
  fair test.
- Recall falls with particle speed: clean recall is 0.23 for spots moving 2 px per frame or less, 0.06 at 10 to 20,
  and 0.03 at 20 to 30.
- Sanity checks passed: no frame offset (best at shift 0), axes consistent, and the match against the old GT
  agrees with the existing traccuracy table for this movie (raw node recall 0.44 here versus 0.47 there).
- 88 raw ILP nodes (6%) sit in the top rows of the image (y below 10), where the manual GT has one spot; likely a
  border artifact of the preprocessing.

Not yet separated: how much of the detection loss comes from the LoG threshold (0.00017), the density filter, or
spots that are too faint. That needs a threshold sweep with and without the density filter, run locally.

**Spot filters applied to the manual spots (movie 1, exploratory).** Top rows: none of the manual spots lies at
y below 3, so a top-rows filter costs nothing. Density filter (`filter_dense_blobs`, 5 x 5 px bins, bins with N or
more spots over the movie are dropped), applied to the 1204 manual spots alone. This is a lower bound, because in
the pipeline the bins also count detections that were not annotated.

| N (current is 5) | Manual spots lost | Tracks losing at least one spot | Tracks losing over half |
|---|---|---|---|
| 5 | 128 (10.6%) | 11 of 59 | 4 |
| 10 | 50 (4.2%) | 4 | 0 |
| 20 | 0 | 0 | 0 |

The loss falls almost entirely on slow spots: 45% of spots moving 1 px per frame or less are lost at N = 5, 33% at
1 to 2 px, 3% at 5 to 10 px, and none above 10 px. So the filter removes paused and slow particles, which matters
for speed comparisons. A filter that explains at most 11% of the 73% undetected spots leaves most of the detection
loss to the threshold or to faint particles.

**Pipeline filters emulated on the manual tracks (movie 1, exploratory).** Density filter (5 x 5 px, N = 5), split
tracks where kept spots are more than 2 frames apart (the ILP's maximum gap), then the clean-track rule (span of at
least 5 frames, turn incoherence below 1.4 rad). Bins use the manual spots only, so this is optimistic.
- No manual track is lost entirely by the spot filters, and 57 of 59 keep at least one surviving piece.
- Fragmentation is the main effect: 24 of 59 tracks split into 100 pieces (16 tracks would split even without any
  spot filter, because the annotation has gaps of more than 2 frames). Of the 100 pieces, 25 are removed for span
  below 5, 4 by the turn cut, and 71 survive, holding 81% of the manual spots (86% with no spot filter).
- The turn cut applied to whole manual tracks flags 5 of 59 (8.5%; the old GT had 1.7%). All five are slow (3.2
  versus 10.6 px per frame on average), so hand-click jitter on slow particles probably looks like random turning.
  The 1.4 rad cutoff was calibrated on Kalman-smoothed tracks and may not transfer to unsmoothed manual positions.
- Merging of spots within about 10 px in one frame (the candidate graph) touches 6 spots (0.5%).

## 4b. Second movie: sg100_Well5_1018 (exploratory, 2026-12-08)

Same one-to-one matching within 10 px. This is a much denser movie than movie 1: 50,928 raw LoG detections
(about 1540 per frame) against 4,539 in movie 1, so a fixed threshold gives very different detection loads per
movie. Across all 32 movies the density filter removes 67% of all LoG detections (45% to 73% per movie; counts in
each movie's `metadata.json` as `n_blobs_raw` and `n_blobs_input`). The saved `blobs.csv` files, including the legacy
threshold files, are already after the density filter; the unfiltered detections were never saved.

| Source | Detections | Recall of the 985 manual spots |
|---|---|---|
| LoG 0.00021 (after density filter) | 7,370 | 0.45 |
| LoG 0.00019 | 10,330 | 0.52 |
| LoG 0.00017 (current pipeline) | 16,055 | 0.60 |
| LoG 0.00015 | 28,184 | 0.68 |
| Spotiflow, best variant (background-subtracted, probability 0.3, `bf10`) | 34,255 | 0.76 |

- Current pipeline: detection recall 0.60, raw ILP node recall 0.57, clean 0.39. 40% of manual spots have no
  detection, 4% are detected but not in a raw track, 18% are lost in cleaning. Edge recall is 0.45 raw and 0.34 clean.
  Given a detection, 94% of spots reach a raw track and 64% a clean track, and 93% (raw) and 71% (clean) of
  consecutive manual pairs with both detected are linked in one track (439 pairs).
- Precision is 0.05 (raw) and 0.23 (clean), with the same protocol caveat as before (about 487 detections per
  frame against about 30 annotated spots per frame).
- Lowering the threshold recovers manual spots, so unlike the old 11-track GT, the manual GT shows that more
  detections help: the legacy ILP runs (`archive/legacy_single_movie/tracking_runs/`, older ILP settings) raise raw
  node recall from 0.32 to 0.52 as the threshold goes from 0.00021 to 0.00015, while linking given a detection stays
  near 70% at every threshold. The current ILP settings link much better given a detection (93%) than those
  early runs (about 70%), so the ILP tuning since September has paid off.
- Density filter on the manual spots alone (lower bound): 3.4% of spots at N = 5 and none at N = 10, much less
  than movie 1 (10.6%). Because this movie has far more unannotated detections per bin, the real filter removes
  much more than this bound suggests.
- Emulated filters: 62 of 68 tracks keep at least one piece and 84% of spots survive; the turn cut alone flags 4 of
  68 (5.9%), again the slower tracks (6.4 versus 9.2 px per frame).
- Old GT (11 tracks, 168 nodes): 10 of 11 tracks are matched 71% to 100% by manual spots; track 1088 is not matched
  at all (the track the notes say the density filter cannot reproduce). Only 13% of manual spots lie within 15 px
  of an old-GT node, close to movie 1.

## 4c. The other direction: do the pipeline's tracks correspond to annotated particles? (2026-12-08)

Recall above is manual to prediction: for each manual spot, is there a detection or ILP node within 10 px in the
same frame (one-to-one)? Recall barely depends on the radius (sg100_Well5_1018: 0.56 at 3 px, 0.60 at 10, 0.63 at
20), so misses are not near-misses: 56% of the missed spots in that movie have no detection within 50 px.
Precision is prediction to manual, with the same matching.

| | sg100_Well5_1018 | sg100_Well1_1001 |
|---|---|---|
| Detections within 10 px of a manual spot | 4.1% of 16,055 | 13.7% of 2,489 |
| Raw ILP nodes | 5.4% | 16.9% |
| Clean ILP nodes | 23.4% of 1,627 | 50.7% of 292 |
| Clean tracks with at least half their nodes near a manual spot | 47 of 260 (18%) | 12 of 39 (31%) |
| Clean tracks with under 20% of nodes near a manual spot | 211 (81%) | 24 (62%) |

The unmatched clean tracks are short and barely move: in 1018 they have a median span of 6 frames and a median net
displacement of 17 px, against 8 frames and 52 px for the matched ones. The explanation is the annotation protocol:
the observer annotates moving particles and ignores stationary or near-stationary puncta, of which there are many
(confirmed by the observer on 2026-12-08). Annotated tracks have a net displacement (first to last spot) of at
least 13 px in every case and a 5th percentile of 34 px (1018) and 40 px (1001), with medians of 82 and 127 px.
Restricting the clean tracks to those that move, precision against the manual GT is high:

| Clean tracks with net displacement of at least | 1018: tracks, matched | 1001: tracks, matched |
|---|---|---|
| 0 px (all) | 260, 18% | 39, 31% |
| 20 px | 126, 31% | 21, 52% |
| 40 px | 50, 60% | 10, 80% |
| 60 px | 23, 91% | 3, 100% |

So the low overall precision is mostly stationary puncta, not wrong moving tracks. Consequences: the manual GT
benchmarks tracking of moving particles; the clean-track set (and so the cotracking statistics) contains many
stationary puncta that the GT says nothing about; and an explicit definition of "moving" is needed (see the
protocol list). `scripts/review_gt_discrepancies.py <movie> --source clean --sample 25` still lets you check the
unmatched moving tracks in napari.

**Pauses inside moving tracks (2026-12-08).** Moving particles that pause matter, so "moving" has to be defined for
the whole track, not per step. In the manual GT, steps of 2 px per frame or less are 14% (1018) and 17% (1001) of
steps; 12% and 20% of tracks contain a run of at least 3 such steps (longest 8 and 14 frames). The pipeline
links pause steps as well as moving steps (given a detection: 98% and 100% of pause steps in the raw tracks, 74% and
75% in the clean tracks, against 92% and 71% for moving steps in 1018), so linking is not what loses pauses. Detection recall at pause spots is lower in 1018 (0.49 versus 0.64) but higher in
1001 (0.34 versus 0.26), so there is no consistent loss. The density filter is the specific risk (a pause of 5 or more frames
in one 5 x 5 px bin deletes it), and the manual tracks contain pauses up to 14 frames.

A track-level rule that tolerates pauses, **adopted provisionally on 2026-12-08** (to be reviewed with the other
rules once all movies are annotated): a track is moving if its extent (largest bounding-box side) is at least 30 px
and it has at least 3 moving steps (steps above 2 px per frame, speed taken over the frame gap). Implemented once in
`src/TrainTracks/moving.py` (`moving_tracks`), with tests in `tests/test_moving.py`. It passes 97% of manual tracks
in 1018 and 98% in 1001, including 100% and 89% of the tracks with 30% or more pause steps. The three manual tracks
that fail it are short or small: 1001 track 5 (8 spots, extent 18 px) and 1018 tracks 7 (4 spots, extent 15 px) and 23
(9 spots, extent 29 px). Clean tracks passing it: 83 in 1018 (41% matched by a manual track) and 15 in 1001 (67%
matched). The stricter net displacement of at least 40 px passes 93% and 95% of manual tracks and gives 60% and 80%
matched. The unmatched clean tracks that pass the rule are the ones to inspect for particles the annotation missed.

## 4d. Three movies side by side, and the threshold finding (2026-12-08, exploratory)

Current pipeline against the manual GT, same matching (10 px, one-to-one). 1001 and 1012 are tuning movies; 1018 is
in a held-out well but was examined before the split (see the split rules).

| | 1001 | 1012 | 1018 |
|---|---|---|---|
| Raw LoG detections at the fixed threshold 0.00017 | 4,539 | 13,289 | 50,928 |
| Old hand-picked threshold for the movie | 0.00014 | 0.00016 | 0.00021 |
| Detection recall (after density filter) | 0.27 | 0.43 | 0.60 |
| Raw ILP node recall / clean recall | 0.21 / 0.12 | 0.39 / 0.26 | 0.57 / 0.39 |
| Linking given detection, raw / clean | 94% / 66% | 94% / 71% | 93% / 71% |
| Clean tracks passing the moving rule, share matched | 15 tracks, 67% | 35 tracks, 66% | 83 tracks, 41% |
| Manual spots lost to the density filter alone (N = 5) | 11% | 1% | 3% |
| Manual spots surviving the emulated filters | 81% | 91% | 84% |
| Manual tracks flagged by the turn cut | 8% | 0% | 6% |
| Median span of clean tracks / median length of manual tracks | 7 / 21 | 7 / 12 | 6 / 13 |

- Linking given a detection is the same in all three movies (93 to 94% raw). Detection recall is what varies, and
  it follows the movie's detection count at the fixed threshold.
- Across all 32 movies the raw detection count at 0.00017 runs from 1,249 to 50,928 (41 times), and its rank
  correlation with the threshold that was picked by hand for each movie in the old pipeline (0.00013 to 0.00021) is
  0.95. The earlier hand-tuning compensated for large brightness or noise differences between movies. A fixed
  threshold under-detects in dim movies (1001, 1003, 1004, 1028) and over-detects in bright ones (1018, 1019).
- The median movie has 8,690 raw detections in sg100 and 28,264 in sg1035 at the same threshold, so detection depth
  differs by condition. Whether that is biology or imaging, a fixed threshold makes condition comparisons
  (detections, track counts, cotracking rates) depend on it.
- The clean tracks are short fragments in every movie (median span 6 to 7 frames against a manual median of 12 to
  21).

## 4e. sg1035 against sg100, tuning movies only (2026-12-08, exploratory)

Tuning movies: sg100 1001 and 1012, sg1035 1006 and 1016 (Wells 1 to 4). The held-out movies were not used.

| | 1001 (sg100) | 1012 (sg100) | 1006 (sg1035) | 1016 (sg1035) |
|---|---|---|---|---|
| Manual tracks / spots | 59 / 1204 | 67 / 958 | 9 / 142 | 16 / 216 |
| Raw LoG detections at 0.00017 | 4,539 | 13,289 | 27,925 | 31,060 |
| Detection recall | 0.27 | 0.43 | 0.30 | 0.40 |
| Clean-track recall | 0.12 | 0.26 | 0.09 | 0.29 |
| Linking given detection, raw (pairs) | 94% (174) | 94% (285) | 100% (15) | 96% (68) |
| Clean tracks passing the moving rule, matched by manual | 15, 67% | 35, 66% | 14, 7% | 15, 20% |

- Recall of the annotated tracks is comparable in the two conditions, so the pipeline does not look worse on sg1035
  for the particles that were annotated.
- Your annotation finds far fewer tracks in sg1035 (9 and 16 against 59 and 67). The pipeline's count of clean tracks
  passing the moving rule is similar in both conditions (14 to 35 per movie), so the two disagree about how many
  moving particles sg1035 has.
- The disagreement looks like zigzag tracks. The moving clean tracks that the annotation does not match (25 of 29 in
  sg1035) have a median straightness (net displacement over path length) of 0.58 and a median turn of 1.23 rad,
  against 0.91 to 0.95 and 0.48 to 0.85 for sg100 moving tracks and about 0.86 to 0.97 for the annotated tracks
  themselves. In the dense sg1035 movies (2 to 7 times the detections of sg100 movies) the ILP probably links
  neighbouring stationary puncta into hopping tracks that pass the extent rule. This is a hypothesis; the review of
  the unmatched moving tracks (`--source clean --moving-only`) would confirm or refute it.
- Adding a straightness requirement to the moving rule would remove most of them: with net/path of at least 0.7,
  sg1035 moving clean tracks fall from 29 to 12 (matched share 14% to 33%), sg100 from 50 to 44 (66% to 70%). It
  would also drop some annotated tracks (manual tracks passing: sg1035 94% to 77%, sg100 98% to 93%). Not adopted;
  to be decided with the other rules once all movies are annotated.

## 4f. Eight tuning movies (2026-12-09, exploratory)

Tuning movies: sg100 1001, 1002, 1009, 1012 and sg1035 1006, 1008, 1013, 1016. Held-out movies were not scored.
Intervals come from a bootstrap over movies, pooling spots.

| | sg100 (4 movies) | sg1035 (4 movies) | All 8 |
|---|---|---|---|
| Manual tracks per movie | 59, 31, 43, 67 | 9, 20, 21, 16 | median 29 |
| Raw LoG detections at 0.00017 (median) | 8,690 | 23,999 | |
| Detection recall | 0.32 (0.26 to 0.40) | 0.40 (0.34 to 0.43) | 0.34 (0.29 to 0.41) |
| Clean-track recall | 0.17 (0.11 to 0.24) | 0.25 (0.16 to 0.29) | 0.19 (0.14 to 0.25) |
| Linking given detection, raw (range over movies) | 93% to 94% | 96% to 100% | |
| Moving clean tracks matched by manual (median) | 64% | 28% | |

- The earlier pattern holds in four sg1035 movies: the pipeline recovers a similar share of your annotated spots in
  both conditions, you annotate far fewer tracks in sg1035 (median 18 against 51 per movie), and the pipeline's
  moving-rule tracks match your annotation much less in sg1035 (28% against 64%).
- Raw linking given a detection is 93% or better in every movie. The loss is detection (pooled recall 0.34) and,
  to a smaller extent, cleaning.

## 4g. Detection recall against threshold and density filter, 8 tuning movies (2026-12-09)

`scripts/detection_recall_vs_manual.py`, run on the eight tuning movies (output `detection_recall_vs_manual.csv` in the
manual GT folder). Recall is the share of manual spots with a detection within 10 px in the same frame. Median over the
eight movies, with the range in brackets; chance-corrected recall removes the share of spots that a random detection
would hit, which matters once there are thousands of detections per frame.

| LoG threshold | Density filter | Recall | Chance-corrected recall | Detections per frame (median) |
|---|---|---|---|---|
| 0.00017 (current) | N = 5 (current) | 0.36 (0.25 to 0.44) | 0.35 (0.24 to 0.43) | 144 |
| 0.00017 | N = 10 | 0.39 (0.27 to 0.48) | 0.38 (0.26 to 0.46) | 228 |
| 0.00013 | N = 5 | 0.60 (0.51 to 0.68) | 0.58 (0.50 to 0.66) | 536 |
| 0.00013 | N = 10 | 0.70 (0.59 to 0.75) | 0.67 (0.57 to 0.72) | 774 |
| 0.00013 | none | 0.72 (0.61 to 0.76) | 0.69 (0.58 to 0.72) | 1,256 |
| 0.0001 | N = 5 | 0.74 (0.66 to 0.81) | 0.71 (0.60 to 0.78) | 1,892 |
| 0.0001 | N = 10 | 0.89 (0.85 to 0.92) | 0.87 (0.82 to 0.91) | 2,962 |
| 0.0001 | none | 0.93 (0.88 to 0.96) | 0.90 (0.84 to 0.94) | 4,547 |
| 0.00021 | N = 10 | 0.20 (0.11 to 0.36) | 0.20 (0.10 to 0.35) | 94 |

- The threshold is the main limit on detection. Going from the current setting to 0.00013 with N = 10 roughly doubles
  recall (0.36 to 0.70) at about 5 times the detections; 0.0001 with N = 10 gives 0.89 at about 20 times.
- The density filter costs recall of 4 points (N = 5), 1 point (N = 10) and none (N = 20) at 0.00017; 10, 2 and 0 at
  0.00013; 19, 3 and 0 at 0.0001. At 0.00005 N = 5 deletes nearly everything. N = 10 halves the detections and loses
  little, so it is the better partner for a lower threshold.
- The curves are similar in all eight movies and in both conditions (sg1035 recall is equal to or a few points
  higher than sg100 at the same settings). The annotated particles are about equally bright everywhere (preprocessed
  median 38 to 42 where detected, 27 to 29 where missed), so a noise-scaled adaptive threshold is not obviously
  needed; a single lower threshold is the first thing to test.
- Detection recall is not the end metric. More detections cost runtime and may add false links; the next step is an
  end-to-end sweep through the ILP, cleaning and the moving rule.

## 4h. First end-to-end run at a lower threshold: sg100_Well1_1001, 0.00013 with N = 10 (2026-12-09)

`batch_pipeline.py --threshold 0.00013 --blob-filter 10 --output-dir results_t00013_n10`, one tuning movie, scored
against the manual GT with the same matching as before (10 px, one-to-one).

| | Current (0.00017, N = 5) | 0.00013, N = 10 |
|---|---|---|
| Detections after the density filter | 2,489 | 14,846 |
| Candidate nodes / raw ILP tracks | 1,512 / 441 | 11,689 / 2,043 |
| Clean tracks | 39 | 189 |
| Detection recall | 0.27 | 0.66 |
| Raw ILP node recall | 0.21 | 0.61 |
| **Clean-track recall** | **0.12** | **0.30** |
| Linking given detection, raw / clean | 94% / 66% | 81% / 48% |
| Moving clean tracks, share matched by manual | 15, 67% | 84, 36% |
| Run time / ILP solve / peak memory | 132 s / 0.7 s / 3.2 GB | 137 s / 27 s / 6.9 GB |

Where the 1,204 annotated spots end up in the raw tracks: current setting, 79% no node, 12% in tracks that survive
cleaning, 8% in tracks under 5 frames, 1% removed by the turn cut. At 0.00013 with N = 10: 39% no node, 30% survive,
17% removed by the turn cut, 14% in tracks under 5 frames.

- A lower threshold raises clean recall 2.5 times and costs little time (the ILP solve goes from 0.7 s to 27 s, total
  unchanged at about 2.3 minutes) but doubles peak memory (6.9 GB), which limits how many movies run at once.
- The new bottleneck is cleaning: 31% of annotated spots are in raw tracks that the minimum-span rule or the turn cut
  then removes. Linking given a detection also falls (94% to 81%) and moving-track precision falls (67% to 36%), so
  the ILP and cleaning rules tuned on sparse detections need retuning for the denser candidate set.
- One movie only, and a dim one; the sg1035 movies have about twice the detections at this setting.

**Stress test: sg1035_Well4_1016 (the densest tuning movie), same setting.**

| | Current (0.00017, N = 5) | 0.00013, N = 10 |
|---|---|---|
| Detections after the density filter | 9,839 | 47,620 |
| Candidate nodes / edges | | 36,347 / 232,620 |
| Detection recall | 0.40 | 0.70 |
| Clean-track recall | 0.29 | 0.33 |
| Linking given detection, raw / clean | 96% / 84% | 90% / 50% |
| Moving clean tracks, share matched by manual | 15, 20% | 122, 3% |
| Run time (ILP solve) / peak memory | 139 s (8 s) / 3.8 GB | 709 s (594 s) / 7.4 GB |

- Lowering the threshold gains 30 points of detection recall here but only 4 of clean-track recall: 28% of the
  annotated spots are in raw tracks removed by the turn cut and 7% in tracks under 5 frames (current setting: 2% and
  6%). Of the raw tracks with at least 5 frames that hold annotated spots and are removed by the turn cut (9 tracks),
  two thirds have under half of their nodes on annotated particles, i.e. the ILP linked an annotated particle onto
  unannotated nodes; the tracks that survive cleaning have a median turn of 1.25 rad, close to the 1.4 cutoff, so
  pixel-quantized positions may also inflate turns (a hypothesis, from 15 tracks).
- The ILP solve dominates the cost in dense movies (8 s to 594 s with 232,620 candidate edges) and memory doubles.
  The ILP edge settings (a link is selected when 3 x flow offset - 72 is negative, that is offsets under about 24 px
  of the flow-predicted position) were tuned on sparse detections; in dense movies a tighter setting should reduce
  hopping onto distractors and the solve time, and is the natural place for optical flow to matter.

## 4i. Tighter ILP edge constant, and how well the optical flow predicts the annotated motion (2026-12-09)

`EDGE_CONST=-36` at 0.00013 with N = 10 (`results_t00013_n10_e36`), compared with the default -72 and the current setting.

| | sg100_Well1_1001: current / -72 / -36 | sg1035_Well4_1016: current / -72 / -36 |
|---|---|---|
| Clean-track recall of spots | 0.12 / 0.30 / 0.19 | 0.29 / 0.33 / 0.30 |
| Linking given detection, raw | 94% / 81% / 71% | 96% / 90% / 86% |
| Manual tracks with at least half their spots in one clean track | 7% / 22% / 14% | 12% / 25% / 19% |
| Moving clean tracks, share matched by manual | 15, 67% / 84, 36% / 28, 50% | 15, 20% / 122, 3% / 8, 38% |
| ILP solve time | 0.7 / 27 / 21 s | 8.5 / 594 / 482 s |

Tightening the constant raises the share of matched moving tracks but lowers recall and linking, and it cuts the
solve time only modestly (candidate edges still come from `max_edge_distance` 30). It is not a clear win.

Why: the flow does not predict the motion of fast particles. From 3,726 consecutive annotated pairs in the eight
tuning movies, the error of predicting the next position (flow sampled at the annotated spot, `flow_raw` as stored):

| True step (px per frame) | No motion | Optical flow | Constant velocity (previous step) | Pairs |
|---|---|---|---|---|
| 0 to 2 | 1.2 | 1.2 | 2.9 | 465 |
| 2 to 5 | 3.4 | 1.9 | 4.4 | 678 |
| 5 to 10 | 7.5 | 3.5 | 4.7 | 977 |
| 10 to 20 | 13.7 | 12.2 | 5.2 | 1,197 |
| over 20 | 23.4 | 23.4 | 7.4 | 364 |

Median error in px. Pooled, the flow halves the error against no motion (3.9 versus 8.4 px) and puts 56% of
predictions within 5 px, but for steps over 10 px per frame (42% of the annotated pairs) it is no better than assuming
no motion, while constant velocity stays at 5 to 7 px. The ILP edge cost uses the flow offset (3 x offset - 72), so
links of fast particles get a high cost, which is why a tighter constant loses them. Candidate fixes to test:
a cost that uses the better of the flow and constant-velocity predictions, a flow computed with parameters suited to
9 to 20 px steps (a larger window or more pyramid levels), or the ILP without flow as the arm D baseline.

Tracks with pauses (3,271 annotated pairs that have a previous step; a step of 2 px per frame or less is a pause).
Median prediction error in px, and the share of true links whose offset would stay under the ILP edge threshold:

| Context | Share of pairs | No motion | Flow | Constant velocity | Best of flow and constant velocity | True links under 12 px: flow / constant velocity / best |
|---|---|---|---|---|---|---|
| move to move | 78% | 10.0 | 5.3 | 5.0 | 3.2 | 69% / 88% / 95% |
| move to pause | 8% | 1.2 | 1.3 | 4.8 | 1.3 | 100% / 92% / 100% |
| pause to move | 7% | 4.9 | 2.6 | 5.0 | 2.5 | 91% / 88% / 93% |
| pause to pause | 6% | 1.1 | 1.0 | 1.3 | 0.8 | 100% / 100% / 100% |

The flow handles pauses and the transitions in and out of them well, which is where constant velocity (the previous
step) is poor, so the two predictors fail in different places. The flow's problem is fast, steady movement. At the
default constant (-72, offsets under about 24 px) both accept at least 94% of true links in every context, so the
loss at -72 comes from distractors competing with true links, not from true links being too expensive. A cost based
on constant velocity needs a track's history, which a first-order ILP edge cost does not have, so the "best of both"
column is an upper bound for what a better flow could reach, not a ready-made edge cost.

## 4j. Flow tuning, first round (2026-12-09)

`scripts/flow_error_vs_manual.py` on sg100_Well1_1001 and sg1035_Well4_1016 (1,280 annotated consecutive pairs; the
baseline reproduces the stored flow exactly, checked at three frames). Median error of the flow's prediction of the
next annotated position, in px, by true step size (px per frame):

| Flow setting | 0 to 2 | 2 to 5 | 5 to 10 | 10 to 20 | over 20 | All | Within 12 px, 10 to 20 / over 20 |
|---|---|---|---|---|---|---|---|
| No motion (reference) | 1.1 | 3.1 | 7.4 | 13.7 | 23.7 | 8.4 | |
| Constant velocity (reference) | 2.2 | 4.0 | 5.1 | 5.1 | 6.6 | 4.3 | |
| Baseline (current: 15 px window, raw image) | 1.1 | 1.9 | 4.0 | 11.5 | 23.7 | 4.0 | 53% / 11% |
| 31 px window, raw image | 1.0 | 2.3 | 6.1 | 13.7 | 23.8 | 6.6 | 28% / 0% |
| 51 px window, raw image | 0.9 | 2.7 | 6.9 | 13.8 | 23.7 | 8.0 | 24% / 0% |
| 31 px window, background-subtracted image | 1.1 | 1.9 | 3.4 | 10.1 | 22.3 | 3.5 | 61% / 17% |

- Larger windows make the flow worse at every step size above 2 px, so they are not the fix.
- Computing the flow on the background-subtracted image helps a little (3.5 px overall) but still predicts the
  fastest steps (over 20 px per frame) no better than "no motion". Dense Farneback flow does not follow small puncta
  across 15 to 25 px.
- A second round of settings (smaller windows, a blur so puncta are larger, a sixth pyramid level, no temporal
  smoothing, all on the background-subtracted image) is in the script as `preprocessed_win15`, `preprocessed_win9`,
  `preprocessed_blur2`, `preprocessed_blur3_win21`, `preprocessed_blur2_levels6`, `preprocessed_blur2_nosmooth`.
  If none brings the over-10 px rows near the constant-velocity 5 to 7 px, the flow will help slow and medium
  particles (and pauses) but not fast ones, and fast particles would need a track-level step (linking short
  tracklets with a constant-velocity extrapolation) instead of a better flow.

How fast are the annotated particles (8 tuning movies, 3,960 annotated steps in 265 tracks, speed over the frame gap):
median 8.2 px per frame (sg100 8.6, sg1035 6.9). Steps of 0 to 2, 2 to 5, 5 to 10, 10 to 20 and over 20 px per frame
are 14%, 18%, 27%, 31% and 9% of all steps. Steps above 10 px per frame are 43% of sg100 steps and 31% of sg1035
steps. Per track, 3% have a median speed under 2, 13% 2 to 5, 42% 5 to 10, 39% 10 to 20 and 3% over 20 px per frame;
95% of tracks take at least one step above 10 px per frame, 50% at least one above 20, and 38% are faster than
10 px per frame for most of their steps. So the 10 to 20 px range, where the flow is only partly right, matters far
more than the very fast over-20 px range (9% of steps).

## 4k. Flow tuning, second round: the flow can be fixed (2026-12-09)

Same script and pairs as 4j (sg100_Well1_1001 and sg1035_Well4_1016, 1,280 annotated consecutive pairs), settings that
use the background-subtracted image. Median flow error in px by true step size (px per frame), and the share of pairs
within 12 px:

| Flow setting | 0 to 2 | 2 to 5 | 5 to 10 | 10 to 20 | over 20 | All | Within 12 px: 10 to 20 / over 20 / all |
|---|---|---|---|---|---|---|---|
| Constant velocity (reference) | 2.2 | 4.0 | 5.1 | 5.1 | 6.6 | 4.3 | |
| Baseline (current: raw image, 15 px window, smoothing 0.7) | 1.1 | 1.9 | 4.0 | 11.5 | 23.7 | 4.0 | 53% / 11% / 75% |
| Background-subtracted image, 15 px window | 1.2 | 1.8 | 2.4 | 3.9 | 12.2 | 2.6 | 83% / 49% / 89% |
| Background-subtracted, 9 px window | 1.2 | 1.7 | 2.1 | 3.5 | 8.8 | 2.3 | 89% / 57% / 91% |
| Background-subtracted, blur 2 | 1.1 | 1.6 | 2.1 | 3.5 | 10.9 | 2.3 | 85% / 51% / 90% |
| Background-subtracted, blur 2, 6 pyramid levels | 1.1 | 1.6 | 2.1 | 3.4 | 7.9 | 2.3 | 85% / 58% / 90% |
| **Background-subtracted, blur 2, no temporal smoothing** | 1.1 | 1.4 | 1.8 | **2.3** | **6.4** | **1.7** | 84% / 56% / 90% |

- The flow becomes much better than constant velocity at every speed (2.3 against 5.1 px for 10 to 20 px steps, 6.4
  against 6.6 for over 20), with no loss for slow steps and pauses.
- The three factors that mattered: computing the flow on the background-subtracted image instead of the raw image
  (round 1 gave only a small gain because it also used a 31 px window); smaller windows (9 to 15 px, not 31 or 51);
  and switching off the temporal smoothing, which blends in 30% of the previous flow and hurts changing motion.
  Blur and a sixth pyramid level help a little, mostly for steps over 20 px.
- Caveats: two movies, tuning movies only; the error is sampled at the annotated spot, while the pipeline uses the mean
  flow over a detection's region, so the end-to-end effect still has to be measured; settings were chosen on these
  pairs and should be checked on the other tuning movies. A third round of combinations is in the script
  (`preprocessed_win9_nosmooth`, `preprocessed_blur2_levels6_nosmooth`, `preprocessed_win9_blur2_levels6_nosmooth`,
  `preprocessed_blur1_levels6_nosmooth`, `preprocessed_blur2_levels7_nosmooth`,
  `preprocessed_blur2_levels6_nosmooth_noclahe`).
- Next: make the pipeline able to use such a flow (source, window, blur, levels and smoothing as options, defaults
  unchanged) and re-run the 0.00013 / N = 10 setting end to end.

## 4l. Flow tuning, third round, four tuning movies (2026-12-09)

Movies sg100_Well1_1001, sg100_Well3_1012, sg1035_Well2_1008, sg1035_Well4_1016 (2,387 annotated consecutive pairs).
All settings are on the background-subtracted image with no temporal smoothing. Median error in px by true step
size (px per frame), and the share within 12 px:

| Flow setting | 0 to 2 | 2 to 5 | 5 to 10 | 10 to 20 | over 20 | All | Within 12 px: 10 to 20 / over 20 / all |
|---|---|---|---|---|---|---|---|
| Constant velocity (reference) | 2.6 | 4.4 | 5.0 | 5.3 | 7.2 | 4.7 | |
| Blur 2, 15 px window | 1.1 | 1.3 | 1.6 | 1.9 | 15.1 | 1.6 | 84% / 49% / 89% |
| 9 px window | 1.2 | 1.6 | 1.8 | 2.2 | 4.6 | 1.8 | 88% / 55% / 91% |
| Blur 2, 15 px window, 6 levels | 1.1 | 1.3 | 1.6 | 1.9 | 9.2 | 1.6 | 84% / 53% / 89% |
| **9 px window, blur 2, 6 levels** | 1.1 | 1.4 | 1.7 | **1.8** | **2.4** | **1.6** | **89% / 70% / 92%** |
| Blur 1, 15 px window, 6 levels | 1.1 | 1.5 | 1.7 | 2.1 | 14.5 | 1.7 | 82% / 47% / 88% |
| Blur 2, 7 levels | 1.1 | 1.3 | 1.6 | 1.9 | 9.2 | 1.6 | 84% / 53% / 89% |
| Blur 2, 6 levels, no contrast equalization | 1.0 | 1.4 | 1.7 | 2.3 | 18.9 | 1.7 | 77% / 43% / 86% |

- The best setting is a 9 px window with blur 2 and 6 pyramid levels (all on the background-subtracted image, no
  temporal smoothing). Its median error is 1.8 px for 10 to 20 px steps and 2.4 px for steps over 20, against 5.3 and
  7.2 for constant velocity and 14.2 and 23.4 for no motion, with 92% of all predictions within 12 px (the current flow:
  75%). It is stored as the pipeline preset `w9b2l6ns`.
- The 9 px window is what makes the fastest steps work (over 20 px: 15.1 with a 15 px window, 4.6 with 9 px, 2.4 with
  9 px plus blur and levels), and the round-2 favourite (blur 2, no smoothing, 15 px window) turned out fragile on
  four movies (15.1 px for steps over 20). Skipping the contrast equalization is worse.
- Caveats: the setting was picked from fourteen candidates on these same pairs, so check it on the remaining tuning
  movies (1002, 1009, 1006, 1013) and, only at the end, on held-out movies; the pipeline uses the mean flow over a
  detection's region, so the end-to-end benefit still has to be measured.

Pipeline support: `batch_pipeline.py` takes `--flow-preset w9b2l6ns` or the individual `--flow-source`,
`--flow-winsize`, `--flow-levels`, `--flow-pyr-scale`, `--flow-blur` and `--flow-smoothing` options (explicit
`--output-dir` required; defaults unchanged; `TrainTracks.flow.compute_optical_flow_gray` does the computation; the
flow settings are recorded in `metadata.json` and `batch_summary.csv`). `run_detection_setting.sh` takes
`FLOW_PRESET=w9b2l6ns` and adds `_fw9b2l6ns` to the folder name.

## 4m. The tuned flow end to end, and the cleaning rules (2026-12-09)

`FLOW_PRESET=w9b2l6ns` at 0.00013 with N = 10, on sg100_Well1_1001 and sg1035_Well4_1016, with the edge constant at
-72 and -36 (folders `results_t00013_n10_fw9b2l6ns` and `results_t00013_n10_e36_fw9b2l6ns`).

| | 1001: old flow / new flow / new flow, -36 | 1016: old flow / new flow / new flow, -36 |
|---|---|---|
| Clean-track recall of spots | 0.30 / 0.37 / 0.31 | 0.33 / 0.28 / 0.34 |
| Linking given detection, raw / clean (new flow) | 81% / 48% to 89% / 58% (-36: 88% / 52%) | 90% / 50% to 92% / 43% (-36: 89% / 54%) |
| Manual tracks with at least half their spots in one clean track | 22% / 22% / 19% | 25% / 19% / 25% |
| Moving clean tracks, share matched by manual | 36% / 43% / 60% | 3% / 2% / 22% |
| ILP solve time | 27 / 27 / 21 s | 594 / 593 / 497 s |
| Peak memory | 6.9 / 4.3 / 4.5 GB | 7.4 / 7.1 / 5.4 GB |

- The better flow improves linking given a detection in both movies and raises clean recall and match rate in the
  dim movie (0.30 to 0.37, 36% to 43%), but does not rescue the dense one at -72.
- With the accurate flow, a tighter edge constant (-36) now helps in the dense movie (clean recall 0.28 to 0.34, moving
  tracks matched 2% to 22%, faster solve) and trades recall for precision in the dim one (0.37 to 0.31 recall, 43% to
  60% matched).
- The turn cut is the main remaining loss. Re-applying alternative cleaning rules to the raw tracks of the new-flow run
  (-72): dropping the turn cut raises spot recall from 0.37 to 0.53 (1001) and 0.28 to 0.62 (1016), and the share of
  annotated tracks with at least half their spots in one track from 0.22 to 0.34 and 0.19 to 0.31, but multiplies the
  number of kept tracks by 3.7 and 5.7 and lowers the matched share of moving tracks (43% to 22%; 2% to 1%).
- The flow gives a better filter than the turn angle in the dense movie. Separating raw tracks (at least 5 frames) that
  match annotated spots from those that do not, AUC in 1016: mean flow residual 0.78 (0.92 among tracks passing the
  moving rule) against turn 0.68 (0.76); in 1001 the turn is as good or better (0.84 against 0.79; 0.87 against
  0.86). Only 9 of 2,802 raw tracks in 1016 match annotated particles, so that estimate is noisy. A flow-residual
  criterion, alone or with the turn, is the natural replacement for the turn cut.

## 4n. The new setting across all eight tuning movies (2026-12-09)

New: LoG 0.00013, density filter N = 10, flow preset `w9b2l6ns` (background-subtracted image, 9 px window, blur 2, 6 levels,
no temporal smoothing), ILP edge constant -36 (folder `results_t00013_n10_e36_fw9b2l6ns`). Current: 0.00017, N = 5, the
reference flow, -72 (`results/`). Pooled over sg100 1001, 1002, 1009, 1012 and sg1035 1006, 1008, 1013, 1016 (spot-weighted;
intervals from a bootstrap over movies, paired differences). Run serially, the eight new runs took 32 minutes in total
(longest 10 minutes, ILP solve up to 8 minutes), with peak memory 4.5 to 9.6 GB per movie.

| | Current | New | Difference (95% interval) |
|---|---|---|---|
| Annotated spots with a detection | 0.34 | 0.67 | +0.33 (+0.29 to +0.37) |
| Annotated spots in a raw ILP track | 0.30 | 0.60 | |
| **Annotated spots in a clean track** | **0.19** | **0.34** | **+0.15 (+0.12 to +0.17)** |
| Annotated tracks with at least half their spots in one clean track | 0.11 | 0.26 | +0.14 (+0.12 to +0.20) |
| Linking given detection, raw | 95% | 91% | -0.04 (-0.06 to -0.02) |
| Linking given detection, clean | 66% | 58% | -0.09 (-0.14 to -0.02) |
| Moving clean tracks: total / matched by manual | 139 / 63 (45%) | 210 / 105 (50%) | |

- Clean-track recall improves in every movie (the smallest gain is +0.05, in 1016; the largest +0.19 in 1001), in both
  conditions (median 0.17 to 0.33 in sg100, 0.27 to 0.36 in sg1035), and the number of matched moving tracks goes up 67%
  with the share of matched moving tracks about unchanged.
- Raw linking given a detection is a few points lower (more distractors), and cleaning removes about 26 points of the
  spots that reach raw tracks, so cleaning is now the largest loss, followed by detection.
- Cleaning rules compared offline on the new raw tracks (pooled, 8 movies): the current rule (span at least 5, turn
  below 1.4) keeps 1,336 tracks with spot recall 0.34 and 105 of 210 moving tracks matched; dropping the turn cut gives
  recall 0.45 but 316 moving tracks of which 121 are matched (38%); a mean flow residual under 4 px instead of the turn
  cut gives recall 0.40 with 195 moving tracks, 105 matched (54%) but 2.3 times as many kept tracks overall;
  residual under 2 px gives recall 0.24; straightness of at least 0.7 gives 0.26. No rule is clearly better; a
  residual-based rule is a modest option, not a fix.

## 4o. Arms B and C reproduced, and a first side-by-side on the eight tuning movies (2026-12-10)

`scripts/old_kalman_pipeline.py run` on the eight annotated tuning movies (default output folder `armB_kalman_unpruned`):
all 74 validated tracks (arm C) are in the regenerated output (arm B) with the same ids, and all 1,082 spots are
identical (largest position difference 3e-13 px). The unpruned output has 2,106 tracks, so the old manual pruning kept
3.5% of them. A `shapely` RuntimeWarning from the self-intersection filter (zero-length segments are treated as not
crossing) occurs in the notebook's logic as well; that filter removed only 1 of 349 tracks in the first movie.

Scored against the manual GT, pooled over the eight tuning movies (spot recall: annotated spots with a track node within
10 px in the same frame; intervals from a bootstrap over movies; "moving" per `TrainTracks.moving`; "matched": at least
half of a track's nodes within 10 px of an annotated spot):

| Arm | Tracks | Spot recall | Annotated tracks with at least half their spots in one track | Moving tracks: total / matched (share) |
|---|---|---|---|---|
| B, Kalman, no pruning (per-movie thresholds 0.00013 to 0.00019, N = 5) | 2,106 | 0.31 (0.25 to 0.35) | 0.19 | 1,335 / 94 (7%) |
| C, Kalman, manually pruned | 74 | 0.14 (0.10 to 0.18) | 0.11 | 63 / 44 (70%) |
| ILP, current setting (fixed 0.00017, N = 5, old flow, -72) | 585 | 0.19 (0.14 to 0.25) | 0.12 | 139 / 63 (45%) |
| ILP, new setting (0.00013, N = 10, tuned flow, -36) | 1,336 | 0.34 (0.30 to 0.38) | 0.26 | 210 / 105 (50%) |

- The new ILP setting recovers as many annotated spots as unpruned Kalman (0.34 against 0.31) and more annotated tracks
  (0.26 against 0.19), with about six times fewer moving tracks to sift (210 against 1,335) and more of the matched ones
  (105 against 94). Against the pruned Kalman result it finds 2.4 times as many matched moving tracks (105 against 44) at
  50% rather than 70% match share, without the manual pruning.
- The old ILP setting was worse than Kalman on recall (0.19 against 0.31), so the setting changes, not the ILP itself,
  made the difference.
- In terms of annotated tracks (265 in the eight movies): the 105 matched moving tracks of the new ILP setting touch
  91 distinct annotated tracks (34%, at least 3 spots each, about 1.2 matched pieces per annotated track) and cover at
  least half the spots of 63 of them (24%). The same figures for unpruned Kalman are 87 (33%) and 44 (17%), for
  pruned Kalman 43 (16%) and 26 (10%), and for the current ILP setting 56 (21%) and 32 (12%). So a "matched" track
  is nearly always a distinct annotated track, not a fragment of one already counted.
- Caveats: arm B used a hand-picked threshold per movie while the ILP uses one fixed threshold, so the arms do not share
  detections; the ILP's new setting was tuned on these same movies and annotations (held-out movies are untouched); arm D
  (ILP without flow) is still missing, so the gain cannot yet be split between the ILP and the flow; the match share only
  counts particles that were annotated (moving, longer-range).

## 4p. Arm D (ILP without flow) against arm E (ILP with the tuned flow), eight tuning movies (2026-12-10)

Same detections (0.00013, N = 10), same ILP and same cleaning; only the flow differs (D: no flow, link cost from the
distance between detections; E: preset `w9b2l6ns`). D was run at three edge constants; E only at -36 so far on all eight
movies (E at -72 exists for two movies). Pooled, spot-weighted; intervals from a bootstrap over movies.

| Arm | Clean-track recall of spots | Annotated tracks with at least half their spots in one clean track | Linking given detection, raw / clean | Moving clean tracks: total / matched (share) | ILP solve time, sum over movies |
|---|---|---|---|---|---|
| D, no flow, -72 | 0.29 (0.26 to 0.33) | 0.22 | 85% / 46% | 600 / 94 (16%) | 1,519 s |
| D, no flow, -48 | 0.23 (0.19 to 0.28) | 0.18 | 78% / 38% | 212 / 61 (29%) | 1,314 s |
| D, no flow, -36 | 0.16 (0.14 to 0.19) | 0.12 | 69% / 26% | 67 / 26 (39%) | 1,215 s |
| **E, tuned flow, -36** | **0.34 (0.30 to 0.38)** | **0.28** | **91% / 58%** | **210 / 105 (50%)** | 1,196 s |

- D's best setting is -72. Tightening the constant raises its match share but costs recall quickly, because without
  flow the cost measures how far a particle moved and rejects fast steps.
- E at -36 beats D at its best (-72): clean recall +0.05 (95% interval +0.03 to +0.07), better linking, and 105 matched
  moving tracks (against 94) among only 210 moving tracks (against 600), so about three times fewer unmatched moving tracks
  for the same number of matches. It is also faster to solve. E beats D at -36 by +0.18 (+0.14 to +0.21).
- Per movie, E at -36 has higher clean recall than D at -72 in seven of the eight movies (differences from +0.02 to
  +0.08) and equal recall in sg100_Well3_1009 (0.24). The match share of moving tracks is higher with flow in the
  dense sg1035 movies by a wide margin (1006: 3% to 22%; 1016: 4% to 22%; 1013: 11% to 41%).
- Fairness: D was tried at three constants and E at one; E at -72 and -48 on all eight movies would complete the grid.

## 4q. The complete grid: D and E at the same three edge constants (2026-12-10)

E (tuned flow) was run at -72 and -48 on all eight tuning movies as well, so both arms now have the same grid. Same
detections, ILP and cleaning; pooled and bootstrapped as in 4p.

| Edge constant | Arm | Clean-track recall of spots | Annotated tracks with at least half their spots in one clean track | Linking given detection, raw / clean | Moving clean tracks: total / matched (share) |
|---|---|---|---|---|---|
| -72 | D, no flow | 0.29 (0.26 to 0.33) | 0.22 | 85% / 46% | 600 / 94 (16%) |
| -72 | **E, flow** | **0.40 (0.35 to 0.45)** | **0.32** | **92% / 64%** | 722 / **140** (19%) |
| -48 | D, no flow | 0.23 (0.19 to 0.28) | 0.18 | 78% / 38% | 212 / 61 (29%) |
| -48 | **E, flow** | **0.37 (0.33 to 0.42)** | **0.30** | **91% / 61%** | 355 / **123** (35%) |
| -36 | D, no flow | 0.16 (0.14 to 0.19) | 0.12 | 69% / 26% | 67 / 26 (39%) |
| -36 | **E, flow** | **0.34 (0.30 to 0.38)** | **0.28** | **91% / 58%** | 210 / **105** (50%) |

- At every constant the flow gives more: clean-track recall is higher by +0.11 at -72 (95% interval +0.08 to +0.14), +0.14
  at -48 (+0.11 to +0.18) and +0.18 at -36 (+0.15 to +0.21), and the gap widens as the constant tightens, because
  distance alone cannot tell a fast true link from a distractor. Best against best (-72), the flow adds 11 points of
  recall and 46 matched moving tracks (140 against 94).
- E is higher than D in seven of eight movies at -72 (the exception is sg1035_Well4_1016, 0.28 against 0.29).
- The edge constant is a dial between recall and precision for both arms. For E: -72 gives the most recall (0.40) and 140
  matched moving tracks among 722, -36 gives the cleanest set (50% matched, 210 moving tracks, 0.34 recall), -48 sits between.
  Choose the operating point, on tuning movies only, by a rule written down in advance (for example the most matched
  moving tracks subject to a minimum match share), then freeze it; the paper can show all three points as a curve.

## 4r. Arm F: Kalman linking on the ILP's detections (2026-12-10)

`old_kalman_pipeline.py link-from-blobs` on the eight tuning movies, detections identical to the ILP arms (0.00013, N = 10,
`blobs.csv` of the E run), cleaned with the pipeline's rule (span at least 5, turn below 1.4 rad). Pooled:

| Arm | Tracks | Spot recall | Annotated tracks with at least half their spots in one track | Moving tracks: total / matched (share) |
|---|---|---|---|---|
| B, Kalman, own detections, notebook filters | 2,106 | 0.31 | 0.19 | 1,335 / 94 (7%) |
| **F, Kalman, same detections, pipeline cleaning** | **16,460** | **0.54 (0.50 to 0.58)** | 0.29 | **7,759 / 130 (2%)** |
| D, ILP without flow, -72 | 2,371 | 0.29 | 0.20 | 600 / 94 (16%) |
| E, ILP with flow, -72 | 2,406 | 0.40 | 0.31 | 722 / 140 (19%) |
| E, ILP with flow, -48 | 2,012 | 0.37 | 0.29 | 355 / 123 (35%) |
| E, ILP with flow, -36 | 1,336 | 0.34 | 0.26 | 210 / 105 (50%) |

- The greedy Kalman linker assigns almost every detection to some track, so on dense detections it produces about eight times
  as many tracks as the ILP (16,460 against 2,012 to 2,406) and the pipeline's cleaning rule removes few of them. Its spot
  recall is the highest (0.54) because nearly every detection ends up in a track, but spot recall rewards clutter.
- Measured by annotated tracks recovered, F is level with the ILP with flow (0.29 against 0.26 to 0.31) and has a similar
  number of matched moving tracks (130 against 105 to 140), but among 7,759 moving tracks, 60 moving tracks per match
  against 5 (E at -72) or 2 (E at -36).
- Caveat: the cleaning rule was designed for the ILP's output, not the Kalman's. The notebook's own filters (net
  displacement above 10 px, at most 10 self-intersections; `--cleaning old`) are the fairer test of Kalman at its best.

With the notebook's own filters on the same detections (arm F-old, folder `armF_kalman_same_detections_oldfilters`):
10,396 tracks, spot recall 0.52 (0.48 to 0.56), annotated tracks with at least half their spots in one track 0.29, moving
tracks 7,680 of which 116 are matched (2%), about 66 moving tracks per match. So the Kalman linker's problem is not the
cleaning rule: on dense detections it produces five or more times as many tracks as the ILP whichever filters are used,
while on the sparser detections of arm B (hand-picked thresholds, N = 5) it gave 14 moving tracks per match. The ILP with
flow gives 5 (at -72) or 2 (at -36), and improves rather than degrades with the denser detections.

## 4s. traccuracy, all arms, eight tuning movies (2026-12-10)

`scripts/benchmark_traccuracy.py --split tuning`; points matched one-to-one within 10 px in the same frame; spots and links
pooled over the eight movies (4,225 annotated spots); intervals from a bootstrap over movies (wide, 8 movies, two of which
hold 40% of the spots). "Moving" keeps only predicted tracks satisfying the moving rule, the class the annotation covers.
Precision is a lower bound everywhere, because unannotated moving particles count as false positives.

| Arm (moving view, 10 px) | Pred. tracks | Spot recall | Spot precision | Link recall | Link precision | Link F1 |
|---|---|---|---|---|---|---|
| B Kalman, own detections | 1,335 | 0.28 | 0.09 | 0.20 | 0.06 | 0.10 |
| C Kalman, manually pruned | 63 | 0.14 | 0.61 | 0.11 | 0.48 | 0.18 |
| D ILP, no flow, -72 | 600 | 0.24 | 0.19 | 0.21 | 0.17 | 0.19 |
| E ILP + flow, -72 | 722 | 0.37 | 0.24 | 0.32 | 0.21 | 0.26 |
| E ILP + flow, -48 | 355 | 0.34 | 0.38 | 0.30 | 0.35 | 0.33 |
| E ILP + flow, -36 | 210 | 0.30 | 0.52 | 0.28 | 0.49 | 0.36 |
| F Kalman, same detections | 7,759 | 0.49 | 0.02 | 0.32 | 0.014 | 0.03 |
| F-old Kalman, notebook filters | 7,680 | 0.49 | 0.02 | 0.32 | 0.014 | 0.03 |

What it shows:

- Flow ablation: at the same edge constant, flow raises link recall from 0.21 to 0.32 and link precision from 0.17 to 0.21
  (moving view). The pooled intervals overlap a little (recall 0.18 to 0.26 against 0.27 to 0.38); a paired bootstrap over
  movies is still to be added.
- E at -36 against the manually pruned result C: link recall 0.28 against 0.11 at the same or higher precision (0.49
  against 0.48), so the automated pipeline replaces the manual pruning without losing precision.
- Kalman on the ILP's detections (F, F-old) reaches link recall 0.32, equal to E at -72, with precision of 1.4%: about 7,700
  moving tracks, almost all unmatched. Its higher spot recall (0.49) is partly chance matches among so many tracks, so
  compare link recall and precision, not spot recall.
- Link F1 is still rising at -36 (0.26, 0.33, 0.36 for -72, -48, -36), so the sweep does not bracket the optimum; run
  -30 and -24 before freezing the edge constant.
- Per movie the picture is the same but noisy: 1006 (9 annotated tracks) and 1016 (16) are small, and 1016 shows no
  benefit from flow (D and E near equal).
- Matching at 15 px changes the values by 0.01 to 0.02 and not the ordering.

## 4t. Edge-constant sweep, -30 and -24, and the rule for choosing the operating point (written 2026-12-10, before the runs)

Link F1 was still rising at -36 (section 4s), so E and D are run at -30 and -24 as well (tuning movies only). The rule for
the frozen edge constant is fixed here, before the new results are looked at:

1. Use arm E, moving view, 10 px match, pooled over the eight tuning movies (`traccuracy_pooled.csv`).
2. Among the edge constants run, keep those with link precision of at least 0.35.
3. Of those, choose the one with the highest link recall. If two are within 0.01 in link recall, take the one with fewer
   moving tracks (cleaner output).
4. If no constant reaches precision 0.35, or the best one sits at the end of the grid, say so and extend the grid; do not
   relax the threshold.

Link F1 is reported alongside but is not the criterion: precision is a lower bound here (unannotated movers count as false
positives), so F1 leans towards precision. The same constants are run without flow (arm D) so the flow ablation can be shown
across the whole curve. The held-out movies are not scored until the chosen setting is written to the frozen-settings file.

### Result (2026-12-10, eight tuning movies, moving view, 10 px)

| Edge constant | E link recall | E link precision | E link F1 | E moving tracks | D link recall | D link precision |
|---|---|---|---|---|---|---|
| -72 | 0.32 | 0.21 | 0.26 | 722 | 0.21 | 0.17 |
| -48 | 0.30 | 0.35 | 0.33 | 355 | 0.15 | 0.31 |
| -36 | 0.28 | 0.49 | 0.36 | 210 | 0.07 | 0.39 |
| -30 | 0.27 | 0.55 | 0.36 | 176 | 0.04 | 0.45 |
| -24 | 0.26 | 0.59 | 0.36 | 160 | 0.02 | 0.48 |

Applying the rule: the constants with link precision of at least 0.35 are -48 (0.354), -36, -30 and -24; the highest link
recall among them is -48 (0.304), which is not the end of the grid. **Chosen: -48.** It clears the precision threshold
narrowly (pooled interval 0.25 to 0.42), so the choice is sensitive to the threshold: a threshold of 0.40 would pick -36 and
0.50 would pick -30. Link F1 is flat from -36 to -24 (0.36), so the sweep is now bracketed: past -36, recall falls about
0.01 per step while precision keeps rising.

Flow ablation across the whole range: D loses its links as the constant tightens (recall 0.15 at -48 and 0.02 at -24) while
E keeps 0.26 even at -24. At comparable precision (about 0.3) E has about twice D's link recall; at precision about 0.4,
E (between -48 and -36) has about 0.29 against 0.07 for D at -36. Against the manually pruned result C (link recall 0.11,
precision 0.48), E at -36 has 0.28 at 0.49, and E at -24 has 0.26 at 0.59: more than twice the recall with equal or better
precision.

## 4u. Cleaning cutoffs, swept on the stored raw tracks (2026-12-10, eight tuning movies, E with flow)

Each raw `tracks.geff` was scored per track (annotated links it contains, by the 10 px matcher) and the cleaning rules were
re-applied offline from `flow_scores.csv` (scratch code, not in the repo): minimum span 1 to 8 and turn-incoherence cutoff
none, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5. Numbers are link recall / link precision in the moving view; they agree with the
traccuracy table to about 0.01.

| Edge constant | Raw tracks, all view (ceiling) | Raw, moving view, no cleaning | Current rules (span 5, turn 1.4) | Best F1 setting |
|---|---|---|---|---|
| -72 | 0.50 / 0.017 | 0.41 / 0.06 | 0.33 / 0.22 | span 8, turn 1.4 (F1 0.275 against 0.264) |
| -48 | 0.50 / 0.021 | 0.38 / 0.19 | 0.31 / 0.36 | span 1 to 6, turn 1.4 (0.338 against 0.336) |
| -36 | 0.50 / 0.026 | 0.35 / 0.37 | 0.29 / 0.51 | span 5, turn 1.4 (0.366) |

- The turn cutoff 1.4 is the F1 optimum at all three edge constants; 1.2 and 1.7 are worse on both sides. No change is needed.
- Minimum span matters little in the moving view (span 5 costs 0.005 link recall); the moving rule already removes short
  fragments. Leave at 5.
- The turn cutoff and the edge constant are two dials on the same precision-recall curve: at -36 the cleaned output (0.29 /
  0.51) and the uncleaned moving output (0.35 / 0.37) have equal F1.
- The ceiling is the finding: the raw ILP tracks contain the correct link for only about half of the annotated links, at every
  edge constant, which is about the share expected when both ends of a link must be detected (spot recall squared). Linking
  and cleaning lose a further 0.1 to 0.2; the detector is what limits link recall.

## 4t-b. Next: detection threshold

The detection grid (section 4g) gives mean spot recall of 0.68 at threshold 0.00013 (848 detections per frame) with N = 10,
and 0.89 at 0.0001 (2,824 per frame; about 0.19 of that recall is expected by chance at 10 px). Planned: run E on the tuning
movies at 0.0001 with N = 10, first on 1001 and 1016, then all eight, then repeat the edge-constant sweep, then freeze.

**Update 2026-12-10 (evening).** 0.0001 with N = 10 was run end to end with E, edge constant -48 (`results_t0001_n10_e48_fw9b2l6ns`).
sg1035_Well4_1016 (the densest tuning movie) did not finish: it was still in the ILP after about 52 minutes and was
stopped (candidate graph presumably millions of edges; at 0.00013 it had 232,620 edges and a 594 s solve). sg100_Well1_1001
finished in 17 minutes (candidate graph 44,725 nodes and 302,672 edges; 14,846 detections at 0.00013).

| 1001, E, edge -48, moving view, 10 px | Link recall | Link precision | Link F1 | Moving tracks |
|---|---|---|---|---|
| 0.00013, N = 10 | 0.28 | 0.45 | 0.34 | 77 |
| 0.0001, N = 10 | 0.37 | 0.21 | 0.27 | 250 |

The two are not at the same operating point (more detections make -48 looser), so the next check is 0.0001 at -30 and -24
on 1001. Decision rule, written before the runs: adopt 0.0001 only if some edge constant gives link precision of at least
0.44 with link recall at least 0.05 higher than 0.00013 at -48 (0.28). Otherwise stay at 0.00013 and report detection as the
limit on link recall. A pass is provisional (one movie) and would justify building flow-gated candidate edges (only
candidate links near the flow-predicted position) before running the other movies; a fail means no code change.

**Result (2026-12-11, sg100_Well1_1001, moving view, 10 px, own quick scorer; about 0.01 above traccuracy).** Link recall /
precision / moving tracks:

| Edge constant | 0.00013, N = 10 | 0.0001, N = 10 |
|---|---|---|
| -72 | 0.30 / 0.35 / 112 | |
| -48 | 0.28 / 0.45 / 77 | 0.39 / 0.22 / 250 |
| -36 | 0.26 / 0.56 / 57 | |
| -30 | | 0.32 / 0.43 / 105 |
| -24 | | 0.30 / 0.54 / 81 |

The rule fails: at precision 0.44 or more the best recall at 0.0001 is 0.30 (-24), and -30 reaches 0.32 at 0.43, against the
bar of 0.33. At matched precision the gain from the lower threshold is about 0.04 link recall (0.32 against 0.28 near
precision 0.45; 0.30 against 0.26 near 0.55), with about 4 times the detections and a candidate graph too large for the
densest movie. **Decision: stay at 0.00013 with N = 10; report detection as the limit on link recall.**

**Decisions before freezing (2026-12-11).**

- Top rows: `drop_top_rows = 1` (the artifact is row y = 0), applied after detection and before the density filter; now the
  pipeline default (`--drop-top-rows 0` reproduces earlier runs). The tuning movies are re-run with `TAG=top1` to confirm
  the scores are unchanged.
- Moving rule kept at extent of at least 30 px and at least 3 steps above 2 px per frame. It is a scope definition anchored
  to the annotation (97% of annotated tracks and 98% of annotated spots pass; shortest annotated extent 15 px), not a tuned
  value, but it is a strong precision dial (E at -48, clean tracks: link precision 0.12 without it, 0.23 at 20 px, 0.36 at
  30 px, 0.56 at 45 px; recall 0.34, 0.33, 0.31, 0.28), so every number must state it. It is not applied by the pipeline; it
  is now a `moving` label column in `flow_scores.csv` (does not change `tracks_clean.geff`).
- Pausing: annotated tracks that pause for 20 to 40% of their steps are recovered as well as the rest (link recall 0.37
  against 0.38), while tracks that never pause (continuously fast) are the weakest (0.19); tracks pausing over 40% of
  the time are too few (13) to judge. The pausing cost sits upstream, in the density filter (a particle that sits in one 5 px
  bin for N or more frames is removed).

## 4v. Held-out result, wells 5 to 8, frozen settings (2026-12-11, scored once)

Settings: `ground_truth/frozen_settings_2026-12-11.json` (SHA-256 of the file `47a1d27a...b4ec`, written into every result row).
Eight held-out movies, `scripts/benchmark_traccuracy.py --split heldout`, moving view, 10 px, pooled; intervals from a
bootstrap over the eight movies (rough). Tuning values (same arms, section 4s and 4t, -48 for D and E) in the last column.

| Arm | Link recall | Link precision | Link F1 | Moving tracks | Tuning recall / precision |
|---|---|---|---|---|---|
| B Kalman, own detections | 0.20 (0.15 to 0.24) | 0.09 | 0.12 | 973 | 0.20 / 0.06 |
| C Kalman, manually pruned | 0.12 (0.12 to 0.19) | 0.52 | 0.19 | 68 | 0.11 / 0.48 |
| D ILP, no flow, -48 | 0.18 (0.13 to 0.23) | 0.23 | 0.20 | 318 | 0.15 / 0.31 |
| E ILP with flow, -48 | 0.34 (0.27 to 0.39) | 0.28 (0.25 to 0.35) | 0.31 | 480 | 0.30 / 0.35 |
| F Kalman, same detections | 0.34 | 0.010 | 0.02 | 12,024 | 0.32 / 0.014 |
| F-old Kalman, notebook filters | 0.35 | 0.009 | 0.02 | 11,837 | 0.32 / 0.014 |

- E replicates: link recall 0.34 (tuning 0.30) and precision 0.28 (tuning 0.35, inside the tuning interval).
- Flow ablation holds: E 0.34 / 0.28 against D 0.18 / 0.23; the recall intervals do not overlap.
- Against manual pruning: E has about 2.8 times C's link recall at the frozen constant but lower precision (0.28 against
  0.52); matching C's precision needs a tighter constant (on tuning -36 gave 0.49 precision at 0.28 recall). Only -48 was
  run on held-out.
- Kalman on the same detections (F, F-old) matches E's link recall at about 1% precision (about 12,000 moving tracks).
**Paired comparison by movie** (E minus the other arm, moving view, 10 px; pooled counts resampled over the eight
movies, 5,000 draws; difference with 95% interval; from `traccuracy_long.csv`):

| E minus | Link recall | Link precision | Link F1 | Movies where E is higher (recall / precision) |
|---|---|---|---|---|
| D (no flow) | +0.16 (+0.10 to +0.21) | +0.06 (+0.01 to +0.09) | +0.11 (+0.06 to +0.15) | 8 of 8 / 5 of 8 |
| B (old Kalman) | +0.14 (+0.10 to +0.18) | +0.19 (+0.15 to +0.27) | +0.19 (+0.16 to +0.23) | 8 of 8 / 8 of 8 |
| C (manually pruned) | +0.22 (+0.16 to +0.26) | -0.24 (-0.31 to -0.15) | +0.12 (+0.08 to +0.15) | 8 of 8 / 2 of 8 |
| F (Kalman, same detections) | 0.00 (-0.06 to +0.04) | +0.28 (+0.24 to +0.34) | +0.29 (+0.26 to +0.31) | 3 of 8 / 8 of 8 |

F has the higher link recall in five of the eight movies (1020, 1022, 1023, 1028, 1029); its pooled recall equals E's only
because E is clearly higher in the other three, so "equal recall at 1% precision" is the accurate statement, not
"E recovers more".

- Not done: held-out curve at other constants.

## 4w. What the frozen pipeline does and does not capture (2026-12-14, 16 annotated movies, sandbox analysis)

`review_pipeline_tracks.py --mode missed` logic, run on the frozen results (`..._top1`). Each annotated track is followed
by a clean track if at least half its spots lie within 10 px of nodes of one clean track.

| Outcome for the 565 annotated tracks | Tracks | Share of tracks | Share of annotated spots |
|---|---|---|---|
| Followed by a clean track | 182 | 0.32 | 0.36 |
| Not detected (under half the spots have a detection) | 163 | 0.29 | 0.24 |
| Detected but broken or mislinked in the raw tracks | 136 | 0.24 | 0.26 |
| Tracked, then removed by the cleaning rules | 84 | 0.15 | 0.14 |

By annotated speed (mean px per frame), share of tracks followed: 3 to 6 px 0.43 (34 of 80), 6 to 10 px 0.44, 10 to 15 px
0.23, above 15 px 0.11. The fast tracks are lost mostly to non-detection and breaking, so the pipeline under-represents the
fastest particles, which matters for any speed comparison in the biology.

Clean tracks by class over the 16 annotated movies: short-range 2,880, stationary (extent under 10 px) 1,188, moving 628,
moving with pauses 195. Note that the `moving` column in `flow_scores.csv` is computed on all raw tracks before cleaning;
the biology must use tracks that are both clean and moving (823 over these 16 movies, about 51 per movie).
Whether the short-range and stationary tracks are real is to be judged by eye with `review_pipeline_tracks.py`.

**Visual review, sg100_Well1_1001 (2026-12-14; blind random sample of the frozen pipeline's clean tracks, one observer).**

| Class | Tracks | Good | Real, track errors | Not a particle | Unsure |
|---|---|---|---|---|---|
| moving | 15 | 9 (0.60) | 3 (0.20) | 2 (0.13) | 1 |
| moving with pauses | 15 | 11 (0.73) | 3 (0.20) | 1 (0.07) | 0 |
| short-range | 15 | 5 (0.33) | 1 (0.07) | 7 (0.47) | 2 |
| stationary | 12 | 5 (0.42) | 0 | 7 (0.58) | 0 |

Moving classes together: 20 of 30 good (0.67), 26 of 30 real particle at least partly followed (0.87), 3 of 30 noise. Short-range
and stationary tracks are about half noise. One movie and 12 to 15 tracks per class, so each share has a wide interval
(roughly +/- 0.2); a second movie from the other condition (sg1035) is still to be reviewed.

**Second movie, sg1035_Well4_1013 (same protocol; obtained by subtracting the first movie from the two-movie summary).**
Moving + moving-with-pauses classes: 10 of 23 good (0.43), 7 errors (0.30), 6 noise (0.26), against 20 of 30 good (0.67),
6 errors (0.20), 3 noise (0.10) in sg100_Well1_1001. Difference in good share: Fisher exact p = 0.10 (not significant at
these sizes, direction consistent with the denser sg1035 movies). Both movies together: 30 of 53 good (0.57, 95% interval
0.43 to 0.69), 43 of 53 real particle at least partly followed (0.81), 9 of 53 noise (0.17). Short-range: 9 of 30 good, 60%
noise; stationary: 14 of 27 good, 44% noise. Because the biology compares the two conditions, track quality may differ
between them; planned sensitivity analyses: stricter moving rule (extent at least 45 px, at least 5 moving steps) and all
clean tracks, with the review noise rates reported per condition. A bound on the effect of noise alone: if noise tracks
never cotrack, dividing each condition's cotracking fraction by its real-track share changes a ratio of 8 to about 7.

**Ten movies reviewed (2026-12-14; 529 tracks, blind, one observer; sg100 1001, 1003, 1012, 1020, 1027; sg1035 1008, 1013, 1014, 1022, 1031).**
Share of tracks by verdict, per condition (good includes the few tracks only visible after preprocessing):

| Condition, class | Tracks | Good | Real, track errors | Not a particle |
|---|---|---|---|---|
| sg100, moving | 69 | 0.67 | 0.14 | 0.17 |
| sg100, moving with pauses | 59 | 0.69 | 0.17 | 0.14 |
| sg100, short-range | 72 | 0.39 | 0.03 | 0.56 |
| sg100, stationary | 62 | 0.74 | 0.03 | 0.23 |
| sg1035, moving | 70 | 0.27 | 0.13 | 0.57 |
| sg1035, moving with pauses | 47 | 0.53 | 0.11 | 0.36 |
| sg1035, short-range | 75 | 0.36 | 0.09 | 0.55 |
| sg1035, stationary | 75 | 0.84 | 0.01 | 0.13 |

- Moving classes combined: sg100 87 of 128 good (0.68), 16% noise; sg1035 44 of 117 good (0.38), 49% noise (Fisher p
  below 0.001 for both good and noise; errors do not differ, p = 0.46). Track quality of the moving classes differs strongly
  between conditions and between movies (noise 0 to 8% in sg100 1027 and 1003, 50 to 65% in sg100 1020 and several sg1035
  movies).
- Stationary tracks are mostly real puncta (0.74 and 0.84 good); short-range tracks are about half noise in both conditions.
  The two-movie impression that stationary tracks were half noise did not hold with more movies.
- Noise tracks in the moving classes are shorter: median extent 33 to 40 px against 49 to 59 for real ones, median 7 to 8
  nodes against 10 to 15. Looks like chance chains through dense detections that just pass the 30 px moving rule.
- Exploratory (cutoffs looked at on this same sample): an extent of at least 45 px leaves 5% noise in sg100 and 10% in
  sg1035 (keeping 58% and 33% of the moving-class tracks); at least 60 px leaves 2% and 0% (keeping 38% and 15%). To confirm
  on a fresh sample (`--min-extent 45 --seed 100`, movies not yet reviewed) before using it as the biology filter. The
  benchmark's moving rule (30 px) is unchanged; the stricter filter is a downstream step.

**Confirmation sample (2026-12-14, `--min-extent 45 --seed 100`, six movies not seen before: sg100 1010, 1017, 1025; sg1035
1005, 1021, 1032; 94 tracks, blind).** sg100: 75 tracks, 65 good (0.87), 6 real with errors (0.08), 4 noise (0.05, 95% interval
0.02 to 0.13): criterion (noise at most 10%) met. sg1035: 19 tracks, 13 good (0.68), 4 errors (0.21), 2 noise (0.11, 95%
interval 0.03 to 0.31): at the boundary and uninformative because so few sg1035 tracks pass the filter (2, 5 and 12 per
movie). Pooling the selection and confirmation samples, sg1035 noise at extent of at least 45 px is 6 of 58 (0.10).

**Tracks that pass, all 32 movies (clean, at least 3 moving steps).** Extent at least 30 / 45 / 60 px: sg100 934 / 435 / 256;
sg1035 608 / 161 / 74. Clean tracks overall: sg100 4,118, sg1035 5,373, so the share with extent of at least 45 px is 10.6% in
sg100 and 3.0% in sg1035 (per well, sg1035 has 35 to 47 such tracks; eight movies have fewer than 10). Whether this is biology
(less long-range transport after BORC1 knockdown) or the denser detections of the sg1035 movies is not separable here.
At the earlier cotracking rates (7.6% and 0.9%) the expected number of cotracking tracks would be about 33 in sg100 and 1 to 2
in sg1035: the comparison is possible but rests on very few events in the knockdown condition.

**More sg1035 review (2026-12-14; 24 movies reviewed in total; `--min-extent 45 --seed 101`, eight sg1035 movies).** At an
extent of at least 45 px the noise share in sg1035 is 18% (25 of 137, interval 0.13 to 0.26; the fresh seed-101 sample alone
0.19), not the 10% of the smaller sample, so extent alone does not meet the criterion (noise at most 10% in each condition);
in sg100 it is 5% (8 of 148). Noise tracks are short in nodes (sg1035 median 8 against 17 for good tracks). Adding a minimum
node count (exploratory, on the reviewed tracks; counts of tracks available in all 32 movies):

| Rule (clean tracks, at least 3 moving steps) | sg100 available / noise | sg1035 available / noise |
|---|---|---|
| extent at least 30 px | 934 / 0.12 | 608 / 0.36 |
| extent at least 45 px | 435 / 0.05 | 161 / 0.18 |
| 45 px and at least 10 nodes | 278 / 0.04 | 103 / 0.08 |
| 45 px and at least 12 nodes | 227 / 0.00 | 88 / 0.07 |
| 60 px | 256 / 0.03 | 74 / 0.05 |
| 60 px and at least 10 nodes | 199 / 0.02 | 60 / 0.02 |
| 75 px | 166 / 0.00 | 47 / 0.00 |
| 30 px and at least 15 nodes | 193 / 0.01 | 111 / 0.04 |

Of the 103 sg1035 tracks passing 45 px with 10 nodes, 86 have already been reviewed, so the noise rate for that rule is nearly
a census, not a sample. A node-count minimum removes short-lived tracks and so biases against the fastest particles (which
are already under-recovered); an extent minimum does not. Any speed comparison must state the filter.

**Census of the sg1035 population (2026-12-14, 28 movies reviewed).** All 103 sg1035 tracks that pass extent of at least 45 px
with at least 10 nodes (and at least 3 moving steps) are now labelled: 80 good (0.78), 13 real with track errors (0.13), 10 not
a particle (0.10; five of the ten are in the two sg1035 Well 2 movies 1005 and 1006). Under the stricter rule (60 px, 10
nodes) all 60 sg1035 tracks are labelled: 52 good, 7 errors, 1 noise (0.02). In sg100, 98 of the 278 tracks passing the primary
rule are labelled: 85 good (0.87), 9 errors, 4 noise (0.04, interval 0.02 to 0.10); 81 of 199 under the stricter rule, 2 noise
(0.02). The criterion (noise at most 10% in each condition) is met by the primary rule. Analysis plan: `docs/biology_plan.md`.

## 5. How the GT will be used

**Benchmark plan (agreed 2026-12-09), to start once the 16 manual movies are done.** Five arms, A to E (note that D
and E are swapped relative to earlier notes, to follow the observer's order):

| Arm | What |
|---|---|
| A | Full manual annotation (the reference) |
| B | Preprocess, LoG, Kalman linking, no editing |
| C | B followed by manual pruning of bad tracks (effort baseline; optional on a subset) |
| D | ILP linking without optical flow |
| E | ILP linking with optical flow (the method) |

Where each arm lives (experiment folder `$DS`; letters in the folder names so the arms cannot be confused):

| Arm | Location | Notes |
|---|---|---|
| A, manual | `20261207_FullManualGT/<movie>.csv` | name kept because the scripts default to it |
| B, Kalman unpruned | `armB_kalman_unpruned/<movie>_kalman_tracks.csv` | output of `scripts/old_kalman_pipeline.py run` (default folder) |
| C, Kalman pruned | `ground_truth/<movie>_valid_tracks.csv` in the repo (originals in `tracking_results_old/`) | the old validated tracks; not regenerated |
| D, ILP without flow | `armD_ilp_noflow/` | not built yet |
| E, ILP with flow | `results_t00013_n10_e36_fw9b2l6ns/<movie>/tracks_clean.geff` (provisional) | the frozen setting is decided after the rules are reviewed |
| F, Kalman on the ILP's detections | `armF_kalman_same_detections/<movie>_kalman_tracks.csv` | `old_kalman_pipeline.py link-from-blobs --blobs-from <ILP results folder>`; the notebook's Kalman linker on the detections the ILP arms use, cleaned with the pipeline's rule (`--cleaning old` gives the notebook's own filters, folder suffix `_oldfilters`) |

Arms B and C come from the old pipeline (`Kalman_tracker_20250716.ipynb`), now scripted as
`scripts/old_kalman_pipeline.py`. Its per-movie parameters are in `ground_truth/old_pipeline_params.csv`, read from
the old validated CSVs (only the LoG threshold varies between movies, 0.00013 to 0.00021; everything else is
constant). B is the script's unpruned output; C is the old validated tracks (`ground_truth/*_valid_tracks.csv`),
which should be a subset of B with the same track ids if the reproduction works (the script reports this).
Because the old pipeline used per-movie thresholds, B as reproduced does not share detections with arms D and E
(fixed 0.00017). Decide whether the benchmark reports B as the old pipeline was used, or also B on the TrainTracks
detections.

Run in this order: (1) settle the detection settings and the other rules on tuning movies, then freeze them; (2) run
B to E on the same detections, with parameters and code version recorded; (3) score every arm against A on the
held-out movies, with intervals from a bootstrap over movies. Two levels, so that weak detection does not hide the
linkers: an end-to-end level, and a linking-only level in which the manual spots (with realistic jitter and some false
detections) are the detections. Report scores for moving tracks (the moving rule), stratified by speed, and say that
the observer was not blinded and that short-range tracks have no recall estimate.

Planned, not yet run:
- Score arms B to E against the full manual GT on detection (precision, recall at a stated distance tolerance)
  and on track level (for example traccuracy or HOTA).
- Benchmark linking separately from detection, by feeding the manual spots (with realistic jitter and added
  false detections) to each linker, so the effect of optical flow is not hidden by detector misses.
- Score the old GT against the full manual GT to quantify how much of the real particle population it covers.
- Report recall stratified by particle speed and intensity, so any visibility bias in the raw-movie GT shows.
- Fix parameters on one set of wells and report on the held-out wells.
- State in the paper that the observer was not blinded to condition, and that precision is limited by what is
  visible in the raw movie.

## Changelog

- 2026-12-07: full manual GT started (movie 1 done). Old-GT parameters documented from `tracking_results_old/`.
  Old-GT review tool added. Export bug that left `image_image_name` empty fixed.
