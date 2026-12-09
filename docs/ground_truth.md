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
