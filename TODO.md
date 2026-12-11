# TrainTracks priority list

Ordered by impact on scientific results first, then reproducibility.
Items in a tier are roughly ordered; tiers are not.

## Tier 1 - decide or fix before trusting any more batch results

- [x] **`filter_dense_blobs` is intentional and stays.** (Decided 2026-10-26.)
      Bins on x/y across all frames; any 5x5 px bin with >= 5 detections over
      the movie is cleared. Same paradigm used to generate the tracks that were
      hand-annotated into the GT. Already recorded in metadata as
      `bin_size` / `blob_filter`.
      Open question: raise the threshold of 5? GT track 1088 pauses 7 frames
      in one bin, so at 5 the pipeline cannot reproduce that track and it
      counts against recall. Add a one-line note on this in the methods.

- [x] **Unify the `turn_incoherence` definition.** (Code done 2026-11-19, cleanup
      Phase 3.3.) One implementation now: `src/TrainTracks/scoring.py` (pause-filtered
      mean |signed turn| between consecutive moving steps; the definition the 1.4 rad
      cutoff was calibrated on). `batch_pipeline.py`, `batch_rescore_tracks.py` and
      `track_flow_score.py` all import it; the pipeline's own all-steps scorer and the
      three copies of `write_clean_geff` are gone. Pinned by `tests/test_scoring.py`.
      Verified locally 2026-11-19: `pytest tests` 19 passed; `track_flow_score.py --gt`
      leaves all 11 GT tracks unflagged (max GT turn 0.69 rad vs cutoff 1.4); full
      `batch_rescore_tracks.py` on all 32 movies gives 41268 tracks / 9425 eligible /
      6895 flagged, identical to before the refactor, movie by movie.
      Existing `tracks_clean.geff` files already came from this definition, so they do
      not need regenerating.

- [x] **Fix track-ID handling.** (Done 2026-11-19, cleanup Phase 3.2.)
      `particle` is now sequential 1..N (ranked by `track_uid`) in newly generated
      tracks (`batch_pipeline.solution_to_track_df`); `track_uid` is the only key for
      joins. `straightness_review.py` now joins flow_scores.csv on `track_uid`
      (it used to join on the import-local int `particle`, which silently matched
      nothing). Cotracking tables (`particle_tracks.csv`, `episodes_*.csv`,
      `steps_*.csv`, `track_speed.csv`) carry `track_uid` next to `particle`.
      The 63-bit hash IDs (`canonical_track_id`) are removed. The track_vis* viewers
      that passed IDs through float64 are archived.
      Existing batch outputs keep their old IDs until the Phase 5 re-run; their
      `track_uid` is unchanged, so nothing downstream breaks.

## Tier 2 - method quality (affects accuracy, not correctness)

- [ ] **Two-scale flow cost for fast particles** (idea from the observer, 2026-12-09). Compute a second, coarse flow
      suited to 10 to 25 px steps (candidate settings in `scripts/flow_error_vs_manual.py`, round 2) and give every
      candidate edge `flow_offset = min(offset_slow, offset_fast + penalty)`, where `offset_*` is the distance from the
      target to the position predicted by that flow (`add_flow_dist_attr` in `tracking.py`; first order, so no ILP
      change is needed). The penalty or a gate (use the fast flow only where it reports large motion) limits extra
      false links. Why it matters: the clean tracks recover fast spots far less often than slow ones (1001, current
      setting: 0.20 for 0-5, 0.14 for 5-10, 0.06 for 10-20, 0.03 for over 20 px per frame), and the observer's
      cotracking result says lysosome-associated tracks are faster, so a speed bias in the clean set bears on that
      result. First test it offline: for annotated pairs with detections at both ends, rank the true target among the
      candidates under each cost (distance only, slow flow, fast flow, min of both) and report top-1 accuracy by speed
      (`link_ranking_vs_manual.py`, not written yet).

- [x] **Drop the top rows of every movie (imaging artifact).** DONE 2026-12-11 as `drop_top_rows` (default 1, the
      artifact is row y = 0; `--drop-top-rows N` to change, 0 = off), applied after detection and before the density
      filter; recorded in metadata.json and batch_summary.csv. Remaining: re-run the tuning movies with the new default
      (`TAG=top1`) and check that the benchmark numbers are unchanged. Original notes: add a `drop_top_rows` setting (use 3)
      that discards
      detections with y below N right after detection, before the density filter and the candidate graph; record it
      in `metadata.json` and state it in the methods. Do it once, in the frozen re-run after the full manual
      annotation is finished (it changes pipeline output), with the default off until then so current results stay
      reproducible. Evidence (2026-12-07, all 32 movies, see `docs/ground_truth.md`): the artifact is row y = 0
      (6059 of 6126 detections at y < 3); 1115 raw and 68 clean tracks consist only of border nodes and none
      cotracks; lysosome cotracking moves from 7.57% to 7.72% (sg100) and 0.89% to 0.92% (sg1035). The manual GT has
      no spots at y < 3, so recall is unchanged. Heavily affected movies: sg100_Well1_1003 (32% of detections),
      sg100_Well1_1004 (24%), sg100_Well7_1028 (15%). Still to check: whether the artifact affects the background
      subtraction, the contrast normalization before flow, and the flow near the top edge.

- [ ] **Review every filtering rule against the full manual GT, once all 32 movies are annotated** (decided
      2026-12-07; do not retune on movie 1 alone, and fix the train/test split by well first). Evidence so far is
      in `docs/ground_truth.md` (movie 1, exploratory). Rules to review:
      - LoG threshold (fixed 0.00017 here; the old GT used 0.00013 to 0.00021 per movie). 73% of manual spots had no
        detection within 10 px in movie 1; separate threshold, density filter and faintness with a local sweep.
      - Density filter (5 x 5 px bins, N = 5): removes 10.6% of manual spots in movie 1, almost all slow ones
        (45% of spots at 1 px per frame or less); N = 10 removes 4.2%, N = 20 none.
      - Minimum span 5 after fragmentation (25 of 100 pieces dropped) and the ILP link limits (30 px per frame, gap of
        2 frames; 1.2% of annotated steps exceed 30 px).
      - Turn cut (1.4 rad): flags 8.5% of manual tracks, all slow; calibrated on Kalman-smoothed tracks, so check
        whether it transfers to unsmoothed positions.
      - Top-rows drop (item above) and candidate-graph merging (6 spots in movie 1).
      - Moving rule: consider adding a straightness requirement (net displacement over path length of at least 0.7).
        In the sg1035 tuning movies 25 of 29 moving clean tracks that the annotation does not match are zigzag
        (median straightness 0.58, turn 1.23 rad), probably hopping links between stationary puncta in dense movies;
        see `docs/ground_truth.md` section 4e.
      Re-check each against recall stratified by speed, and re-run the cotracking headline numbers (rate and speed
      difference) under the chosen rules.

- [ ] **Detection-threshold sweep through the unchanged ILP, scored against the full manual GT** (planned
      2026-12-07, after all 32 movies are annotated). Motivation: movie 1 loses 73% of manual spots at detection
      (threshold 0.00017 plus density filter) while linking given a detection looks good (94% of pairs). Earlier
      single-movie sweeps (sg100_Well5_1018, `archive/legacy_single_movie/`, scored against the old 11-track GT)
      support that the ILP tolerates more detections: from threshold 0.00021 to 0.00015 detections rise from 2846 to
      10683 (3.8 times) while node recall stays at 0.74 to 0.80 and edge recall at 0.55 to 0.62; precision is not
      meaningful there. That GT only holds easily detected particles, so it cannot show whether lower thresholds
      recover missed ones; the manual GT can.
      Shortcut now that sg100_Well5_1018 is annotated: its LoG detections at 0.00015, 0.00017, 0.00019, 0.00021 and
      the Spotiflow detections already exist, so detection recall against the manual GT is known without re-running
      (see `docs/ground_truth.md`, section 4b). These saved detections are AFTER the density filter (the unfiltered
      ones were never saved; the filter removes 67% of detections overall), so the density filter's own share of the
      loss still needs a local run that saves unfiltered detections.
      - Sweep the LoG threshold below and above 0.00017 (include the old per-movie values 0.00013 to 0.00021 and a
        much lower end); run each with the density filter as is, and, as a second pass, with it relaxed.
      - Also test a per-movie adaptive threshold (for example scaled to the movie's noise, or set to hit a target
        detection count per frame). The raw detection count at 0.00017 spans 41 times across movies, the old
        hand-picked threshold correlates 0.95 with it, and sg1035 has about 3 times the detections of sg100 at the
        same threshold, so a fixed threshold may confound the condition comparison.
        Design notes (2026-12-08): scale the LoG threshold to a robust noise estimate (for example k times the MAD of
        the preprocessed frame or of its LoG response), with ONE k for every movie and condition, so only noise, not
        particle content, moves the threshold. Avoid target-count or percentile rules and skimage's `threshold_rel`:
        they depend on content and would hide real density differences between conditions. Estimate noise per frame
        to follow bleaching. Check the estimator against the old hand-picked per-movie thresholds, fit k on tuning
        movies, then validate on the held-out wells. First wait for `scripts/detection_recall_vs_manual.py` to show
        whether the threshold, the density filter, or faintness causes the missed spots.
        UPDATE 2026-12-09 (diagnostic on 5 tuning movies so far, see `detection_recall_vs_manual.py`): the recall
        versus threshold curves are nearly identical across movies, and the annotated spots are equally bright in all
        of them (preprocessed median 38 to 42 detected, 27 to 29 missed), while detections per frame at a fixed
        threshold vary about 6 times. So the variation between movies is in unannotated puncta and noise, not in the
        particles of interest. Scaling the threshold to noise could therefore RAISE it in noisy movies and lose
        annotated particles. Try first: one lower fixed threshold (about 0.00010 to 0.00013) with a milder density
        filter (N = 10 costs 1 to 4 points of recall there; N = 5 costs 5 to 18), and let the ILP, cleaning and the
        moving rule handle the extra detections. Test end to end before deciding.
      - Keep everything else frozen (ILP settings, cleaning rules) so only detection changes; then repeat the best
        settings with the reviewed rules from the item above.
      - Score each setting by detection recall, track recall and edge recall (raw and clean), and recall by speed;
        also record detections per frame, runtime and memory, since the candidate graph and the ILP scale with the
        number of detections.
      - Choose settings on one set of wells and report on the held-out wells.

- [ ] **Stop merging detections in the candidate graph.**
      Integer rounding + disk(5) dilation + connected-component labelling
      merges puncta within ~10 px and throws away sub-pixel positions.
      Build one node per blob at its float (y, x) and average flow in a disk
      around it directly. Re-run traccuracy vs GT before/after.
      File: `scripts/batch_pipeline.py:412-468`.

- [ ] **Drop the inert `node_selected_weight` parameter** (motile ignores the
      weight when `attribute=None`). Record instead the effective link radius
      `-edge_selected_constant / edge_selected_weight` so sweeps are readable.
      Note -84 and -96 are identical runs because the radius exceeds
      `max_edge_distance=30`.

- [ ] **Investigate why edge recall is 0.69 when the max_gap=2 ceiling is 0.95.**
      Only 8 of 157 GT links span > 2 frames, so most misses are detection
      drop-outs or the density filter, not gap closing. Check after Tier 1.

- [x] **Expand ground truth beyond 11 tracks / 1 movie.** (Done 2026-11-19, cleanup Phase 3.)
      `ground_truth/` now holds the validated tracks of all 32 movies (294 tracks, 4040
      detections; old pipeline + manual validation, positives only; see its README).
      `batch_traccuracy.py`, `batch_track_review.py` and `straightness_review.py` default
      to it (their old default pointed at `tracking_results/`, since renamed).
      `scripts/calibrate_cull_on_gt.py` checks the turn cutoff on every movie.
- [x] **Re-run `batch_traccuracy.py` on the CURRENT `tracks_clean.geff`.** (Done 2026-11-19.) The
      re-run gives the SAME pooled result as the stored 2026-09-30 one (clean: node recall
      0.484 = 1955/4040, edge recall 0.432 = 1618/3746, 2903 clean tracks; raw: 0.779 / 0.644,
      41268 tracks), so the 10-26 rebuild did not touch any GT track. The batch script used to
      treat every folder in the batch root as a movie (3 spurious errors); fixed.
- [ ] **Decide the cull cutoff before the Phase 5 re-run.** `calibrate_cull_on_gt.py` on all 32
      movies (2026-11-19): at 1.4, 5 of 294 GT tracks (1.7%) are flagged (turns 1.71, 1.53, 1.48,
      1.40, 1.40); 2 at 1.5, 1 at 1.57. The earlier single-movie check (max GT turn 0.69) was too
      optimistic. Only 478 of the 41268 tracks lie between 1.4 and 1.5 (801 up to 1.57), because
      the turn distribution is bimodal (6094 of the 6895 flagged tracks are above 1.57), so
      the cutoff choice matters little for the final track set. Keeping 1.4 is defensible if the
      methods state the 1.7% GT loss; 1.5 keeps 3 more GT tracks for 478 more clean tracks.
- [ ] **Understand the GT recall loss.** Pooled over 32 movies, node recall drops from 0.78 (raw) to
      0.48 (clean) but the turn flag only removes 5 of 294 GT tracks; 31470 of 41268 raw tracks
      (76%) have span < 5 and are dropped by `MIN_SPAN_KEEP`, so fragmentation into short
      tracklets is the likely driver (not verified: needs GT-node-to-track matching).

## Tier 3 - reproducibility and structure

- [x] **Delete the old `scripts/batch_pipeline.py`** (was a strict subset of the
      posthoc version, zero unique lines); `batch_pipeline_with_posthoc.py` was
      renamed to `batch_pipeline.py`. (Done 2026-11-19, cleanup Phase 1.)

- [ ] **Move shared code into `src/TrainTracks/`** and import it everywhere
      (3.1 done 2026-11-19: `ids.py` = track_uid/canonical-ID helpers, `tracks_io.py` =
      `geff_to_track_df`; callers updated; tests in `tests/`. Still to move: scorer,
      3.4a done + verified 2026-11-19: `detection.py` (identical blobs.csv on 1018);
      3.4b done + verified 2026-11-19: `flow.py` (flow_raw bit-identical on 1018);
      3.4c done + verified 2026-11-19: `tracking.py` (build_candidate_graph, edges, solve,
      metrics, solution_to_track_df, run_tracking; re-solve on 1018 gives the identical
      3205 tracks); check with `scripts/check_regression.py
      detection|flow|tracking <movie_dir>`. `preprocess_blob_det.py` and `optical_flow.py`
      archived. Remaining shared code is config/paths, not functions):
      `geff_to_track_df` (5 copies), `score_track`/`score_all` (2),
      `track_uid_for_group`/`canonical_track_id` (3), `build_candidate_graph`,
      `preprocess_stack`, `compute_optical_flow`, `track_df_to_nx`.
      This is what makes the Tier 1 turn-definition drift impossible to repeat.

- [ ] **Version-control the ground truth and run index.**
      `.gitignore` excludes `*.csv` and `metadata.json`.
      `git add -f sg100_Well5_1018_valid_tracks.csv tracking_runs/tracking_log.csv`
      and consider un-ignoring `metadata.json`.

- [ ] **Pin the environment.** Only funtracks is pinned; working versions are
      motile 1.0.1, geff 1.3.0, traccuracy 0.4.3, scikit-image 0.26, numpy 2.4,
      zarr 3.1.6, opencv 5.0. Commit a `conda env export --from-history` plus a
      lock file.

- [ ] **Replace hard-coded paths/run IDs with CLI args or one config file.**
      (3.5a done 2026-11-19: `TrainTracks.config` (raw_root/results_root via CLI, env or
      `TrainTracks.toml`); `batch_pipeline.py` uses it for default input/output and writes
      relative paths in metadata.json; consumers (`resolve_raw_zarr`, `batch_track_review`,
      `straightness_review`) read relative or old absolute paths; `track_flow_score.py` no
      longer hard-codes the repo path. Still open: `batch_root` positional defaults for the
      other batch scripts, legacy single-run viewers are archived.)
      Worst offenders: `candidate_graph.py`, `track_flow_score.py`,
      `preprocess_blob_det.py`, `optical_flow.py`, all `track_vis*.py`
      (`IMG_NUM = 9` selects the movie by glob order), `flow_vis.py`,
      `track_vis_extra.py` (stale `/Users/dankelpsch/` paths).

- [ ] **Profile and speed up the pipeline.** Profile of sg100_Well7_1026 (2026-11-19, 127 s total):
      load 0.8 s, detection 23 s, flow 47 s, candidate graph 54 s, edges 0 s, solve 0.5 s, scoring 0.4 s;
      peak memory 7.9 GB. The candidate graph was the only stage that scaled with blob count (a
      full-frame mask per blob region). Fixed in code 2026-11-19 (reads the region's own pixels;
      `tests/test_tracking_equivalence.py` compares with a copy of the old code, bit for bit). VERIFIED
      2026-11-19: 61 tests pass; `check_regression.py tracking` on 1018 identical; fresh 1026 run 83 s
      (was 127 s), all outputs identical to the archive. The remaining graph time (about 10 s, my
      estimate: dilating 33 full frames + labelling) is not worth chasing yet.
      Full fresh run 2026-11-19 (`--profile laptop`, 4 jobs x 2 threads): 32/32 ok in 18 min 27 s (was 98 min
      serial in September); per movie 126-161 s; peak memory 3.0-4.6 GB per job. Parallel test 2026-11-19 (3 small movies): `--jobs 1` vs `--jobs 3` outputs identical, also to the
      archive; 4 min 02 s vs 2 min 09 s. Peak memory is 3.3-3.5 GB per job at 2 threads vs 8.8-9.5 GB at 8
      (detection holds one frame's arrays per thread); auto sizing now models that, giving 4 jobs x 2
      threads on the 12-core/32 GB Mac. Flow (47-50 s) is single-threaded at any thread count: candidate
      for a per-frame-pair parallel flow later; detection takes 61 s at 2 threads.
- [ ] **Add `--jobs` (and `--skip-existing`/sharding) to the downstream batch scripts** (user request
      2026-11-20). `batch_lyso_interaction.py` DONE in code 2026-11-20 (`--jobs`, sharding, `--skip-existing`,
      `--batch-dir`). VERIFIED 2026-11-20: 4 movies with `--jobs 4` took 3 min 0 s (about 10.5 min of work done in
      parallel; user CPU 10 min 28 s), outputs byte-identical to the serial run (`cmp`).
      `batch_puncta_colocalization.py` and `batch_cotracking.py` (also parallel over its permutations) are
      deferred: the user decided on 2026-11-20 that they are fine as they are for now. Use `TrainTracks.parallel.run_jobs` + `TrainTracks.resources` like `batch_pipeline.py`;
      verify `--jobs 1` vs `--jobs N` give identical per-movie outputs; SLURM-array friendly.
- [ ] **Add one end-to-end smoke test** on a small synthetic movie with known
      tracks (detect -> flow -> solve -> score -> clean -> traccuracy).
      Would have caught every Tier 1 item.

## Batch state notes (2026-10-26)

- All 32 `tracks_clean.geff` in `tracking_batch_TrainTracks` were rewritten
  10:52-10:54 by `batch_rescore_tracks.py --write-clean` -> filters in effect
  are span >= 5 and scorer (pause-filtered) turn >= 1.4. Consistent across
  the batch.
- [ ] `batch_rescore_tracks.py --write-clean` should update `metadata.json`
      (`posthoc_results`, `output_clean_geff`) so `batch_traccuracy.py` and
      `batch_track_review.py` stop reading the stale Sep 30 counts/paths.
- [ ] Join `tracks_organelle.csv` <-> `flow_scores.csv` on `track_uid` only;
      `particle` is renumbered by funtracks on every import.
- Known / handled downstream (no action): `*_label_persistence` is
  meaningless (per-frame relabelling); `<org>_label` / `centroid_dist` come
  from nearest centroid, not the object the point is inside.
- `NEAR_EDGE_DIST_PX` changed 3 -> 9 between the 13:00 and 15:56 runs; the
  root-level organelle CSVs/params are overwritten by the later run.

## Tier 4 - cleanup

- [ ] `tracking.build_candidate_graph` calls `skimage.morphology.binary_dilation`, deprecated in
      scikit-image 0.26 and removed in 0.28 (FutureWarning seen 2026-11-19). `disk` is
      symmetric, so `skimage.morphology.dilation` should be equivalent; swap it and confirm
      with `check_regression.py tracking`. Until then scikit-image is capped below 0.28 in `pyproject.toml`.
- [ ] `batch_lyso_interaction.py` calls `skimage.morphology.remove_small_objects(min_size=...)`, deprecated in
      scikit-image 0.26 (FutureWarning seen 2026-11-19; removal in 2.0 or later). The replacement
      `max_size` removes objects smaller than OR EQUAL to its value, so a plain rename would change results:
      use `max_size = min_size - 1`. scikit-image is capped below 0.28 in `pyproject.toml` until this is swapped and re-verified.
- [ ] `compute_optical_flow` hard-codes channel 0; use `blob_channel`.
- [ ] Legacy `flow.zarr/flow_raw` is (T, ...) with a zero last frame; new
      pipeline writes (T-1, ...). Regenerate the legacy one or note it.
- [ ] `batch_rescore_tracks.py` takes `min_span_keep` from the scorer module
      while `batch_track_review.py` reads it from metadata; use metadata.
- [x] (test_napari.py deleted 2026-11-19) Remaining: remove dead `assign_canonical_track_ids`
      in `batch_track_review.py` and dead `track_df_to_nx` in
      `track_vis_thresholds.py`.
- [ ] Fix stale labels: `traccuracy_runs_EdgeConstantSweep.py` keys say `pen*`
      for an edge-constant sweep; `sweep_edge_constant.py:22` comment.
- [ ] Fill in `README.md` / `scripts/README.md` with the actual run order:
      import_export -> preprocess_blob_det -> optical_flow -> candidate_graph
      (or batch_pipeline) -> track_flow_score -> batch_traccuracy ->
      batch_lyso_interaction.
