# scripts/

Command-line entry points. The processing steps themselves live in `../src/TrainTracks/`; see the root
`README.md` for the run order, what each step writes and the settings used.

| Script | Purpose |
|---|---|
| `import_export.py` | convert `.nd2` movies to `.zarr` (next to the `.nd2`) |
| `batch_pipeline.py` | detect, flow, track, score, clean, for all movies; `--jobs`, `--profile`, `--movie`, `--skip-existing`, `--summarize-only`, SLURM sharding |
| `batch_traccuracy.py` | recall of raw and clean tracks against `../ground_truth/` |
| `batch_lyso_interaction.py` | lysosome / mitochondria segmentation and per-track contact features (`--jobs`, `--skip-existing`) |
| `batch_puncta_colocalization.py` | box-based puncta-organelle correlation per detection |
| `batch_rescore_tracks.py` | re-score existing tracks with the current scorer (add `--write-clean` to rebuild `tracks_clean.geff`; it rewrites `flow_scores.csv`) |
| `track_flow_score.py` | single-run scorer plus `--gt` calibration on one movie |
| `calibrate_cull_on_gt.py` | check the cull cutoff against the validated tracks of all movies |
| `check_regression.py` | re-run one stage (detection, flow, tracking) and compare with stored output |
| `compare_runs.py` | compare two complete runs movie by movie (blobs, flow, tracks, scores) |
| `batch_track_review.py`, `review_lyso_interaction.py`, `straightness_review.py` | napari review tools |
| `review_gt_discrepancies.py` | napari: step through tracks missing from the manual annotation, raw vs preprocessed, and record a verdict per track (`--source old_gt` for old-GT tracks, `--source clean` for pipeline clean tracks, `--moving-only` to restrict to tracks satisfying the moving rule, `--sample N` for a random subset) |
| `gt_progress.py` | progress and quality summary of the full manual GT (movies done, tracks, flags); paste the table into `docs/ground_truth.md` |
| `detection_recall_vs_manual.py` | re-run LoG at several thresholds with and without the density filter and report recall against the manual GT; tuning-well movies only unless `--include-held-out` |
| `flow_error_vs_manual.py` | recompute the optical flow with several Farneback settings and report how well it predicts the annotated next position, by true step size, against no-motion and constant-velocity baselines; tuning-well movies only unless `--include-held-out` |
| `run_detection_setting.sh` | run `batch_pipeline.py` with a LoG threshold and density-filter N for the given movies: results to `$DS/results_t<thr>_n<N>`, a new log per run in `$DS/benchmark_logs/`, kept awake with `caffeinate`; needs `$DS` and at least one movie |
| `old_kalman_pipeline.py` | `extract-params`: per-movie parameters of the old Kalman pipeline from the old validated CSVs (writes `ground_truth/old_pipeline_params.csv`); `run`: re-run that pipeline (from `Kalman_tracker_20250716.ipynb`) per movie and compare with the old validated tracks (arms B and C); `link-from-blobs`: Kalman linking on the detections (`blobs.csv`) of another run, with the pipeline's cleaning or the notebook's filters (arm F) |
| `benchmark_traccuracy.py` | score every benchmark arm (B, C, D, E, F, F-old; `--arm NAME=KIND:FOLDER` for others, KIND geff, csv, valid or trackmate) against the manual GT with traccuracy, per movie and pooled with a bootstrap over movies, for all predicted tracks and for moving tracks only; `--split tuning` or `--split heldout` (the latter needs `--frozen-settings FILE`, copied into the output folder and hashed into every row) |
| `review_pipeline_tracks.py` | napari: look at the pipeline's clean tracks. `tracks` mode shows a random sample from four classes (moving, moving with pauses, short-range, stationary) in random order with the class hidden, and records a verdict per track (good / real but track errors / not a particle / unsure); `missed` mode lists the annotated tracks the pipeline does not follow, with the likely reason (not detected, tracked then removed by cleaning, detected but broken or mislinked); `--summarize` pools the saved verdicts per class |
| `export_track_classes.py` | one table (`<results>/track_classes.csv`) with each clean track's extent, node count and moving steps and a pass/fail column per filter rule (primary, strict, extent 45, moving 30), to apply the same filters in R or notebooks by joining on movie and `track_uid` |

Cotracking scripts are in `../cotracking/`. Retired scripts are in `../archive/`.
