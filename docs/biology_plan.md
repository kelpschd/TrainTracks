# Biology analysis plan: lysosome cotracking of TDP-43 particles (sg100 against sg1035)

Written 2026-12-14, before any cotracking has been run on the frozen pipeline's tracks. Anything that changes after the first
run goes in the "Changes after the first run" section at the end, with the reason.

## Question and data

Do TDP-43 particles cotrack with lysosomes, is this reduced in the BORC1 knockdown (sg1035) compared with the reference
(sg100), and do particles move faster while cotracking? All 32 movies (wells 1 to 8, four movies per well pair) are analysed.
Tracks come from the frozen pipeline (`ground_truth/frozen_settings_2026-12-11.json`, results folder
`results_t00013_n10_e48_fw9b2l6ns_top1`), not the old pipeline, so earlier numbers (7.6% against 0.9%) are not carried over.

## Which tracks (the denominator)

The visual review of the pipeline's clean tracks (`docs/ground_truth.md`, section 4w; 28 movies, blind, one observer) found:
stationary tracks are mostly real, short-range tracks are about half noise, and tracks that satisfy the 30 px moving rule are
good in sg100 (84% real) but half noise in sg1035 (49%). A stricter filter fixes this:

| Rule (clean tracks) | sg100 tracks / noise | sg1035 tracks / noise |
|---|---|---|
| **Primary: extent at least 45 px, at least 10 nodes, at least 3 moving steps** | 278 / 4% (98 reviewed) | 103 / 10% (census: all reviewed) |
| Stricter: extent at least 60 px, at least 10 nodes, at least 3 moving steps | 199 / 2% (81 reviewed) | 60 / 2% (census) |

The primary rule was chosen so that noise is at most 10% in each condition. It was chosen after looking at the reviewed
tracks, so the noise rates above are in-sample; the sg1035 figures are a census of the population that passes the rule, so
they carry no sampling error beyond the single observer's judgement.

Analysis variants, each in its own output folder (the filters change every denominator):

1. **Primary** `--min-extent 45 --min-nodes 10 --min-moving-steps 3`.
2. **Stricter** `--min-extent 60 --min-nodes 10 --min-moving-steps 3`.
3. **Extent only** `--min-extent 45 --min-moving-steps 3` (no node minimum; 18% noise in sg1035; shown to demonstrate that
   the conclusion does not depend on the node minimum, not as an alternative primary).
4. **Curated** the primary rule plus `--keep-verdicts good,real_only_after_preprocessing --review-dir <manual GT folder>`:
   only tracks labelled good in the visual review (complete for sg1035; for sg100 only the reviewed share unless the remaining
   tracks are reviewed first).
5. **All clean tracks** (no filter), reported to show what the filter changes.

## Cotracking definition (unchanged from before)

Proximity and persistence only: at least 3 contact frames with the same lysosome track, centroids within the contact distance
(**1 µm = 9.23 px**, set with `--contact-um`; the first run used 10 px = 1.08 µm), a one-frame gap bridged
only where the organelle track is unobserved; never defined by velocity. Organelle segmentation and tracking are the
notebook's, unchanged. 200 shifted-null permutations per movie (shift 40 to 120 px).

Choice of contact distance against object sizes (measured 2026-12-14): puncta are LoG blobs with sigma 1 to 3 px, radius 0.15 to
0.46 µm (diameter 0.3 to 0.9 µm). Detections inside a lysosome mask lie a median 0.27 µm from its centroid (90th percentile
0.76 µm, 95th 1.1 µm, 99th 1.9 µm), and within 2 px (0.22 µm) of the mask edge, so typical lysosomes have a radius of about
0.3 to 0.8 µm. A particle touching a lysosome therefore has a centroid distance of about the sum of the radii, 0.4 to 1.2 µm,
plus a few tenths of a µm of tracking error. 1 µm contains 94% of the centroid distances of in-mask detections, so it is
at the upper end of "touching", not restrictive for overlap, but it excludes loose proximity (1 to 2 µm) and the periphery of
the few large lysosomes. In the single-movie prototype sweep (sg100_Well5_1018, `cotracking_1018_prototype.ipynb`, 5 to 6
episodes) the observed episodes were 3, 6, 5, 6, 6, 6 at 5, 8, 10, 15, 20, 30 px while the null grew 0.08, 0.12, 0.16, 0.44,
0.58, 1.36: all episodes are found by about 8 px and specificity falls beyond about 10 px, i.e. 1 µm sits at the knee. Treated as
an a-priori choice, with a pre-specified sensitivity analysis at 0.5, 1.5 and 2 µm (contact) and 1 and 2 µm (near band): the
biology is called robust only if the sg100-against-sg1035 difference and its agreement between M and P16 hold across those
distances, and the enrichment over the null is reported against distance.

## Outcomes and tests

- **Primary outcome:** per well, the fraction of analysed particle tracks with at least one lysosome cotracking episode
  (variant 1). Test: sg100 wells (1, 3, 5, 7) against sg1035 wells (2, 4, 6, 8), two-sided exact permutation over the 70
  assignments of 4 wells out of 8 (the smallest attainable two-sided p is 0.029). Report the difference in well-level
  fractions, the pooled counts of tracks and episodes per condition, and the observed-against-null enrichment in each
  condition from `enrichment.csv`.
- **Secondary outcome:** speed of particles during cotracking against tracks that never cotrack, with the length and movie
  matching used before (`speed_cotracking_vs_never.csv`, `paired_summary.csv`).
- **Mitochondria:** reported as the specificity control, same definitions.
- **Robustness:** variants 2 to 5 for the primary outcome. The conclusion is called robust only if the direction and rough size
  of the primary outcome hold in variants 1, 2 and 4.

## Validation on the manual annotation (added 2026-12-14, before any cotracking was run)

The identical analysis is run on the hand-annotated tracks of the 16 annotated movies (two movies per well, so the well-level
permutation, 4 sg100 wells against 4 sg1035 wells, still applies), with the same filter as the primary analysis (extent at
least 45 px, at least 10 nodes, at least 3 moving steps; 279 sg100 and 92 sg1035 tracks pass). Three analyses, all with the
same code, lysosome tracks and cotracking definition:

- **M**: manual tracks, 16 annotated movies (`--manual-tracks-dir`).
- **P16**: the pipeline's tracks, the same 16 movies (restricted with `--movie`).
- **P32**: the pipeline's tracks, all 32 movies (the primary analysis above).

Agreement is judged on the primary outcome (per-well fraction of tracks with a lysosome cotracking episode, sg100 minus
sg1035) with these criteria, fixed in advance: the pipeline is taken to reproduce the biology if M and P16 give the same sign
of the difference, and the P16 difference lies within a factor of two of the M difference or inside the M interval over wells;
the two permutation p-values are reported next to each other. Disagreement is reported as such and traced (the secondary check
below), not corrected by changing the filter. P16 against P32 shows how much the choice of 16 movies matters.

Secondary check, after the first results: for manual tracks followed by a pipeline track (at least half of the spots within 10
px of one pipeline track), the share of tracks on which both agree on whether a lysosome cotracking episode occurs.

Caveat resolved (observer, 2026-12-14): the lysosome channel was never looked at while annotating, so the manual tracks cannot
be biased towards lysosome-associated particles and M is an unbiased reference for the cotracking outcome.

## Lysosome-mask interaction: velocity by lysosome state (added 2026-12-14, before it has been re-run)

Earlier result (old pipeline's clean tracks, `analysis/analysis_20261026.qmd`): speed is higher when a particle is near a
lysosome (outside the mask, edge distance up to 10 px) and lower inside a lysosome mask; tracks that are partly inside a mask are
faster than tracks never inside, and tracks always inside (95% of frames or more) are slower. It has to be re-run on the
frozen pipeline's tracks and should be treated as open until the following controls are in, because the cotracking speed
difference turned out to be a track-mix effect (the earlier "cotracking is faster" came from comparing mostly slow,
short-range tracks with long-range movers).

Why the track classes need care: a track can only be "partial" (some frames inside, some outside) if it is long enough and
moves enough to cross a mask boundary, so partial tracks are enriched in long-range movers by construction; tracks that are always
inside are the ones that stay put or move with a lysosome. Those bins will differ in speed for composition reasons alone.

Design, fixed before running:

1. **Population:** the primary filter (`track_classes.csv`, `passes_primary`), with the unfiltered and `passes_moving30`
   populations as sensitivity.
2. **Primary comparison is within the same track:** for partial tracks, speed in the inside runs against the outside runs
   (the run-based paired analysis already in the analysis document, first step of each run dropped), and Near against Far.
   Between-class bins (never, partial, always inside) are shown only next to the extent and duration of each class and with an
   extent-matched comparison.
3. **Geometric control:** a step that stays inside a small mask is limited by the mask size, so inside speeds are lower even for a
   particle that ignores the lysosome. Repeat the inside-against-outside comparison with the lysosome masks moved by random
   offsets (40 to 120 px, as in the cotracking null); the real ratio must differ from the shifted-mask ratio to count. This
   control is not yet implemented.
4. **Mask-based calls:** state definitions are those of `batch_lyso_interaction.py` (inside the mask; near = outside within
   10 px of the edge; far otherwise); the PCC-based call (`batch_puncta_colocalization.py`) is a secondary readout.
5. **Reporting:** per condition and per well, with the number of tracks and runs behind each estimate. In sg1035 these are
   few after the filter, so intervals are wide.

```
python scripts/export_track_classes.py "$R"                                         # writes $R/track_classes.csv
python scripts/batch_lyso_interaction.py "$R" --raw-root "$DS/raw_data" --jobs 2   # organelle_interaction_*.csv in $R
python scripts/batch_puncta_colocalization.py "$R" --raw-root "$DS/raw_data"       # organelle_coloc_*.csv in $R
```

## Known limits that must be stated with the result

- The pipeline recovers only about a third of annotated particles, and under-recovers the fastest ones (followed 11 to 23% of
  the time above 10 px per frame, against about 43% at 3 to 10 px). The node minimum excludes short-lived tracks, which are
  biased towards the fastest particles. The speed comparison is therefore among tracks of at least 10 frames and 45 px extent.
- Track quality differs between conditions (noise 4% and 10% under the primary rule; far more under the 30 px rule). A
  bound: if noise tracks never cotrack, correcting each condition for its noise share changes a ratio by a few percent.
  Track errors (swaps onto neighbours) cannot be bounded this way; variant 4 removes tracks labelled with errors.
- Few tracks pass the filter in sg1035 (103 across 16 movies; 35 to 47 per well in extent-only form), so the knockdown
  condition rests on few events. The share of clean tracks passing the extent filter is 10.6% in sg100 and 3.0% in sg1035;
  this could be biology (less long-range transport) or the denser detections of the sg1035 movies, and is not interpreted here.
- Single observer for the review, not independent of the author's choice of filter.

## Commands

```
export DS=...   # experiment folder
R="$DS/results_t00013_n10_e48_fw9b2l6ns_top1"
python cotracking/batch_cotracking.py "$R" --raw-root "$DS/raw_data" \
   --min-extent 45 --min-nodes 10 --min-moving-steps 3 --out "$R/cotracking_primary"
python cotracking/summarize_cotracking_velocity.py "$R/cotracking_primary"
# variants: change the filters and --out (cotracking_strict, cotracking_extentonly, cotracking_curated, cotracking_all)

# validation: the same analysis on the 16 annotated movies, pipeline tracks (P16) and manual tracks (M)
GT="$DS/20261207_FullManualGT"
MV=$(ls "$GT"/sg*_Well*_*.csv | xargs -n1 basename | sed -e 's/\.csv$//' -e 's/^/--movie /' | tr '\n' ' ')
python cotracking/batch_cotracking.py "$R" --raw-root "$DS/raw_data" $MV \
   --min-extent 45 --min-nodes 10 --min-moving-steps 3 --out "$R/cotracking_primary_16movies"
python cotracking/batch_cotracking.py "$R" --raw-root "$DS/raw_data" --manual-tracks-dir "$GT" \
   --min-extent 45 --min-nodes 10 --min-moving-steps 3 --out "$R/cotracking_manual"
python cotracking/summarize_cotracking_velocity.py "$R/cotracking_primary_16movies"
python cotracking/summarize_cotracking_velocity.py "$R/cotracking_manual"
```

Organelle tracks are cached per output folder (`tracks_lysosome.csv`, `tracks_mitochondria.csv`); copy them from the first
variant's movie folders into the others (or from the old cotracking folder) to avoid repeating the segmentation.

## Results of the first run (2026-12-14; primary filter, variant 1 only; variants 2 to 5 not yet run)

Primary outcome, per-well fraction of tracks with at least one lysosome cotracking episode (exact two-sided permutation, 4
sg100 wells against 4 sg1035 wells, 70 assignments; 0.029 is the smallest p attainable):

| Analysis | sg100 wells (1, 3, 5, 7) | sg1035 wells (2, 4, 6, 8) | Mean well fraction | Pooled | p |
|---|---|---|---|---|---|
| P32 pipeline, 32 movies | 0.32, 0.30, 0.22, 0.44 | 0.00, 0.03, 0.03, 0.10 | 0.320 against 0.041 | 78/278 against 4/103 | 0.029 |
| P16 pipeline, 16 movies | 0.24, 0.30, 0.18, 0.38 | 0.00, 0.00, 0.06, 0.12 | 0.275 against 0.047 | 36/151 against 3/58 | 0.029 |
| M manual, 16 movies | 0.29, 0.32, 0.21, 0.37 | 0.00, 0.00, 0.04, 0.12 | 0.299 against 0.040 | 81/279 against 4/92 | 0.029 |

Every sg100 well is above every sg1035 well in all three analyses. Agreement criterion (M and P16 same sign, P16 difference
within a factor of two of M's): met (difference 0.228 against 0.259; ratio of conditions 5.9 against 7.5).

- Specificity control, mitochondria: no difference between conditions in any analysis (well-level p = 0.71, 1.00, 0.94;
  P32 mean well fractions 0.049 against 0.043).
- Observed against shifted null, lysosome: 40 to 190 times in every group, p at the permutation floor (0.005). In sg1035 the
  chance expectation per track is also lower (null 0.24 episodes over 103 tracks against 1.86 over 278 in sg100), so part of the
  difference may be fewer lysosomes nearby; the enrichment over null is about 43 times in sg100 and 17 times in sg1035 (P32,
  tracks with an episode), based on 4 events in sg1035.
- Track-level agreement (secondary check): of 371 manual tracks passing the filter, 109 are followed by a pipeline track
  (29%). On these, the lysosome cotracking call agrees on 107 (98%, Cohen kappa 0.95): both cotrack 26, manual only 2, pipeline
  only 0, neither 81. Mitochondria: 107 of 109 agree (kappa 0.74, small numbers). The pipeline therefore does not create false
  cotracking calls on tracks it follows. Pipeline and manual rates also agree at the group level (sg100 0.24 against 0.29,
  sg1035 0.05 against 0.04), so the followed subsample is representative for this outcome.
- Speed of cotracking against never-cotracking tracks, lysosome (mean px per frame, cluster bootstrap over movies): P32 difference
  0.00 (-0.48 to 0.46); P16 0.05 (-0.80 to 0.48); M 0.74 (-0.27 to 1.75). Within-track speed during minus outside episodes: P32
  0.96 (-0.14 to 1.94), P16 1.18 (-0.72 to 2.78), M -0.56 (-1.82 to 0.68). Not supported: no consistent speed difference
  under this filter. Mean speed of the pipeline tracks (about 7.5) is lower than that of the manual tracks (about 9.4 to
  10.1), as expected from the under-recovery of fast particles.
- Mitochondria speed, cotracking minus never: P32 1.04 (0.03 to 2.03), M 0.91 (-0.87 to 2.09); few episodes.

Speed in more detail (lysosome, per-track mean speed in px per frame; from `track_speed.csv`):

| | Never / cotracking, all tracks | sg100 only | Adjusted for track length and movie | 90th percentile never / cotracking | Tracks above 10 px per frame, never / cotracking |
|---|---|---|---|---|---|
| P32 | 7.46 / 7.46 | 7.91 / 7.63 | -0.33 (-0.92 to 0.20) | 10.8 / 10.6 | 16% / 13% |
| P16 | 7.50 / 7.55 | 7.82 / 7.85 | +0.09 (-0.56 to 0.55) | 10.7 / 10.7 | 14% / 18% |
| M manual | 9.39 / 10.13 | 9.79 / 10.35 | +0.80 (-0.21 to 1.80) | 14.4 / 16.0 | 39% / 44% |

Pooling conditions is confounded (sg1035 tracks are slower, 6.6 against 7.9, and almost none cotrack), so the sg100-only column
is the cleaner comparison: no difference in the pipeline tracks, +0.56 in the manual tracks. The pipeline tracks hardly contain
speeds above about 11 px per frame (16% above 10, against 39% in the manual tracks), which is where the manual data show
cotracking tracks to be faster (75th percentile 12.8 against 11.7, 90th 16.0 against 14.4). Within-track speed during against
outside episodes is higher in the pipeline tracks (8.25 against 7.08 over 72 tracks) and level in the manual tracks (10.01
against 10.27 over 78). Reading: the speed effect is not robust, and the pipeline cannot test it where it would show, because it
under-recovers fast tracks. The earlier effect (1.2 to 1.4 px per frame, old pipeline) used a track set that included many slow
and short-range tracks; cotracking selects for moving particles, so part of it may have been composition. To be tested by
running the looser variants (moving rule at 30 px, all clean tracks) and seeing whether the speed difference returns as slow
tracks come back in.

## Changes after the first run

- 2026-12-14: the contact distance (first run: 10 px = 1.08 µm) and the "near a lysosome" distance (10 px in the analysis
  document, 9 px in `batch_lyso_interaction.py`) are now defined in µm (1 µm = 9.23 px; `TrainTracks.units`), for unit-independence and
  to remove the 9 against 10 px mismatch. The first-run results above used 10 px; the analyses are to be re-run at 1 µm and the
  two compared, together with the distance sweep in the contact-distance section. The first-run numbers stay in this file.
