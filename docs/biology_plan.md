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

Proximity and persistence only: at least 3 contact frames with the same lysosome track, within 10 px, a one-frame gap bridged
only where the organelle track is unobserved; never defined by velocity. Organelle segmentation and tracking are the
notebook's, unchanged. 200 shifted-null permutations per movie (shift 40 to 120 px).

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

Caveat to state: the annotator's view during annotation (whether the lysosome channel was visible) determines whether the
manual tracks could be biased towards lysosome-associated particles. To be confirmed by the observer before M is interpreted.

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

## Changes after the first run

(none yet)
