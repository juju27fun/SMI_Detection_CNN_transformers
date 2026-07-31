# P1 Complete Detection Study Report

**Working title:** Compact CNN and transformer backbones for one-dimensional
particle-event detection

**Status:** complete writing and evidence map; final P1 row is contextual, not
three-seed strict-FPR eligible

**Paper-facing correction:** 2026-07-13

**Registered dataset:**
`particles2snr-f-dual-clean-c1-yolo-4class@v1`

> **Claim boundary.** P1 implemented a broad detector zoo, but the final
> P1/P2/MOMENT study retains only Swin1D+YOLO on the canonical dual-clean data.
> That row is useful as a compact systems reference. It is not an eligible
> strict-FPR result because seed 7 has no feasible calibration threshold at the
> primary FPR target. Historical zoo and decimation results use different data,
> preprocessing, seed coverage, or operating-point rules and must not be merged
> into the final ranking.

The wider systems interpretation is maintained in
[`PARTICLE_DETECTION_PIPELINE_COMPARISON.md`](../../docs/manuscript/PARTICLE_DETECTION_PIPELINE_COMPARISON.md).
The source-data contract is maintained by
[`DATASET_CARD_DUAL_CLEAN_C1.md`](../../particles2SNR-pipeline/DATASET_CARD_DUAL_CLEAN_C1.md),
and the teaching companion is the
[`architecture guide`](../../docs/architecture/detection-classification-architectures.md).
The complete editorial hierarchy is in the
[`manuscript study map`](../../docs/manuscript/README.md).
The machine-readable source for this report is
[`p1_p2_moment_manuscript_assets_corrected_20260713`](../../artifacts/SMI_Detection_CNN_transformers/research/p1_p2_moment_manuscript_assets_corrected_20260713/run.json).
A later controlled follow-up specifically reconciles the historical Wave 8
results with the calibration warning; see the
[`Particle2SNR Wave8-like final report`](../../artifacts/SMI_Detection_CNN_transformers/research/particles2snr_wave8like_20260716/final_report/PARTICLES2SNR_WAVE8LIKE_FINAL_REPORT.md).

---

## How to Use This Report

Use Sections 1-8 to understand what P1 tested and what the final evidence
supports. Use Sections 9-11 for paper drafting and oral defense. The report
separates three evidence levels:

1. **Implemented capability:** code paths that exist and are tested.
2. **Historical exploration:** useful development evidence that is not directly
   paper-comparable.
3. **Final comparison evidence:** canonical data, three seeds, calibration-only
   threshold selection, held-out metrics, and common A30 latency.

This distinction is essential. A checkpoint or leaderboard entry is not
automatically a publication-quality comparison.

## 1. Place of P1 in the Wider Study

P1 began with the question of whether compact transformer backbones offer an
advantage over convolutional networks for one-dimensional particle detection,
especially when an embedded deployment budget matters. It supplied:

- the shared supervised detection implementation;
- CNN, transformer, and modern-convolution backbone families;
- YOLO-1D, FCOS-1D, and DETR-1D head implementations;
- data integrity and decimation audits;
- the Swin1D+YOLO compact reference used in the final cross-project study;
- the detector shell into which MOMENT was later transferred.

P2 asks a different question: how far a TCN-FPN-FCOS pipeline can be pushed
through representation and objective design. MOMENT transfer asks whether a
large pretrained representation can move the quality frontier. The final study
therefore compares implemented pipelines, not architecture families under
matched causal controls.

## 2. Detection Task and Dataset

Each input is a one-dimensional signal. The detector predicts zero or more
intervals, an event confidence, and a particle class. The physical classes are
2 um, 4 um, and 10 um. Background traces contain no positive interval; any
retained prediction on such a trace is a sample-level false positive.

The final cross-project evidence uses the registered 2,888-signal dual-clean
dataset with 1,848 train, 462 validation, and 578 test rows. A semantic audit
matched 2,888/2,888 P1 and corrected P2 labels and signals. Earlier datasets,
including historical single-segment and long-sequence variants, remain useful
for development history but are not sources for the final P1/P2 ranking.

### Pedagogical note: why calibration is separate from test

A detector emits continuous scores, so deployment requires a score threshold.
P1 selects that threshold on calibration backgrounds under a target FPR. The
threshold is then frozen before test quality and test FPR are measured. A test
point above the target is not retuned away. If no tested threshold satisfies
calibration, the seed is infeasible even when the average test FPR across seeds
looks acceptable.

## 3. Implemented Model Space

The current detector factory supports the following backbone families:

| Family | Examples | Intended comparison role |
|---|---|---|
| Classical/compact CNN | FCN1D, ResNet1D, Inception1D, TCN1D, Conv1D-GAP | Locality, receptive field, and efficiency baselines |
| Modern hierarchical CNN | ConvNeXt1D | CNN with transformer-inspired hierarchy and normalization |
| From-scratch transformer | Swin1D, PatchTST | Windowed/hierarchical or patch-token sequence modeling |
| Pretrained transformer | pretrained PatchTST, MOMENT | Representation-transfer experiments |

The factory also supports three heads:

| Head | Mechanism | Status in final comparison |
|---|---|---|
| YOLO-1D | Single-scale objectness, class, center offset, and width; NMS after decoding | Used by P1 Swin and MOMENT transfer |
| FCOS-1D | Multi-scale class, interval distances, and centerness, optionally with FPN | Used by P2, not a controlled P1 head ablation |
| DETR-1D | Query-based set prediction with Hungarian matching | Implemented, but not final paper evidence |

Implementation breadth should not be confused with completed experimental
coverage. The final comparison does not contain a balanced matrix crossing all
backbones, heads, parameter budgets, and pretraining modes.

## 4. Final P1 Architecture

![Compared architectures](../../artifacts/SMI_Detection_CNN_transformers/research/p1_p2_moment_manuscript_assets_corrected_20260713/schemas/schema_03_architectures.png)

**Figure 1.** Architecture context for the final detector comparison. The P1
lane is raw signal -> hierarchical Swin1D backbone -> single-scale YOLO-1D head
-> thresholding and NMS. P2 and MOMENT are shown to make the confounds visible.

The retained P1 backbone is a one-dimensional adaptation of Swin Transformer:

- a stride-4 convolution embeds raw samples as tokens;
- three stages contain two Swin blocks each;
- attention is local within 16-token windows;
- alternate blocks shift windows by half a window to exchange information
  across boundaries;
- relative-position bias, LayerScale, and stochastic depth regularize the
  residual attention and MLP branches;
- patch merging produces strides 8, 16, and 32;
- the YOLO head consumes only the coarsest stride-32 level.

At each coarse cell, YOLO-1D predicts objectness, three known-class logits, a
within-cell center offset, and log width. This is a compact single-scale design.
It is faster than the multi-scale P2 head, but it may be less effective for
events whose scales or classes require finer-resolution evidence.

### Pedagogical note: local attention is still a transformer

Swin does not apply global quadratic attention over all 16,384 samples. It
attends inside fixed windows, then shifts those windows in alternating blocks.
This makes cost approximately linear in sequence length for fixed window size
while still allowing information to cross window boundaries through depth.

## 5. Experimental History and Maturity

### 5.1 Backbone zoo

Historical P1 runs explored FCN1D, ResNet1D, Inception1D, TCN1D, Conv1D-GAP,
ConvNeXt1D, Swin1D, and PatchTST with YOLO-style detection. Some historical
leaderboards contain strong values, but they are not reused as final evidence
because they can differ in labels, background policy, seed count, dataset
version, or threshold selection.

### 5.2 Long-sequence and decimation study

P1 also studied native length 65,536 and decimation factors 1, 2, 4, 8, and 16.
This work produced an important negative methodological result: early long
sequences had unrealistic joins, and early D>1 preprocessing could apply a
global FFT filter across concatenated source segments. Wave 4 added smoothed
joins; Wave 5 required source-segment chunked decimation; Wave 6 added a strict
pretraining data gate.

The full historical decimation matrix remains incomplete or mixed in maturity:
some families have three seeds, others one; Wave 8 is largely one-seed; and
legacy D>1 runs without `decim_segment_length=16384` are excluded. These runs
can motivate a future dedicated decimation paper, but they do not establish a
final CNN-versus-transformer ranking here.

### 5.3 Pretrained direct transfer

Pretrained PatchTST and MOMENT adapters were implemented after the original
zoo. Frozen MOMENT completed three seeds but failed per-seed calibration
readiness. Full MOMENT fine-tuning became eligible and is analyzed in the wider
report. These are transfer experiments inside the P1 detector framework, not
evidence that the original P1 backbone search favored transformers.

### 5.4 Controlled Wave 8-like follow-up

The strong archived Wave 8 detector and the weak or calibration-infeasible
final P1 rows answer different questions. A prospective follow-up rebuilt the
Wave 8 long-sequence exposure on audited dual-clean labels with the matched
historical TCN1D-YOLO decimation-8 configuration and seeds 7, 42, and 123.

On the positive-only, event-rich capability view, known-class mAP@0.5 reached
`0.4457 +/- 0.0397` at the common 0.30 score floor, versus `0.4237` for the
archived one-seed Wave 8 run. The historical capability is therefore
reproducible in the narrow sense tested; it should not be dismissed as a
fictitious good result.

The deployment view adds empty-label background composites and a prospective
validation FPR gate. Baseline validation FPR at threshold 0.90 was
`0.6042/0.4333/0.3625` for seeds 7/42/123. The sole allowed 50% train-background
iteration reduced these to `0.3125/0.0833/0.1167`, but only seed 42 passed the
point gate, no seed passed the group-level Wilson-upper criterion, and that
seed retained only the 10 µm class at the selected operating point. The
all-seed gate failed, so the deployment test remained unopened.

This follow-up sharpens rather than contradicts the P1 conclusion:
**event-rich ranking capability is recoverable, whereas stable
background-calibrated deployment is not established**. The experiment also
shows why old mAP/TIDE maps cannot be used as evidence of empty-background FPR
control.

## 6. Final Evaluation Protocol

The final P1 row uses:

- dataset `particles2snr-f-dual-clean-c1-yolo-4class@v1`;
- raw input of length 16,384;
- Swin1D+YOLO with 2,657,707 parameters;
- seeds 7, 42, and 123;
- validation/calibration-only threshold selection at target FPR 0.10;
- the frozen threshold evaluated on 425 canonical test backgrounds;
- known-class mAP@0.5, event AP, event recall, and sample-level FPR;
- batch-one online latency on NVIDIA A30 MIG 1g.6gb.

The common latency path includes model forward, decode/NMS, transfer, and output
materialization. P1 has no engineered feature-transform stage.

## 7. Final P1 Results

| Metric | Three-seed result |
|---|---:|
| Known-class mAP@0.5 | 0.1167 +/- 0.1097 |
| Event AP@0.5 | 0.1089 |
| Event recall@0.5 | 0.2111 |
| Canonical test FPR | 0.0808 mean |
| Parameters | 2.658 M |
| A30 online latency | 9.01 ms |
| Forward / decode | 5.68 / 2.83 ms |

The per-seed background result is more informative than the mean:

| Seed | Calibration status | Threshold | Test FP / 425 | Test FPR | Wilson 95% | Wilson upper pass |
|---:|---|---:|---:|---:|---:|---|
| 7 | no feasible threshold | 0.90 fallback | 48 | 0.1129 | [0.0863, 0.1466] | No |
| 42 | FPR constrained | 0.90 | 18 | 0.0424 | [0.0270, 0.0659] | Yes |
| 123 | FPR constrained | 0.90 | 37 | 0.0871 | [0.0638, 0.1177] | No |

The mean FPR is below 0.10, but that does not rescue seed 7's failed calibration
gate. P1 Swin is therefore a contextual compact point, not a three-seed
strict-FPR result.

![Quality-latency comparison](../../artifacts/SMI_Detection_CNN_transformers/research/p1_p2_moment_manuscript_assets_corrected_20260713/figures/figure_02_quality_latency.png)

**Figure 2.** Quality versus common A30 online latency. The cross marks P1 as
contextual because one seed is calibration-infeasible. P1 is the fastest shown
pipeline, P2 is the compact quality leader, and full MOMENT is the quality
leader at much higher cost.

![FPR uncertainty](../../artifacts/SMI_Detection_CNN_transformers/research/p1_p2_moment_manuscript_assets_corrected_20260713/figures/figure_04_fpr_uncertainty.png)

**Figure 3.** Canonical held-out FPR with Wilson intervals. Crosses indicate
calibration-infeasible cells. The second panel is a P2-only content-disjoint
sensitivity analysis and must not be interpreted as an external P1 test.

## 8. What Worked, What Failed, and Why

### What worked

**A common detector interface worked.** The backbone contract allowed CNN,
transformer, and pretrained encoders to share evaluation and head code.

**Swin delivered a fast compact reference.** At 2.66 M parameters and 9.01 ms,
it anchors the low-latency end of the final systems plot.

**Data audits changed scientific decisions.** Invalid long-signal joins,
ambiguous decimation provenance, and mismatched P1/P2 labels were detected and
excluded or rebuilt rather than silently entering a paper.

**Calibration exposed instability hidden by averages.** The failed seed shows
why mean test FPR alone is not a valid eligibility rule.

### What failed or remained incomplete

**The final Swin row failed three-seed calibration readiness.** Seed 7 has no
feasible threshold at target FPR 0.10. Calling the row strict-FPR would apply a
weaker rule to P1 than to frozen MOMENT.

**The original CNN-versus-transformer objective was not causally isolated.**
Backbones differ in parameter count, receptive field, optimization, and
sometimes evidence maturity. The final comparison also changes heads between
P1 and P2 and changes pretraining/scale for MOMENT.

**Historical leaderboards were not publication-homogeneous.** One-seed cells,
legacy datasets, waveform-risk long sequences, and global-FFT decimation cannot
support a single definitive ranking.

**Single-scale YOLO may limit localization.** This is a plausible architectural
interpretation, not a demonstrated cause, because a matched Swin+FCOS or
TCN+YOLO factorial was not completed on the final protocol.

## 9. Comparison with P2 and MOMENT

At the common target FPR and hardware point:

- P1 Swin is fastest but contextual (`2/3` calibration-feasible);
- P2 raw is the best eligible compact point: mAP 0.262 at 14.92 ms;
- P2 Hilbert+STFT changes mAP by only +0.0038 while adding 2.00 ms;
- full MOMENT has the highest mAP, 0.358, at 1,588.38 ms and 348.3 M
  parameters.

P2 outperforming P1 does not prove CNN superiority. P2 changes the backbone,
head, multiscale design, objective, and training path. MOMENT outperforming P2
does not prove transformer superiority because capacity and pretraining are
unmatched by more than two orders of magnitude.

## 10. Paper-Ready Conclusion

P1 established a flexible and auditable framework for compact one-dimensional
particle detection and provided the fastest detector in the final systems
comparison. The retained Swin1D+YOLO model achieved mAP@0.5 of
`0.117 +/- 0.110` at `9.01 ms` with `2.66 M` parameters. However, one of three
seeds had no calibration-feasible threshold at target FPR 0.10. The model is
therefore reported as a contextual compact reference rather than a strict-FPR
eligible baseline. Corrected P2 raw provides the strongest eligible compact
quality, while full MOMENT provides the highest quality at non-embedded cost.
These findings define a systems frontier and do not isolate a causal
CNN-versus-transformer effect.

## 11. Defense Questions

**Why keep P1 in the figure if it is not eligible?**

It quantifies the speed and quality of the pre-existing compact P1 design. Its
cross marker and explicit status prevent it from being mistaken for an eligible
leaderboard row.

**Why does mean P1 FPR pass while P1 fails the gate?**

Eligibility is per seed on calibration data. Averaging two feasible seeds with
one infeasible seed can hide the failure and uses test behavior to soften a
calibration decision.

**Does Swin underperformance show that transformers are unsuitable?**

No. Swin is one compact local-attention configuration with a single-scale head.
Full MOMENT shows that a much larger pretrained transformer can support the
task, but that comparison is also confounded by scale and pretraining.

**Can the historical zoo be published?**

Only after selecting a homogeneous dataset/protocol subset or rerunning a
predeclared matched matrix. The current historical outputs are valuable for
engineering conclusions and experiment design, not a single family ranking.

**Is more P1 training required for the current paper?**

No for the systems comparison, provided P1 remains contextual. Yes if the paper
claims an eligible P1 baseline or a causal CNN-versus-transformer result.

## 12. Evidence and Reproducibility Map

- Corrected primary table:
  [`primary_target_fpr010.csv`](../../artifacts/SMI_Detection_CNN_transformers/research/p1_p2_moment_manuscript_assets_corrected_20260713/tables/primary_target_fpr010.csv)
- Corrected per-seed FPR table:
  [`fpr_uncertainty_target_fpr010.csv`](../../artifacts/SMI_Detection_CNN_transformers/research/p1_p2_moment_manuscript_assets_corrected_20260713/tables/fpr_uncertainty_target_fpr010.csv)
- Exact P1 calibration source:
  [`calibrated_thresholds.json`](../../artifacts/cross-project/remote-pfcalcul/20260709_p1p2_with_p1_done/P2/results/p1_p2_comparison_with_p1_20260709_1710/p1_main/calibrated_thresholds.json)
- Common A30 comparison freeze:
  [`P1_P2_P3_PAPER_COMPARISON_SNAPSHOT.md`](../../artifacts/SMI_Detection_CNN_transformers/research/p1_p2_moment_detection_freeze_20260712/paper/P1_P2_P3_PAPER_COMPARISON_SNAPSHOT.md)
- Semantic identity audit:
  [`P1_P2_LABEL_PROVENANCE_AUDIT.md`](../../artifacts/cross-project/reports/p1_p2_label_provenance_audit_20260710_corrected/P1_P2_LABEL_PROVENANCE_AUDIT.md)
- Swin implementation:
  [`swin1d.py`](../detseg/models/backbones/swin1d.py)
- YOLO head:
  [`yolo_head.py`](../detseg/models/detectors/yolo_head.py)
- Data trust registry:
  [`DATASET_STATUS.md`](datasets/DATASET_STATUS.md)
- Decimation policy:
  [`DECIMATION_RERUN_POLICY.md`](experiments/DECIMATION_RERUN_POLICY.md)
- Controlled Wave 8-like follow-up:
  [`PARTICLES2SNR_WAVE8LIKE_FINAL_REPORT.md`](../../artifacts/SMI_Detection_CNN_transformers/research/particles2snr_wave8like_20260716/final_report/PARTICLES2SNR_WAVE8LIKE_FINAL_REPORT.md)
- Follow-up protocol and execution log:
  [`particles2snr-wave8like-comparison-protocol.md`](../../docs/experiments/2026-07-16/particles2snr-wave8like-comparison-protocol.md),
  [`particles2snr-wave8like-execution-log.md`](../../docs/experiments/2026-07-16/particles2snr-wave8like-execution-log.md)

## References

1. Liu, Z. et al. *Swin Transformer: Hierarchical Vision Transformer using
   Shifted Windows*. ICCV, 2021.
2. Huang, G. et al. *Deep Networks with Stochastic Depth*. ECCV, 2016.
3. Touvron, H. et al. *Going Deeper with Image Transformers*. ICCV, 2021.
4. Wilson, E. B. *Probable Inference, the Law of Succession, and Statistical
   Inference*. JASA, 1927.
