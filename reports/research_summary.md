# When does the timeline matter?

Temporal representation learning for longitudinal patient risk prediction

Initial research demonstration for Moshir Harsh | 16 November 2026 | Synthetic data only

## Motivation and hypothesis

Longitudinal EHR models combine information about which events occurred, their order and the elapsed time between them. A high discrimination score alone does not reveal which information a model uses. This project asks when explicit time inputs improve prediction, and whether a simple engineered baseline can recover the same signal. The hypothesis is conditional: time helps when the outcome depends on timing, while count-sufficient tasks need no temporal representation. The present work is a functioning methods prototype, not a clinical risk model or proof of publication novelty.

## Controlled synthetic mechanisms

Each task contains 5,000 patient histories of 5-50 abstract events. Codes 1 and 2 are a unique adjacent marker pair placed randomly in each history; codes 3-23 represent other abstract diagnoses/medications. The marker orientation and interval are independently randomized. Other gaps are log-normal. All events precede day 0, and a binary outcome is assessed at day 180. Separate random generators govern events and Bernoulli labels. The event histories are shared across tasks; only the labeling mechanism differs.

| Task | Rule activating higher probability |

|---|---|

| Frequency | At least two occurrences of token 3 |

| Order | Marker A precedes marker B |

| Gap | Absolute A-B interval below 14 days |

| Negative control | Gap labels shuffled independently within each split |

Outcome probability is 0.80 when the rule holds and 0.10 otherwise. This adds irreducible label noise. The synthetic disease process, prevalence and observation process are intentionally simplified and should not be interpreted as epidemiology. No real patient data are used.

## Models and protected evaluation

Count-based and temporal-feature logistic regressions accompany two matched PyTorch encoders (2 layers, 64 hidden units, 4 heads, masked mean pooling). Both encoders contain the same time projection; its inputs are zeroed in the order-only ablation. The time model receives log inter-event gaps and log time to cutoff. The temporal regression deliberately includes the marker order, gap and true 14-day boundary, plus count/recency/window features. It is a strong mechanism-informed comparator with privileged feature knowledge.

A fixed patient-level 70/15/15 split gives 3,500 training, 750 validation and 750 test patients. Seeds 17, 29 and 43 vary initialization and training order, not the cohort. Eight AdamW epochs are fixed in advance; validation log loss selects the checkpoint. Logistic regression selects C from four values by validation loss. Validation Youden J selects classification thresholds. Test predictions are generated only after selection. All inputs exclude labels, outcome time and oracle probability.

# Measured model comparisons

Mean +/- sample SD over three optimization seeds on the same fixed test cohort. AP denotes average precision, the reported AUPRC definition. The deterministic regressions have zero seed SD by design. This does not imply zero sampling uncertainty.

| Task / test prevalence | Model | AUROC | AP | Brier | Fit s |

|---|---|---|---|---|---|

| frequency / 0.361 | Counts LR | 0.856 +/- 0.000 | 0.794 +/- 0.000 | 0.131 | 0.03 |

|  | Temporal LR | 0.862 +/- 0.000 | 0.809 +/- 0.000 | 0.114 | 0.09 |

|  | Order transformer | 0.860 +/- 0.007 | 0.776 +/- 0.022 | 0.112 | 17.68 |

|  | Time transformer | 0.861 +/- 0.006 | 0.774 +/- 0.024 | 0.113 | 16.71 |

| order / 0.485 | Counts LR | 0.497 +/- 0.000 | 0.474 +/- 0.000 | 0.253 | 0.02 |

|  | Temporal LR | 0.857 +/- 0.000 | 0.793 +/- 0.000 | 0.130 | 0.09 |

|  | Order transformer | 0.839 +/- 0.014 | 0.782 +/- 0.004 | 0.152 | 16.47 |

|  | Time transformer | 0.844 +/- 0.012 | 0.786 +/- 0.008 | 0.146 | 16.51 |

| gap / 0.463 | Counts LR | 0.494 +/- 0.000 | 0.455 +/- 0.000 | 0.250 | 0.02 |

|  | Temporal LR | 0.862 +/- 0.000 | 0.788 +/- 0.000 | 0.128 | 0.09 |

|  | Order transformer | 0.495 +/- 0.023 | 0.467 +/- 0.021 | 0.249 | 17.03 |

|  | Time transformer | 0.789 +/- 0.048 | 0.754 +/- 0.051 | 0.189 | 16.97 |

| shuffled / 0.463 | Counts LR | 0.478 +/- 0.000 | 0.448 +/- 0.000 | 0.251 | 0.02 |

|  | Temporal LR | 0.498 +/- 0.000 | 0.475 +/- 0.000 | 0.252 | 0.10 |

|  | Order transformer | 0.501 +/- 0.003 | 0.461 +/- 0.013 | 0.249 | 19.70 |

|  | Time transformer | 0.502 +/- 0.003 | 0.461 +/- 0.013 | 0.249 | 20.43 |

Full log loss, sensitivity, specificity, selected thresholds and per-seed values are in results/tables/runs.csv and comparison.csv. Fit runtime includes training and validation selection, excludes feature construction/test inference, and reflects this laptop only. Different model families use different tuning procedures. Neural parameter counts match, but effective time-dependent capacity differs by design.

For the gap task, AUROC was 0.789 for the time-aware transformer, 0.495 for the order-only transformer and 0.862 for temporal regression. For the order task, counts achieved 0.497 versus 0.839 for the order-only transformer. Frequency-task count regression achieved 0.856. These are empirical outcomes of this fixed experiment, not general architecture rankings.

The paired bootstrap AUROC difference for the gap-task seed ensemble (time minus order) was 0.328, with a 95% percentile interval [0.279, 0.375] from 300 patient resamples. This conditional interval does not account for a new training cohort, hyperparameter search, different generators or institutional variation. No multiplicity-adjusted confirmatory claim is made.

# Discrimination, calibration and learning

![comparison.png](../results/figures/comparison.png)

Figure 1. Held-out AUROC with seed SD. The dashed line indicates chance ranking. The shuffled condition tests for spurious input-label learnability, but a passing control cannot establish that every leakage pathway has been excluded.

![gap_diagnostics.png](../results/figures/gap_diagnostics.png)

Figure 2. Gap-task ROC, precision-recall and quantile-bin calibration curves for seed 17. The horizontal PR reference is empirical prevalence. Calibration estimates in 750 test patients are noisy and are shown without bin uncertainty. These diagnostics are descriptive and were not used for model selection.

![training.png](../results/figures/training.png)

Figure 3. Training and validation cross entropy for seed 17. Dashed lines show training loss. Limited-budget failure to recover an available signal is an optimization finding, not evidence that the representation can never learn it. A follow-up experiment should set a new validation-driven budget and reserve a new confirmatory test cohort.

Log loss and Brier score evaluate probabilities, whereas AUROC evaluates ranking. A model can rank well but remain poorly calibrated. The present demonstration does not apply post-hoc calibration; a later study should fit any calibrator using validation data alone and evaluate it on an untouched cohort.

# Perturbation and distribution checks

The first 200 held-out patients receive three prespecified edits: reverse the two marker identities, set their interval to 5 days, or set it to 50 days. Each edit preserves the multiset of event codes. Earlier timestamps shift to preserve strict chronology and the cutoff. The synthetic rule supplies an expected probability change; no new sampled outcome is assigned to an edited patient. These probes may alter recency as well as the pair interval and are not causal interventions on patients.

| Gap task: 50-day edit | Mean absolute change | Oracle-delta MAE | Direction accuracy* |

|---|---|---|---|

| Counts LR | 0.000 | 0.325 | 0.000 |

| Temporal LR | 0.307 | 0.039 | 1.000 |

| Order transformer | 0.000 | 0.325 | 0.000 |

| Time transformer | 0.217 | 0.154 | 1.000 |

*Direction accuracy uses only patients whose oracle probability changes. Zero model change counts as incorrect for these patients. Complete order, frequency and short-gap probes are in interventions.csv. A small mean absolute change is desirable for irrelevant edits, but undesirable when the known mechanism changes.

Counts are structurally invariant to every edit, and the order-only transformer is structurally invariant to a gap-only edit. These provide exact software checks. A learned model can still react in the wrong direction to an informative edit. Direction alone ignores effect magnitude, so oracle-delta mean absolute error is also reported. The demo displays three-seed average probabilities; its seed SD is not a patient-level confidence interval.

## Frozen-model noise and prevalence stress

Gap-task models are frozen and applied to 1,000 independently generated histories for each noise setting. Histories are shared across settings, while the outcome probabilities change. No stress result selects a model. This evaluates degradation under label-noise/prevalence shifts; observation-process shifts are a proposed extension, not an executed experiment.

| P0 / P1 | Prevalence | Model | AUROC | AP | Brier |

|---|---|---|---|---|---|

| 0.10/0.80 | 0.457 | Temporal LR | 0.874 | 0.819 | 0.119 |

| 0.10/0.80 | 0.457 | Time transformer | 0.829 | 0.764 | 0.166 |

| 0.25/0.65 | 0.459 | Temporal LR | 0.712 | 0.631 | 0.215 |

| 0.25/0.65 | 0.459 | Time transformer | 0.689 | 0.607 | 0.227 |

| 0.02/0.25 | 0.149 | Temporal LR | 0.757 | 0.263 | 0.232 |

| 0.02/0.25 | 0.149 | Time transformer | 0.740 | 0.250 | 0.233 |

Changing prevalence changes the precision-recall reference and may damage calibration even when rank discrimination persists. A lower AP in a rarer-outcome setting should therefore be interpreted alongside prevalence. Real cancer outcomes can be far rarer than any scenario here; this experiment does not reproduce clinical screening workloads.

# Limitations and next decisions

This demonstration isolates information types using a small vocabulary, an adjacent marker pair and threshold rules. It omits repeated visits, simultaneous codes, missingness, informative sampling, variable follow-up, censoring, competing events and real coding practices. The same fixed generator and cohort are reused across training seeds. Three-seed SD measures optimization variation only. The engineered temporal comparator knows the mechanism. Eight epochs may underfit harder rules, and only a small validation-selected search is used. Generalization beyond these conditions is untested.

## Relationship to the supplied papers

Med-BERT [1] motivates structured EHR representations and optional future pretraining. Foresight 2 [2] fine-tunes LLMs on contextualized patient timelines derived from hospital notes; this prototype has neither an LLM nor text extraction. Zheng et al. [3] motivates risk prediction from diagnosis and medication histories, but these abstract tokens and outcomes do not reproduce PDAC. GenEHR v4 [4] explicitly represents irregular visit intervals with RATE and uses supervised cancer adaptation; our continuous projection is not RATE or GenEHR. Delphi-2M [5] models competing disease trajectories, which this binary classifier omits.

## A plausible research direction, not a novelty claim

CEHR-BERT [6] already studies temporal representations and component ablations. Tokenization Tradeoffs [7] already examines encoding factors and efficiency. A candidate next question is whether temporal models learn disease dynamics or the process of receiving care. Build a generator with separate latent disease and visit processes, vary their relationship across environments, and compare count-preserving sensitivity and transportability. Replicate across independent generator seeds and stronger sequence baselines. A broader prior-work review is required before claiming originality.

With the PI, select an authorized cohort and endpoint, define incident disease, eligibility, lookback, exclusions and outcome ascertainment, and plan censoring-aware analysis. Use patient separation plus calendar-time and external-site validation where feasible. Evaluate calibration, subgroup uncertainty, utilization confounding and practical workload. Optional masked-event pretraining comes after this foundation. Governance and data access remain prerequisites; no restricted records have been downloaded.

## References and reproducibility

[1] Rasmy et al. Med-BERT. npj Digital Medicine (2021). doi:10.1038/s41746-021-00455-y.

[2] Kraljevic et al. Foresight 2. Supplied 2024 preprint. arXiv:2412.10848.

[3] Zheng et al. Pancreatic cancer risk prediction using deep sequential modeling. Supplied 2025 preprint. doi:10.1101/2025.03.03.25323240.

[4] Khan et al. Identifying cohorts at elevated risk of cancers using generative modeling of patient health states. Supplied GenEHR v4, 24 Oct 2026. doi:10.64898/2026.09.09.26362676.

[5] Shmatko et al. Learning the natural history of human disease with generative transformers. Supplied 2024 preprint. doi:10.1101/2024.06.07.24308553.

[6] Pang et al. CEHR-BERT. PMLR 158 (2021), pp. 239-260. proceedings.mlr.press/v158/pang21a.html.

[7] Guo et al. Tokenization Tradeoffs in Structured EHR Foundation Models. 2026 preprint. arXiv:2603.15644.

Environment: PyTorch 2.15.0+cpu; device CPU; 8 logical CPUs reported, four training threads. 48 completed fits. Config, seed-specific predictions, fitted artifacts, curves and tests accompany the report. Full methods/source boundaries and the real-EHR plan are in the reports folder.