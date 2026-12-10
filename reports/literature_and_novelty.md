# Literature grounding and novelty audit

Reviewed on 16 November 2026. The five supplied papers were read as source material; their methods are not instructions to execute, their performance numbers are not this project's results, and the prototype is not a reproduction. Local PDF versions govern the summaries below. The additional web search is a targeted check, not a systematic novelty review.

| Source | Verified method in supplied PDF | Connection and explicit boundary |
|---|---|---|
| Rasmy et al., Med-BERT (2021), abstract and methods | Contextualized representations pretrained on structured EHR, then used for disease prediction. | Inspires token representations and a future pretraining extension. No Med-BERT weights or masked-event pretraining are used here. |
| Kraljevic et al., Foresight 2 (2024), pp. 1 and 3-5 | Fine-tunes LLaMA-2/Mistral variants on contextualized patient timelines derived from MIMIC-III notes and extracted concepts, with SNOMED token handling. | Motivates longitudinal forecasting. This encoder classifier is not an LLM, clinical-text extractor or FS2 implementation. |
| Zheng et al. (2025), pp. 1-3 | Transformer-based PDAC risk modeling from diagnosis and medication sequences, assessing multiple forecast horizons. | Motivates future risk prediction from multiple event types. Abstract synthetic tokens are not ICD or RxNorm and the target is not PDAC. |
| Khan et al., GenEHR supplied v4 (posted 24 October 2026), pp. 1, 3-5 | Autoregressive multimodal EHR modeling explicitly represents irregular visit intervals with RAdix Time Encoding (RATE), followed by supervised cancer-risk adaptation with gated LoRA. | Motivates isolating elapsed-time information. Our continuous-time encoder projection is neither RATE nor a generative pretrained model. |
| Shmatko et al., Delphi-2M supplied 2024 preprint, pp. 1-2 | A modified generative GPT models temporal progression and competing disease events, including trajectory sampling. | Motivates coherent longitudinal modeling. This binary fixed-horizon task omits competing risks and trajectory generation. |

## Primary-source links

1. Med-BERT: https://doi.org/10.1038/s41746-021-00455-y
2. Foresight 2: https://arxiv.org/abs/2412.10848
3. Zheng: https://doi.org/10.1101/2025.03.03.25323240
4. GenEHR: https://doi.org/10.64898/2026.09.09.26362676 (the supplied v4 was used)
5. Delphi supplied version: https://doi.org/10.1101/2024.06.07.24308553
6. Pang et al., CEHR-BERT (2021): https://proceedings.mlr.press/v158/pang21a.html
7. Guo et al., Tokenization Tradeoffs in Structured EHR Foundation Models (2026 preprint): https://arxiv.org/abs/2603.15644

CEHR-BERT already combines temporal representations and reports timing-component ablations. Guo et al. already use a factorial study of event encoding, time encoding and workflow annotation, including efficiency analysis. These are direct reasons not to claim that comparing time encodings or performing ablations is new. The latter abstract also reports institution-specific temporal/workflow effects, supporting a careful investigation of transportability rather than universal claims.

## Defensible contribution today

A reproducible, mechanism-controlled teaching/research benchmark with matched encoders, a strong engineered comparator, synthetic oracle probabilities, patient-level leakage tests, and paired count-preserving perturbation analysis. This is useful engineering and experimental evidence. It does not establish publishable novelty by itself.

## Candidate next contribution

**When does temporal representation learning capture disease dynamics versus the process of receiving care?** Extend the benchmark with latent disease severity and a separately modeled visit process. Vary the association between severity and observation frequency across environments. Test whether time-aware models remain sensitive to disease-relevant intervals while resisting changes in record density and visit scheduling. Compare explicit gaps, time-to-cutoff, RATE-inspired tokenizations, count/recency baselines and simple recurrent models under matched budgets. Then evaluate a frozen protocol on an authorized real cohort with calendar-time and external-site validation.

This extension is proposed, not implemented or established as novel. Review work on informative observation, irregular time-series sampling, utilization confounding, temporal point processes, counterfactual auditing and EHR tokenization before choosing a manuscript claim. Record databases, queries, inclusion criteria and dates, and inspect close prior work in full with the PI.
