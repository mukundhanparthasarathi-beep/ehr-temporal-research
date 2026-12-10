# Presentation rehearsal notes

## Slide 1: Temporal Evidence Lab

Suggested time: 0:30

Opening: This project asks what a model needs to see in a patient's history: the events, their order, or the days between them. I use pretend records with a known rule so I can test the model's behavior. The current result is an experimental benchmark. The long-term motivation is better evaluation of methods for real EHR risk prediction.
Use your own words and retain only claims you can explain. The implementation was built with AI assistance.

Sources: Research prompt and local implementation.

## Slide 2: Why this question matters

Suggested time: 1:00

An electronic health record, or EHR, is a history of recorded care. Imagine the same two recorded events occurring five days apart in one history and fifty days apart in another. A list of event counts cannot tell these histories apart. A sequence tells us which came first, but a calendar tells us the spacing. This is a methodological question, not a medical claim that shorter gaps always mean greater disease risk. In the long run, such comparisons could help decide whether a more complex risk model earns its extra cost. The cancer papers motivate prioritizing people for further evaluation, but our toy data do not demonstrate that benefit.

Sources: Zheng et al. (2025), supplied PDF abstract and Figure 1. https://doi.org/10.1101/2025.03.03.25323240
Khan et al., GenEHR, supplied v4 posted October 24, 2026, pp. 1, 3-5. https://doi.org/10.64898/2026.09.09.26362676

## Slide 3: What I learned from the representation papers

Suggested time: 1:20

Med-BERT separates learning reusable representations from training for a particular outcome. An embedding is a learned numerical description of an event. Our event embeddings learn from our small supervised task, so this does not test the benefit of pretraining. Foresight 2 extracts concepts from notes and builds contextualized patient timelines. That shows why input construction matters: the transformer does not automatically solve messy-record preparation. Delphi predicts competing disease events and can generate future trajectories. A single probability for one outcome is a much narrower objective. These are lessons to explain, not claims that we reproduced their architectures.

Sources: Rasmy et al. (2021), Med-BERT, abstract and methods. https://doi.org/10.1038/s41746-021-00455-y
Kraljevic et al. (2024), Foresight 2, supplied PDF pp. 1, 3-5. https://arxiv.org/abs/2412.10848
Shmatko et al., Delphi-2M, supplied June 2024 preprint, abstract. https://doi.org/10.1101/2024.06.07.24308553

## Slide 4: What I learned from the cancer-risk papers

Suggested time: 1:30

Zheng and colleagues use diagnosis and medication histories to forecast pancreatic cancer at six, twelve and thirty-six months. The prediction horizon is part of the question: a score is incomplete unless we say which outcome and by when. GenEHR represents irregular visit intervals using RATE, which encodes time with digits, and adapts a generative model to cancer risk. Our two continuous time inputs are much simpler and are not RATE. The supplied GenEHR v4 also excludes a three-month period before cancer diagnosis to reduce signals from diagnostic workup. That teaches an important evaluation lesson: events can occur before diagnosis yet already reflect the diagnostic process. Our day-zero cutoff is only a basic synthetic guardrail, not a solution to that clinical problem.

Sources: Zheng et al. (2025), supplied PDF abstract and Figure 1. https://doi.org/10.1101/2025.03.03.25323240
Khan et al., GenEHR, supplied v4 posted October 24, 2026, pp. 1, 3-5. https://doi.org/10.64898/2026.09.09.26362676

## Slide 5: The experiment asks one focused question

Suggested time: 0:45

The hypothesis is conditional: adding time should help if timing contains information about the outcome. It need not help if counts already contain the relevant information. We compare four methods on the same histories under four separate labeling tasks. A task is the prediction problem. A model is the method solving it. Frequency and gap are tasks, not competing models. The comparison with a strong simple temporal baseline asks whether learning a representation gives an advantage over supplying useful features by hand.

Sources: Research prompt; src/generate_data.py; src/models.py.

## Slide 6: Exactly what one input record contains

Suggested time: 1:15

This is an actual saved synthetic record, SYN-000031, with timestamps rounded for display. Code 22 appears twice, code 11 once, and markers A and B once each. A is code 1 and B is code 2. The codes have no medical interpretation. Day zero is when we make the prediction. Every event shown occurred earlier. The model receives events and, for methods that use timing, timestamps or features computed from them. It does not receive the patient ID, the future label, or the known generator probability as a prediction feature. This example has five events, whereas other histories can have up to fifty. Patient indices in the dashboard select stored records; they are not risks.

Sources: results/data/gap.json, record SYN-000031; src/dataset.py.

## Slide 7: The known rule creates the training answers

Suggested time: 1:15

For the gap task, the generator checks whether A and B are less than fourteen days apart. If yes, it assigns an 80 percent chance of outcome one. Otherwise it assigns a 10 percent chance. It then draws one binary answer using that probability. So an 80 percent probability does not guarantee outcome one. This saved example has a 1.79-day gap, generator probability 0.8, and sampled outcome 1. The outcome is recorded after the day-zero cutoff at a nominal day 180. There is no simulated cancer onset process, follow-up loss or competing death. The generator supplies labels for training, but the neural model must learn the relationship from examples. The engineered baseline receives a feature that explicitly captures the fourteen-day condition.

Sources: src/generate_data.py; results/data/gap.json.

## Slide 8: Four tasks test four kinds of information

Suggested time: 1:15

All methods run on each task. Frequency means code 3 appears at least twice. Order means A occurs before B. Gap means the interval between A and B is less than fourteen days. For each of these, the active rule gives probability 0.8 and the inactive rule gives 0.1. The same generated histories are reused, but each task has its own outcome labels and separately fitted models. The shuffled task permutes gap labels independently within each split. That breaks the meaningful input-label relationship while preserving outcome frequency in each split. It is a negative control: strong test performance would prompt us to investigate leakage or a bug. Chance-like performance is reassuring but cannot prove the absence of every bug.

Sources: src/generate_data.py; src/experiments.py.

## Slide 9: Four models see different information

Suggested time: 1:20

Logistic regression, abbreviated LR, turns a weighted combination of features into a probability. Counts LR sees how many times each event occurred. Temporal LR adds features such as recency and interval statistics. Crucially, it also receives the exact rule features, including whether the A-B gap is below fourteen days. It is deliberately a strong, privileged comparator. The order transformer sees event identities and sequence positions but gets zeroed time inputs. The matched time transformer gets elapsed gaps and time to the cutoff. Both use the same small architecture and training budget. They are trained from scratch. There are no downloaded pretrained medical model weights.

Sources: src/dataset.py; src/models.py; src/train.py.

## Slide 10: How PyTorch turns examples into a model

Suggested time: 1:20

This is supervised binary classification. Supervised means the training examples have answer labels. Binary means two possible outcomes, zero or one. PyTorch builds the two neural networks and adjusts their weights. First we turn the codes and times into tensors, which are arrays of numbers. The network produces a score, and sigmoid converts it to a probability. Binary cross entropy measures disagreement with the training label. Backpropagation computes how the weights affect the loss, and AdamW updates them. We repeat this over batches of 128 patients for eight epochs. One epoch means one pass over all 3,500 training patients. At demonstration time, the saved weights stay fixed: the model just produces probabilities for the supplied histories. Scikit-learn handles the two logistic regression baselines.

Sources: src/dataset.py; src/models.py; src/train.py; configs/cpu.yaml.

## Slide 11: A fair test uses patients held out of training

Suggested time: 1:15

There are 5,000 synthetic patients in one generated cohort. A fixed patient split puts 3,500 into training, 750 into validation, and 750 into test. Training adjusts the weights. Validation selects the best checkpoint or regularization setting. Test evaluates the finalized fitted model. A held-out synthetic patient is simply a pretend patient excluded from training. Seeds 17, 29 and 43 repeat fitting with different random starts and training shuffles, using the same cohort and patient split. They do not create three independent datasets. Four tasks times four models times three seeds gives forty-eight fitted runs. Logistic regression predictions are deterministic here, so their performance standard deviations are zero. The dashboard averages the three saved predictions per model.

Sources: src/dataset.py; src/experiments.py; results/manifest.json.

## Slide 12: AUROC measures ranking, not percent correct

Suggested time: 0:50

AUROC asks: if we take one patient with outcome one and one with outcome zero, how often does the model rank the positive patient higher? Ties receive half credit. AUROC of 0.5 means chance-like ranking. AUROC of 1 means perfect ranking on the evaluated data. A result of 0.789 therefore does not mean 78.9 percent accuracy. It also says nothing by itself about whether a predicted probability of 0.8 is well calibrated. Because our labels are noisy, even knowing the rule does not make the sampled outcomes perfectly predictable.

Sources: Metric definition; src/evaluate.py.

## Slide 13: Results follow the information each model sees

Suggested time: 1:15

These are test AUROC means across the three fitting seeds. Read a row to compare models solving the same task. On frequency, all four methods perform around 0.86: timing offers little improvement because counts contain the relevant clue. On order, counts stay around chance while sequence methods improve. On gap, counts and order stay near 0.5, while methods with timing improve. On shuffled labels, everything remains close to chance. This pattern supports the controlled hypothesis. Do not compare task names as if frequency and gap were models. The engineered temporal baseline is strong across tasks because its features include the designed mechanisms.

Sources: results/tables/comparison.csv.

## Slide 14: Timing helps, but the simple temporal model wins

Suggested time: 1:20

The gap task isolates the biggest difference. Counts LR has mean AUROC 0.494, order transformer 0.495, time transformer 0.789, and Temporal LR 0.862. The time transformer's seed standard deviation is 0.048 and the order transformer's is 0.023. The engineered baseline wins with a major information advantage: we directly supply a feature telling it whether the gap is below fourteen days. That is useful as a reference for what is achievable, but it is not evidence that generic feature engineering always beats transformers. Mean fitting time is about 0.09 seconds for Temporal LR and 17.0 seconds for the time transformer on this CPU. These timings include fitting and validation, not the cost of building the whole project or a prediction's latency.

Sources: results/tables/comparison.csv; src/dataset.py.

## Slide 15: One patient, two gaps, actual saved-model outputs

Suggested time: 1:30

This is a controlled edit of held-out demo patient zero, patient ID SYN-000000, with forty-four events. We create two versions with exactly the same event codes, counts and order but change the A-B interval to five versus fifty days. The displayed values are actual saved-model predictions averaged over the three fitted seeds. The count model and the order transformer cannot distinguish the two inputs, so their outputs stay unchanged. The timing models can respond. The known synthetic probability drops from 0.8 to 0.1, and both timing models move in the expected direction, though the time transformer does not match the rule exactly. The edit shifts some earlier timestamps too, so it changes recency as well as the marker gap. This demonstrates sensitivity to changed time information, not a causal effect of changing a patient's health.

Sources: src/terminal_demo.py; src/inference.py; saved gap checkpoints.

## Slide 16: Training behavior shows whether practice transfers

Suggested time: 1:10

The x axis is epoch: one complete pass over the training set. The y axis is binary cross entropy loss, so lower is better. Dashed lines show training patients, the practice examples. Solid lines show validation patients, the checkup examples. Blue represents the order transformer and teal represents the time transformer. On the gap task, validation loss improves for the time transformer but stays near chance or worsens for the order transformer. An improvement on training patients alone could mean memorization. The best validation checkpoint becomes the saved model; it need not be the eighth epoch. These are seed-17 curves, not the mean over seeds. Other tasks have their own curves: both models learn frequency and order, while shuffled labels provide no generalizable pattern.

Sources: results/histories/gap_*_17.json; results/figures/training.png.

## Slide 17: What this evidence supports

Suggested time: 1:10

The result supports a narrow methodological conclusion: supplying explicit time information helps this small transformer on a synthetic problem built to depend on time. It also shows why we need strong baselines: an engineered model performs better here. We have not established that timing will improve any particular clinical prediction, that a learned transformer is the best model, or that this benchmark alone is publication novelty. Three seeds quantify training variability on one cohort and one split. They do not quantify hospital-to-hospital variability. Our time input combines gap and recency, so the current ablation cannot isolate their separate contributions. Follow-up work should create fresh cohorts, separate those inputs, and avoid adapting decisions after repeatedly looking at the same test set.

Sources: results/tables/comparison.csv; reports/literature_and_novelty.md.

## Slide 18: A next study with a real-world motivation

Suggested time: 1:30

A possible next question is whether a temporal model learns disease-related timing or the process of receiving care. More recorded events might arise from greater illness, but they might also reflect access, scheduling or local recording practices. We can first build a synthetic generator with separate latent illness and visit processes. Then train in one environment and test in another where visit density changes. A useful test would preserve disease-related information while challenging dependence on record density. Separately, an authorized real-EHR study would need a defined disease and horizon, a careful cutoff and exclusion window, patient and calendar-time splits, external validation, calibration and assessment of useful clinical decisions. This is a proposal. We need a focused literature review before claiming it is new.

Sources: reports/real_ehr_plan.md; reports/literature_and_novelty.md; Khan et al., GenEHR, supplied v4 posted October 24, 2026, pp. 1, 3-5. https://doi.org/10.64898/2026.09.09.26362676
Shmatko et al., Delphi-2M, supplied June 2024 preprint, abstract. https://doi.org/10.1101/2024.06.07.24308553

## Slide 19: Discussion with Moshir

Suggested time: 0:45

Closing: The project now has a runnable data generator, four models, saved fits, and an evaluation that exposes what information each method uses. The timing hypothesis works in a controlled setting, and the simple temporal baseline sets a strong standard. The decision I would like help with is the next research question. Does the disease-versus-observation-process question fit the lab's priorities? What simple comparator or alternative would make the experiment convincing? If real data become appropriate, what authorized dataset, disease definition and prediction horizon should guide the design? Do not present the demonstration as an independently authored clinical model. Explain the AI assistance and show what you understand and can verify.

Sources: Local implementation and proposed research direction.

## Slide 20: Appendix: the dashboard words in plain language

Suggested time: As needed

A task is the rule defining the prediction problem. A model is the method fitted to solve it. AUROC measures ranking across thresholds, not accuracy. The implementation reports average precision under the name AUPRC; higher is better, and its reference level depends on prevalence. Brier score averages squared differences between probabilities and zero-one outcomes, so lower is better. Log loss, also called binary cross entropy in this binary setting, strongly penalizes confident wrong predictions, so lower is better. Fit seconds measures time for fitting and model selection in the recorded run. Fitted runs count trained model instances, not unique patient datasets.

Sources: src/evaluate.py; src/train.py; results/tables/runs.csv.

## Slide 21: Appendix: ROC shows the threshold tradeoff

Suggested time: As needed

Every point on a ROC curve corresponds to a different cutoff for flagging a patient. The horizontal axis is the fraction of outcome-zero patients incorrectly flagged. The vertical axis is the fraction of outcome-one patients found. A curve toward the top-left is better. The diagonal is chance-like ranking. The gap-task temporal methods rise above the diagonal because they can access the timing clue. Counts and order are close to chance. These plots use seed 17 and the 750 held-out test patients. They are different from the mean-over-seeds table. A threshold turns a probability into a flag, but the model itself outputs a probability.

Sources: Saved gap seed-17 prediction CSVs; src/evaluate.py.

## Slide 22: Appendix: precision and recall focus on positives

Suggested time: As needed

Recall asks what fraction of all outcome-one patients we find. Precision asks what fraction of patients we flag really have outcome one. If we flag nearly everybody, recall becomes high but precision can become poor. The dashed baseline is the prevalence, about 46.3 percent in this synthetic gap test set. Thus 0.5 is not a universal chance baseline for AUPRC. AUPRC is implemented as average precision, a summary across thresholds. In a genuinely rare disease setting, prevalence and the burden of false flags matter, and the probabilities in this toy task cannot be read as cancer risks.

Sources: Saved gap seed-17 prediction CSVs; src/evaluate.py.

## Slide 23: Appendix: calibration checks the probabilities

Suggested time: As needed

Calibration asks whether predicted probabilities agree with how often outcome one actually occurs. Patients are grouped into up to eight bins by their predicted risk. Each plotted point compares a bin's average prediction with its observed outcome fraction. The diagonal is ideal agreement. If a point is below the diagonal, predictions are too high for that group. If it is above, predictions are too low. A method can rank people well while producing poor probabilities, so AUROC alone is insufficient. The count and order models cluster near the overall event rate. The binned estimates can be noisy, and this chart has no uncertainty bands. It illustrates a diagnostic, not definitive proof of calibration.

Sources: Saved gap seed-17 predictions; sklearn calibration_curve with 8 quantile bins.

## Slide 24: Appendix: model details and the time ablation

Suggested time: As needed

A batch has at most 128 patients. Each has fifty code positions after padding and two time features per position. Code zero is padding and never a clinical event. The first time feature is log(1 + previous gap)/5. The second is log(1 + time to cutoff)/7. The model adds learned event and position embeddings to a projected time vector. Two transformer encoder layers use hidden size 64 and four attention heads. Padding masks keep empty slots out of attention and pooling. A masked mean combines the event representations, and a small prediction head outputs a logit. Sigmoid gives the probability. The order model replaces the time inputs with zeros but keeps the same parameter count. Both are bidirectional over the pre-cutoff history, trained with AdamW for eight epochs. Neither generates language or future event sequences.

Sources: src/models.py; src/dataset.py; src/train.py; configs/cpu.yaml.

## Slide 25: Appendix: what the demo controls change

Suggested time: As needed

The dashboard exposes the first two hundred saved held-out patients using indices zero through 199. Zero means the first selectable patient and 199 the two-hundredth. It is not an outcome, age, risk or seed. Swap A and B exchanges the code identities at their existing positions, changing order without changing counts. Change marker-pair interval enables the gap slider; with it unchecked, the slider value does not apply. Altering the gap also shifts some preceding timestamps, so recency changes too. Fitted seeds means the three already-trained instances for that task and model. The app averages their probabilities. None of these controls retrains the model. For a call, choose the gap task and patient zero, leave swap off, enable the interval, then compare five and fifty days.

Sources: src/app.py; web/index.html; src/inference.py; src/terminal_demo.py.

## Slide 26: Appendix: uncertainty and honest comparisons

Suggested time: As needed

These uncertainty estimates answer different questions. The standard deviation across three fitting seeds measures variation from training on the same data. The paired bootstrap resamples the fixed test patients and recomputes AUROC differences using seed-averaged predictions, 300 resamples. Its intervals describe uncertainty conditional on this generated cohort and these fitted models. They do not measure generalization across new hospitals or generators. The ensemble AUROC difference differs from subtracting the two mean individual-run AUROCs, because averaging predictions changes rankings. A positive interval for time minus order supports the timing benefit here. A negative interval for time minus Temporal LR supports the simple comparator's advantage here. A new untouched test set is needed if later development responds to these test results.

Sources: results/tables/paired_bootstrap.csv; results/tables/comparison.csv; src/experiments.py.

## Slide 27: Appendix: sources and scope

Suggested time: As needed

The deck uses the supplied local versions of all five papers. The reported experiment numbers come only from this project's saved results and are not borrowed from the papers. The prototype does not reproduce the papers' trained models or compare its synthetic AUROC directly against their clinical results. Temporal modeling and ablation studies already have prior art, including CEHR-BERT and work on EHR tokenization, so the present study is not established as novel. The accompanying guide gives full source links, a short call script and answers to likely questions. For a fifteen-minute call, emphasize slides 1-2, 4-15 and 17-19. For a twenty-to-thirty-minute discussion, present all nineteen main slides and use appendix slides as questions arise.

Sources: Rasmy et al. (2021), Med-BERT, abstract and methods. https://doi.org/10.1038/s41746-021-00455-y
Kraljevic et al. (2024), Foresight 2, supplied PDF pp. 1, 3-5. https://arxiv.org/abs/2412.10848
Zheng et al. (2025), supplied PDF abstract and Figure 1. https://doi.org/10.1101/2025.03.03.25323240
Khan et al., GenEHR, supplied v4 posted October 24, 2026, pp. 1, 3-5. https://doi.org/10.64898/2026.09.09.26362676
Shmatko et al., Delphi-2M, supplied June 2024 preprint, abstract. https://doi.org/10.1101/2024.06.07.24308553
Pang et al., CEHR-BERT: https://proceedings.mlr.press/v158/pang21a.html
Guo et al.: https://arxiv.org/abs/2603.15644