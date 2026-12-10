Temporal Evidence Lab
<br/>A plain-language call guide

The question: <b>Does knowing the time between events help a model make a prediction?</b>

The whole project in a minute

Imagine two pretend people with the same recorded events. One has event A followed by B after 5 days. The other has A followed by B after 50 days. A model that only counts events sees the same thing. A model that reads the calendar can see a difference.

We create 5,000 pretend patient histories, invent a rule for their future answers, and train four methods to predict those answers. We change the rule to test counts, event order and elapsed time separately. Then we check the methods on patients they did not practice on.

The main finding: timing helps the transformer when the rule depends on timing. A simpler model supplied with carefully chosen timing features does even better and trains much faster.

What this accomplishes today

It is a controlled test of model behavior. Because we know the answer-generating rule, we can ask whether the model notices the right information and whether it changes its answer when we edit that information.

Why it could matter outside the demonstration

Future EHR research needs to decide which parts of a history are useful and whether complex models justify their cost. With authorized real records and proper validation, similar comparisons could help choose methods for predicting a defined disease outcome. This synthetic benchmark does not yet show that it detects cancer or helps patients.

How to use the presentation

<b>20-minute story:</b> present slides 1-19. Their suggested timings total about 22 minutes. Keep slides 20-27 for questions. For a 15-minute version, shorten the paper discussion and skip slide 16 unless asked. For a 30-minute call, allow time for the live example and discussion.

Every slide has speaker notes. Read them before the call and explain the ideas in your own words. This guide supports rehearsal; it does not establish understanding on your behalf. The code was built with AI assistance.


---


1. The data going in and the answer coming out

<b>Synthetic</b> means computer-generated and pretend. The histories contain 5-50 events. Codes range from 1 to 23. Code 0 only fills empty array slots. A is code 1. B is code 2. Codes 11 and 22 have no medical meaning.

Actual saved record: SYN-000031 | Days before prediction

Code 22 | 48.38

Code 11 | 37.85

Code 1 = A | 27.18

Code 2 = B | 25.39

Code 22 | 11.98

The A-B gap is about 1.79 days. The prediction cutoff is day 0. Every input event occurs before that cutoff. We store an invented future outcome after the cutoff, nominally at day 180. This is a simplified setup, without a realistic disease-onset or follow-up process.

Three different numbers to keep separate

Number | Meaning

Patient 0 or patient 199 | An index selecting a saved history. Not a risk score.

Outcome 0 or 1 | The invented answer: outcome absent or present.

Prediction 0.756 | The model estimates a 75.6% chance of outcome 1.

The known synthetic rule

In the gap task, a gap below 14 days gives an 80% chance of outcome 1. A longer gap gives a 10% chance. The generator randomly draws a 0 or 1 from that chance. An 80% chance can still produce outcome 0. This example happens to have outcome 1.

The rule supplies training answers. The transformer receives the past events and learns from examples. It never receives the known probability or future answer as an input feature. The simple temporal baseline does receive an explicit gap-below-14 feature.

Selecting a patient again retrieves the same saved history. It does not generate a new random patient. The dashboard exposes 200 of the 750 test patients.


---


2. What we train and what we test

Task = problem | Condition giving 80%, otherwise 10%

Frequency | Code 3 occurs at least twice.

Order | A occurs before B.

Gap | A and B are less than 14 days apart.

Shuffled control | Gap labels are shuffled within each split. No reliable rule remains.

We reuse the histories across tasks but change their labels. Each task gets separately fitted models. Frequency is a task, not the name of the best model.

Model = method | Information it can use

Counts LR | Counts of each code. LR means logistic regression.

Temporal LR | Counts and hand-built temporal features, including the exact rule features.

Order transformer | Event codes and their sequence positions.

Time transformer | Codes, positions, elapsed gaps and time to the cutoff.

Learning, in plain language

This is <b>supervised binary classification</b>: learn from examples with two possible answer labels. PyTorch builds the transformer, compares its predictions with training answers, and adjusts its weights to reduce error. The prediction is a probability. The error measure is binary cross entropy, where lower is better. Scikit-learn trains the two logistic regression models.

<b>One epoch</b> is one pass through all 3,500 training patients. Training uses batches of 128 and runs for 8 epochs. The 750 validation patients help choose the best checkpoint. The 750 test patients measure final performance after that choice.

<b>Fixed split</b> means the same patients stay in the same groups. <b>Seeds 17, 29 and 43</b> change the random start and training shuffle. They repeat fitting on the same data. Four tasks times four models times three seeds equals <b>48 fitted runs</b>.

A held-out synthetic patient is a pretend patient excluded from training. The dashboard uses saved fitted models and averages their three probabilities. Moving its controls runs predictions, not new training.


---


3. What the results actually say

Test AUROC | Counts LR | Temporal LR | Order TF | Time TF

Frequency | 0.856 | 0.862 | 0.860 | 0.861

Order | 0.497 | 0.857 | 0.839 | 0.844

Gap | 0.494 | 0.862 | 0.495 | 0.789

Shuffled | 0.478 | 0.498 | 0.501 | 0.502

These are means across three fitting seeds. TF means transformer. Each row is a different task. Read across a row to compare methods. On frequency, all methods work. On order, methods that see order work. On gap, timing methods work. On shuffled labels, all remain near chance.

The gap task, in numbers

Model | AUROC | AUPRC | Brier | Fit sec.

Counts LR | 0.494 | 0.455 | 0.250 | 0.019

Temporal LR | 0.862 | 0.788 | 0.128 | 0.090

Order TF | 0.495 | 0.467 | 0.249 | 17.031

Time TF | 0.789 | 0.754 | 0.189 | 16.974

<b>AUROC:</b> how well predictions rank outcome-1 patients above outcome-0 patients. Higher is better. 0.5 is chance-like ranking, not 50% accuracy.

<b>AUPRC:</b> the code reports average precision, a summary of finding positives while limiting false flags. Higher is better. Its reference level depends on how common outcome 1 is. The gap test set has 46.3% positives.

<b>Brier:</b> average squared difference between the predicted probability and the 0-or-1 answer. Lower is better. If the model predicts 0.8 and the answer is 1, that patient contributes (0.8 - 1)<super>2</super> = 0.04.

<b>Fit seconds:</b> time spent fitting and validating that model run. It is not prediction time or total project development time.

The temporal baseline wins here partly because it receives the designed rule features. This is a strong reference, not proof that simple models always win. The time transformer has substantial seed variability: gap AUROC 0.789 with standard deviation 0.048.


---


4. How to read every graph

Model comparison bars

Each panel is a task. Each colored bar is a model. The height is its average test AUROC. Higher means better ranking. A bar around 0.5 means chance-like ranking on that task. In the original dashboard, black whiskers show standard deviation across the three seeds, not uncertainty across hospitals.

ROC curve: positives found versus false alarms

Move across different probability cutoffs for flagging patients. The vertical axis counts the share of outcome-1 patients found. The horizontal axis counts the share of outcome-0 patients wrongly flagged. Toward the top-left is better. The diagonal is chance-like ranking.

Precision-recall curve: how useful are the flags?

<b>Recall:</b> of all outcome-1 patients, how many did we find? <b>Precision:</b> of everyone we flagged, how many actually had outcome 1? The dashed baseline reflects prevalence. For this gap test set it is 0.463, not 0.5.

Calibration curve: can we trust the size of a probability?

Group patients with similar predictions. If a group has average prediction 0.8, about 80% should have outcome 1 for good calibration. The diagonal shows ideal agreement. A point below it means the model predicts too high a probability in that group. A good AUROC does not guarantee calibration.

Training behavior: does practice help on unseen examples?

The horizontal axis is epoch. The vertical axis is binary cross entropy, so lower is better. Dashed lines show training patients, the practice set. Solid lines show validation patients, the checkup set. Improvement on both suggests useful learning. Training improving while validation worsens can signal overfitting.

On the gap task, the time model improves on validation patients while the order model stays near chance or worsens. The best validation checkpoint is saved. The training curves do not use test patients.

Which results are being shown?

The comparison table averages three fits. The ROC, precision-recall, calibration and training example plots use seed 17. The patient-edit demo averages predictions from all three fits. These summaries answer different questions and need not have identical numbers.


---


5. The papers and the lessons to explain

Med-BERT: representation learning before the final task

The paper pretrains contextual representations from structured EHRs and adapts them for disease prediction. The idea is that earlier learning can help later tasks with fewer labels. Our model learns event embeddings, but trains from scratch. We have not tested pretraining or loaded Med-BERT weights.

Foresight 2: a timeline depends on how inputs are built

The supplied paper extracts biomedical concepts from MIMIC-III clinical notes, creates contextualized timelines, and fine-tunes LLMs for forecasting. It teaches that data preparation is part of the modeling method. Our data already consist of clean event codes. We do not extract clinical text or train an LLM.

Zheng et al.: a risk score needs an outcome and a horizon

The paper combines diagnosis and medication sequences to predict pancreatic cancer at 6, 12 and 36 months. The lesson is to define what will happen and by when, and test whether additional event types help. Our target is one invented binary outcome at a nominal future day, not pancreatic cancer.

GenEHR: elapsed time and diagnostic workup matter

The supplied v4 models multimodal EHR histories and irregular visit gaps using RATE, a digit-based time encoding, then adapts the generative representation for cancer risk. Our continuous time features test a simpler timing question. They are not RATE. The paper excludes events within three months before cancer diagnosis to reduce information from diagnostic workup. A timestamp before diagnosis alone does not guarantee a useful early forecast.

Delphi-2M: forecasting a disease path is a broader task

The supplied preprint models temporal progression and competing disease events, generates trajectories, and evaluates outside its training cohort. Our binary classifier predicts one probability. We do not model competing risks, generate trajectories or validate in another health system.

<b>A useful explanation:</b> "These papers motivated the ingredients I wanted to examine. My smaller experiment asks which information the model needs under known rules. It does not reproduce their full methods or compare synthetic scores against their clinical performance."


---


6. Questions Moshir may ask

<b>Why use fake patients?</b> Because the rule is known. We can test whether a model learns the intended signal before interpreting results on complicated real records.

<b>If you already know the rule, why train anything?</b> The rule is an experimental control. The goal is to test learning and model behavior, not discover this deliberately invented rule as a medical fact.

<b>Why did the simpler model win?</b> We handed it useful temporal summaries and the exact rule indicators. The transformer had to learn from sequences. A harder next test should include general temporal features without those privileged indicators.

<b>Is the model really using the gap?</b> It uses time information, but the current input and intervention also involve recency. Separate gap-only and recency-only experiments are needed to isolate them.

<b>Are three seeds three independent studies?</b> No. They measure fitting variation on one cohort and split. Fresh generated cohorts and real external validation answer broader questions.

<b>Does the shuffled control prove there is no leakage?</b> No. Chance-like scores are reassuring, alongside patient separation and cutoff checks, but do not prove every possible leakage path is absent.

<b>What is new here?</b> Novelty is not established. Temporal encoding and ablation studies have prior art. A possible extension is testing disease timing separately from how often care is recorded.

<b>Can it detect cancer now?</b> No. The outcomes and event codes are invented. A clinical study needs authorized data, a defined outcome and horizon, and appropriate validation.

<b>Did you build this without assistance?</b> The implementation was built with AI assistance. Explain what you personally understand, verified and changed. Do not claim independent authorship of work you have not done.

<b>What would you do next?</b> First separate gap and recency, remove privileged baseline features, and test fresh synthetic cohorts. With the PI, choose a focused question and audit related work before planning a real-EHR study.


---


7. A two-minute demonstration in VS Code

Open the existing <b>ehr-temporal-research</b> folder in VS Code. Choose <b>Terminal &gt; New Terminal</b> and use PowerShell. The command below assumes the terminal is in that project folder, inside this workspace's outputs folder.

& "..\..\work\.venv\Scripts\python.exe" -m src.terminal_demo `
  --scenario gap --patient 0

This loads saved models. It performs inference only, so it does not train again. It compares five-day and fifty-day versions of patient SYN-000000 with the same event codes and counts.

Actual output | 5-day gap | 50-day gap

Counts LR | 0.474 | 0.474

Temporal LR | 0.780 | 0.127

Order transformer | 0.474 | 0.474

Time transformer | 0.756 | 0.352

Known synthetic probability | 0.800 | 0.100

What to say as the output appears

"The count and order models see identical information in these two versions, so their predictions stay the same. The time models can see a difference and their probabilities drop. That agrees with the direction of the invented rule. The rule-informed simple model responds more closely here."

"This edit also shifts some earlier timestamps and changes recency. It is a model sensitivity test, not proof that changing an interval causes a health outcome."

If you use the dashboard instead

Choose the gap task and patient 0. Leave swap off. Enable <b>Change marker-pair interval</b>. Compare 5 and 50 days. If the checkbox is off, the slider is ignored. <b>Fitted seeds</b> are already trained model instances, not new patients.

Call pacing

About 4 minutes: motivation and papers. About 7 minutes: data, labels, models and training. About 7 minutes: results and patient edit. About 4 minutes: limitations and next study. Keep the remaining time for questions. If a live command fails, slide 15 contains the same verified output.


---


8. Sources and useful places in the project

Paper summaries use the supplied local PDF versions. The preprint versions should be identified as such. No paper result is presented as a result of this prototype.

<b>Rasmy et al. (2021), Med-BERT</b><br/><link href="https://doi.org/10.1038/s41746-021-00455-y" color="#087F79">https://doi.org/10.1038/s41746-021-00455-y</link><br/>Abstract and methods: structured-EHR pretraining and adaptation.

<b>Kraljevic et al. (2024), Foresight 2</b><br/><link href="https://arxiv.org/abs/2412.10848" color="#087F79">https://arxiv.org/abs/2412.10848</link><br/>Supplied PDF pp. 1 and 3-5: concepts from notes and patient timelines.

<b>Zheng et al. (2025), pancreatic cancer prediction</b><br/><link href="https://doi.org/10.1101/2025.03.03.25323240" color="#087F79">https://doi.org/10.1101/2025.03.03.25323240</link><br/>Supplied preprint abstract and Figure 1: diagnosis/medication input and forecast horizons.

<b>Khan et al., GenEHR, supplied v4 (October 2026)</b><br/><link href="https://doi.org/10.64898/2026.09.09.26362676" color="#087F79">https://doi.org/10.64898/2026.09.09.26362676</link><br/>Supplied preprint pp. 1 and 3-5: irregular intervals, RATE and supervised adaptation.

<b>Shmatko et al., Delphi-2M, supplied 2024 preprint</b><br/><link href="https://doi.org/10.1101/2024.06.07.24308553" color="#087F79">https://doi.org/10.1101/2024.06.07.24308553</link><br/>Abstract: competing disease events, trajectories and external validation.

Prior art to discuss before a novelty claim

CEHR-BERT already studies temporal representations: <link href="https://proceedings.mlr.press/v158/pang21a.html" color="#087F79">Pang et al., 2021</link>. A 2026 tokenization study considers event and time encodings and workflow annotation: <link href="https://arxiv.org/abs/2603.15644" color="#087F79">Guo et al., arXiv:2603.15644</link>. The existing project literature audit is targeted, not a systematic review. The proposed extension needs a deeper review.

Files to open when asked how it works

Within the project folder | What it explains

src/generate_data.py | Histories and known answer rules

src/dataset.py and src/models.py | Input features and PyTorch architecture

src/train.py and src/experiments.py | Training, seeds and the patient split

results/tables/comparison.csv | Saved aggregate metrics

src/terminal_demo.py | The demonstration without a dashboard

The Python source files end in <b>.py</b>. Files ending in <b>.pyc</b> are compiled caches and are not the source to read. Local results were generated by the existing CPU experiment, not by the presentation.