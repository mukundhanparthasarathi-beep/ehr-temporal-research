# Five-minute PI walkthrough

1. **Question (45 seconds).** I want to test when elapsed time contains predictive information beyond event identity and chronological order. This is a controlled methodological demonstration, not a cancer-risk model.
2. **Design (60 seconds).** The same synthetic histories support three distinct label rules. Four models share patient splits. Two transformers match in architecture and nominal parameter count. A deliberately strong temporal baseline knows useful marker-specific features.
3. **Live example (60 seconds).** Open the gap task, change 5 days to 50 days, and compare predictions with the known oracle. Switch to order and reverse the markers. Explain failures as honestly as successes.
4. **Evidence (75 seconds).** Show the actual comparison table, seed variation, shuffled-label control and calibration curves. The three seeds vary training, not the cohort. Explain that a modest model may lose to an engineered baseline on a simple task.
5. **Next decision (60 seconds).** Ask whether observation-process robustness is valuable to the group's work, which authorized cohort/endpoint is feasible, and what evidence would justify a manuscript. Avoid claiming the architecture or ablation idea is unprecedented.

## Questions to be prepared for

- Why not just use logistic regression? That is exactly the comparator; the answer must come from the results and task complexity.
- Why synthetic data? It provides known information sufficiency, oracle probabilities and exact invariances without access or privacy barriers. It does not establish realism.
- Is this GenEHR? No. It is a small supervised encoder benchmark conceptually informed by the supplied papers.
- What is new? The candidate contribution is a rigorous audit of temporal information and observation-process transportability. Novelty is unconfirmed and requires a more comprehensive review.
- Why only eight epochs? A fixed CPU demonstration budget was chosen in advance. Underfitting is a limitation and a basis for a new validation-driven experiment, not a reason to tune on the existing test set.
- Does an input edit show causality? No. It shows sensitivity of a fitted predictor to controlled input changes.
