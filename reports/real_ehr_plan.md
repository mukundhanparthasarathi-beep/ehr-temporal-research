# From synthetic evidence to authorized EHR research

## Decision gate with the PI

Choose one endpoint and one accessible dataset, with a scientific question about temporal information. The present application is not a clinical application and has no patient upload path. No institutional credentials, restricted datasets or real patient records were requested or downloaded.

## Cohort and target protocol

Specify an index date independently of future outcomes; inclusion ages; minimum lookback/observable history; incident versus prevalent cancer; exclusion/washout period; and a fixed prediction horizon (for example 12 months, subject to PI review). Distinguish registry-confirmed cancer from billing codes. Record the outcome ascertainment source and whether follow-up is sufficient. Handle loss to follow-up and death with an explicit censoring/competing-risk strategy rather than silently labeling all unobserved outcomes negative. Document controls and any case-control sampling, which changes calibration and precision.

## Governance and extraction

Obtain the institution's applicable IRB determination, data-use agreement, training and approved computing access. Keep data inside approved infrastructure. Use minimal structured fields with a stable patient identifier, concept, event timestamp, index date, follow-up and outcome. Fit the vocabulary and preprocessing only on training data. Audit duplicate persons across encounters/sites, timestamp granularity, unknown concepts and codes that directly reveal the target. Define same-day event ordering explicitly; test sensitivity to arbitrary ordering.

## Validation design

Use patient-level separation, a calendar-time holdout and, if authorized, an external health-system holdout. Prespecify hyperparameter selection and thresholds. Include counts, recency/window features and utilization-only baselines. Audit near-diagnosis windows and progressively longer exclusion gaps to distinguish early risk from diagnostic-workup signals. Report AUROC, AP relative to prevalence, calibration intercept/slope, Brier score, sensitivity/specificity, PPV at a reviewable workload and decision-curve analysis where clinically justified. Estimate uncertainty with patient or cluster bootstrap appropriate to the data. Estimate needed sample size from outcome counts and precision targets before promising feasibility.

## Bias and robustness

Evaluate availability and performance across relevant demographic groups, sites and observation densities with denominators and uncertainty. Do not read a small subgroup's apparent difference as proof of bias or fairness. Compare temporal encodings under missing events, date coarsening, shifted utilization and competing outcomes. Input perturbations test model behavior, not clinical causal effects.

## Two-week continuation

Days 1-3: PI review of the synthetic results, failure cases and endpoint/data feasibility. Days 4-7: broader prior-work review, preregistered protocol draft, generator replications and simpler sequence baselines. Days 8-10: observation-process stress generator and count-preserving consistency analysis. Days 11-14: internal review, data-access proposal and compute budget. Real-data extraction begins only after authorization. Optional masked-event pretraining follows a stable, well-tested baseline study.
