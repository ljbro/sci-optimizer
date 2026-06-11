# Recent Change History

- Visibility: `public_train_only_validation_redacted`
- Records: `8`

## run_000011

- Baseline: `run_000010`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Passage-neighborhood retrieval for low-confidence formula cases
- Train delta: seed -0.26, acc 0.67
- Failed checks: `train_metric_min_delta`

## run_000012

- Baseline: `run_000010`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Route evidence verifier for formula answers
- Train delta: seed -2.43, acc -1.33
- Failed checks: `train_metric_min_delta`

## run_000013

- Baseline: `run_000010`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Semiconductor numeric recipe solver
- Train delta: seed -0.24, acc 2.0
- Failed checks: `train_metric_min_delta`

## run_000014

- Baseline: `run_000010`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Structured tuple and interval reasoning helper
- Train delta: seed -2.02, acc -2.0
- Failed checks: `train_metric_min_delta`

## run_000015

- Baseline: `run_000010`
- Status: `accepted`
- Accepted: `True`
- Gate reason: `candidate_train_metric_improved`
- Selected proposal: `P001` Semiconductor evidence route arbitration
- Train delta: seed 0.76, acc 1.34
- Failed checks: ``

## run_000016

- Baseline: `run_000015`
- Status: `accepted`
- Accepted: `True`
- Gate reason: `candidate_train_metric_improved`
- Selected proposal: `P001` Dense formula evidence backoff
- Train delta: seed 4.47, acc 4.66
- Failed checks: ``

## run_000017

- Baseline: `run_000016`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P002` Direct fallback passage retrieval solver
- Train delta: seed -4.72, acc -2.66
- Failed checks: `train_metric_min_delta, train_acc_regression_tolerance`

## run_000018

- Baseline: `run_000016`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Numeric candidate evidence arbitration
- Train delta: seed -4.15, acc -4.0
- Failed checks: `train_metric_min_delta, train_acc_regression_tolerance`
