# Recent Change History

- Visibility: `public_train_only_validation_redacted`
- Records: `6`

## run_000002

- Baseline: `run_000001`
- Status: `accepted`
- Accepted: `True`
- Gate reason: `candidate_train_metric_improved`
- Selected proposal: `P001` Hybrid RAG Formula Grounding
- Train delta: seed 6.21, acc 4.0
- Failed checks: ``

## run_000005

- Baseline: `run_000002`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Unit-Aware Numeric Recompute
- Train delta: seed -1.61, acc -0.67
- Failed checks: `train_metric_min_delta`

## run_000006

- Baseline: `run_000002`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Classical EM Retrieval Abstention
- Train delta: seed -3.77, acc -3.33
- Failed checks: `train_metric_min_delta, train_acc_regression_tolerance`

## run_000007

- Baseline: `run_000002`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Classical EM Evidence Shape Repair
- Train delta: seed -2.92, acc -2.67
- Failed checks: `train_metric_min_delta, train_acc_regression_tolerance`

## run_000008

- Baseline: `run_000002`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P003` Multi-Object Slot Solver
- Train delta: seed -4.2, acc -3.33
- Failed checks: `train_metric_min_delta, train_acc_regression_tolerance`

## run_000009

- Baseline: `run_000002`
- Status: `rejected`
- Accepted: `False`
- Gate reason: `train_metric_min_delta`
- Selected proposal: `P001` Semiconductor Numeric Template Calculator
- Train delta: seed -4.22, acc -4.0
- Failed checks: `train_metric_min_delta, train_acc_regression_tolerance`
