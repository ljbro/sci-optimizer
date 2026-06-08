# Public Evidence Pack

This directory is the proposer-visible entry point for the current optimization round.
Read these files first, then inspect training artifacts only when needed.

## Start Here

1. Objective and gate summary: `workspace/public_context/current/objective.json`
2. Run index: `workspace/public_context/current/run_index.json`
3. Recent change history summary: `workspace/public_context/current/change_history.md`
4. Mechanism family history and cooldowns: `workspace/public_context/current/family_history.json`
5. Local resources: `workspace/public_context/current/resources.json`
6. Artifact map: `workspace/public_context/current/artifact_map.json`

The JSON change-history detail is available at `workspace/public_context/current/change_history.json` if the markdown summary is not enough.

## Evidence Boundary

- Allowed: candidate code, accepted-best code, training dataset, training runs, public change evaluations, and the local RAG/BGE resources listed here.
- Forbidden: API keys, raw validation/test datasets, raw validation/test traces, private validation/test predictions, verifier prompt logs, and exact private validation metrics.
- Previous runs are evidence only. The candidate implementation always starts from the accepted best code.

## Proposal Guidance

- Submit distinct mechanisms, not near-duplicate variants of one answer-format fix.
- Submit exactly the requested number of proposals when the proposer prompt requests 3.
- The proposal tool requires at least two distinct intervention layers across the proposal set.
- The proposal tool also requires at least two distinct mechanism groups when three proposals are requested.
- The proposal tool allows at most one answer-surface/finalizer/postprocess proposal per set.
- Use `family_history.json` to avoid repeatedly proposing recently failed mechanism families or cooled-down mechanism groups.
- A proposal in a cooled-down family/group needs a genuinely independent source of correctness, not just a narrower surface rule.
- Cooled-down-family/group proposals must include `new_correctness_source`, `correctness_source_type`, `why_recent_failure_is_avoided`, and `why_not_surface_variant` in `expected_impact`.
- Answer-surface/finalizer/postprocess proposals require an independent `correctness_source_type`; raw-answer source spans, regexes, and narrower activation are not enough.
- Prefer mechanisms with plausible training SEED upside, held-out transfer, and measurable trace signals.
