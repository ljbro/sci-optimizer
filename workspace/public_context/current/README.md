# Public Evidence Pack

This directory is the proposer-visible entry point for the current optimization round.
Read these files first, then inspect training artifacts only when needed.

## Start Here

1. Objective and gate summary: `workspace/public_context/current/objective.json`
2. Run index: `workspace/public_context/current/run_index.json`
3. Recent change history summary: `workspace/public_context/current/change_history.md`
4. Rejected-run attribution history: `workspace/public_context/current/attribution_history.md`
5. Mechanism family history and cooldowns: `workspace/public_context/current/family_history.json`
6. Local resources: `workspace/public_context/current/resources.json`
7. Artifact map: `workspace/public_context/current/artifact_map.json`

The JSON change-history detail is available at `workspace/public_context/current/change_history.json` if the markdown summary is not enough.
The JSON attribution detail is available at `workspace/public_context/current/attribution_history.json` for causal/salvage analysis of rejected runs.
Rejected-run attribution history is scoped to the current accepted best baseline; old-baseline attribution records remain on disk but are hidden from the current public context.

## Evidence Boundary

- Allowed: candidate code, accepted-best code, training dataset, training runs, public change evaluations, and the local RAG/BGE resources listed here.
- Forbidden: API keys, raw validation/test datasets, raw validation/test traces, private validation/test predictions, verifier prompt logs, and exact private validation metrics.
- Previous runs are evidence only. The candidate implementation always starts from the accepted best code.

## Proposal Guidance

- Submit distinct mechanisms, not near-duplicate variants of one answer-format fix.
- Submit exactly the requested number of proposals when the proposer prompt requests 3.
- The proposal tool requires at least two distinct intervention layers across the proposal set.
- The proposal tool also requires at least two distinct mechanism groups when three proposals are requested.
- The proposal tool allows answer-surface/finalizer/postprocess proposals, but tags them for extra scrutiny and cooldown tracking.
- Use `family_history.json` to avoid repeatedly proposing recently failed mechanism families or cooled-down mechanism groups.
- Use `attribution_history.json` to distinguish causal failures from noisy score movement and to identify narrow salvageable slices from rejected candidates.
- A proposal in a cooled-down family/group needs a genuinely independent source of correctness, not just narrower activation or surface cleanup.
- Cooled-down-family/group proposals must include `new_correctness_source`, `correctness_source_type`, `why_recent_failure_is_avoided`, and `why_not_surface_variant` in `expected_impact`.
- Finalizer proposals should be answer-type aware, bounded, traceable, and backed by a structured/formal validator or another credible correctness signal.
- Diversify proposal slots across mechanism groups such as retrieval grounding, reasoning/verification, answer selection, prompting, finalization, or execution reliability.
- Prefer mechanisms with plausible training SEED upside, held-out transfer, and measurable trace signals.
