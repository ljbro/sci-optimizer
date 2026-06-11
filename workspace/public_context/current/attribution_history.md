# Rejected-Run Attribution History

- Current baseline: `run_000016`
- Records: `2`
- Hidden old-baseline records: `0`

## run_000018 vs run_000016

- Selected proposal: `P001` Numeric candidate evidence arbitration
- Train delta: `{}`
- Primary cause: The candidate did not beat the accepted baseline because the new numeric arbitrator almost never changed submitted answers, while the observed train movement was dominated by rerun variation and route churn in existing formula, dense-formula, direct-chat, and numeric paths.
- Causal confidence: `high`
- Salvage decision: `do_not_salvage`
- Report: `workspace/runs/run_000018/analysis/attribution_public.json`

Positive slices:

- Superconductivity topic: Seed improved by +2.70 with accuracy unchanged, but traces show zero numeric_candidate_arbitrator activations in this topic.
- Activated arbitrator fallback rows: Among 10 activated fallback rows, one row improved and two regressed, but all had replacement_used=false and chosen_route=baseline_numeric_solver; aggregate movement was zero.

Negative slices:

- Magnetism topic: Seed fell by -6.98 and accuracy by -9.09 with no arbitrator activation; route counts shifted among formula_evidence, dense_formula_backoff, and direct_chat.
- Semiconductors topic: Seed fell by -5.12 and accuracy by -6.06. The arbitrator activated 10 times but fell back 9 times, and its only replacement was score-neutral.
- Numeric answer type: Numeric average score fell from 39.00 to 28.33. The active arbitrator subset netted zero, so the numeric loss was not caused by successful replacements.
- Others topic: Seed fell by -4.42 despite one activated fallback row improving; the topic had broader direct_chat and dense_formula_backoff regressions outside the new mechanism.
- Theoretical Foundations topic: Seed fell by -3.91 with zero arbitrator activation; movement came from route/output changes in existing direct, dense, formula, and numeric paths.

## run_000017 vs run_000016

- Selected proposal: `P002` Direct fallback passage retrieval solver
- Train delta: `{}`
- Primary cause: The candidate added a broad final-fallback passage retrieval path, but public traces show it almost always declined or failed validation and rarely changed submitted answers. The only score-moving accepted direct-passage output was negative, while most topic movement came from unchanged helper or fallback chat variability.
- Causal confidence: `high`
- Salvage decision: `do_not_salvage`
- Report: `workspace/runs/run_000017/analysis/attribution_public.json`

Positive slices:

- Superconductivity aggregate topic movement: Superconductivity improved from 62.02 to 77.14 seed and from 56.25 to 75.0 acc, with four improved records and no regressions. Trace routing shows those improvements came from formula_evidence or baseline direct_chat fallback paths; direct_passage_retrieval either was not considered or declined before fallback.

Negative slices:

- Magnetism: Magnetism fell from 79.22 to 63.19 seed and from 72.73 to 57.58 acc. Six records regressed and one improved; four regressed records had direct-passage activation followed by selection_declined, and two were on paths where the new helper was not considered.
- Accepted direct-passage helper outputs: Only two training records used the new helper. Their average score delta was -24.44; one accepted helper answer regressed to zero while the other preserved an already-correct score.
- Activated direct-passage fallback records: Sixty-two records activated direct_passage_retrieval but then fell back to the old direct-chat path. These had 8 regressions, 3 improvements, and 51 unchanged scores; selection_declined accounted for 55 of the fallback activations.
- Expression and numeric records outside accepted direct-passage use: Expression records fell by 7.12 average score points and numeric records fell by 3.33. Most changed records in these answer types were routed through unchanged formula, dense-formula, numeric, or direct-chat fallback paths.
