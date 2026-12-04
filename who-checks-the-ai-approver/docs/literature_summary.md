# Literature summary (5 December 2026)

The full review, with every source, is at https://claude.ai/artifact/D1AEB4rb1fZHamXjWbVumV.

## Verdicts after two rounds

| Paper | Closest work | Gap left | Verdict |
|---|---|---|---|
| J2, selection | Lakkaraju et al., KDD 2017 (bail decisions); Nafis 2026, arXiv 2611.23287 (program repair bounds); CodeReviewBench, NeurIPS 2026 (debiases tool rankings among merged PRs only) | Missing outcomes of rejected PRs, in code review | high |
| J1, time | CodeReviewBench (live, scores comment uptake); ForecastBench; Song, Minku and Yao, EMSE 2023 (retrospective JIT evaluation is valid under waiting-time label noise) | Frozen approve-or-escalate verdicts scored on later reverts and fixes; LLM memorisation as the bias | medium-high |
| J3, guarantee | Wang and Simeone 2026, arXiv 2611.17059 (online risk control, delayed feedback); Shahini et al., MSR 2024 (conformal JIT); Abstain and Validate, ICSE-SEIP 2026 (no guarantee); CReST-DP, IEEE Access 2026 | Delayed, censored and selective labels together, for an agentic approver on real PRs | medium-high |
| Pilot | Kudum et al., arXiv 2608.02677 | Sprint domain, faulty scores, ask-twice design | medium |

## Facts to reuse

- AIDev v5: about 7.6M agent PRs, cutoff 31 March 2026, on Hugging Face.
- 79.27% of AIDev v5 agent PRs merge with no outside comment or review (arXiv 2610.12849).
- Only 35.7% of rejected agent PRs are clear agent failures (arXiv 2605.22534). A rejection is not a failure label.
- 90-day reverts: Codex 6.1%, Devin 14.5%, humans 11.5% (arXiv 2609.17598).
- Verified follow-up fix within 30 days: 3.68% of agent merges vs 2.34% of human merges (arXiv 2609.26847).
- SWE-Review: 167 false approvals and 105 false rejections in 1,384 PRs, scored on hidden tests, not post-merge outcomes (arXiv 2607.06065).
- Retrospective JIT evaluation stays valid: label noise costs about 2 to 3% at most (Song et al., EMSE 2023).

## Dropped ideas

- **Effect of adopting AI reviewers:** done (arXiv 2611.22793, 2607.13196; Wessel et al. 2020).
- **Conformal JIT defect prediction:** done (Shahini et al., MSR 2024).
- **Online delayed-feedback risk control alone:** done in ML (arXiv 2611.17059).
- **Same-vendor blind spots as a headline:** shown by Greptile; kept as a factor only.
