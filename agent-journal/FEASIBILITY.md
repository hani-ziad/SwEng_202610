# Feasibility study: the multi-LLM agent journal (5 December 2026)

Question: can the rest of this paper be done, at what cost and by when, and what is most likely to fail? Every check below was run on 5 December 2026. Prices change, so check each vendor's page before paying.

## Verdict

| Part | Feasible? | Main reason |
|---|---|---|
| Study 1, Gemini and one open model | **High** | Batch APIs exist and are cheap. The binding rule: pick models whose training cut-off is before July 2026, or the Red Hat replication is lost |
| Guard (contribution 3) | **High** | Done. Reruns with no new calls |
| Study 2, open model and Haiku (API) | **High** | Same code as study 1; about $10 to $25 |
| Study 2, Sonnet and Opus on the Max plan | **Low** | 14,400 calls per model. The Max weekly limit is shared with all your other Claude use, so this would take weeks and block your normal work |
| Study 3, agent pull requests (needed for TSE) | **Medium-low** | Plenty of pull requests, but few of them visibly go bad, labels are slow to build, and 300 PRs are too few to test the guard |
| Paper to IEEE Access without study 3 | **High** | About 6 to 8 weeks of work after the runs |
| Paper to IEEE TSE with study 3 | **Medium-low** | Depends on the study 3 gate |

## Evidence

**1. Data for study 3 exists in volume.** GitHub search for merged PRs opened from 1 July to 31 October 2026 returned:
- **Copilot coding agent:** 174,734 PRs.
- **Devin:** 101,315 PRs.

Volume is not a limit, and the old gate of "1,500 PRs" was the wrong test.

**2. Few agent PRs visibly go bad.** I checked 72 merged Copilot PRs from 63 repositories, sampled across the four months. Only 1 had been reverted with GitHub's revert button, which is 1.4% (95% interval about 0.04% to 7.5%). Many of the repositories were personal or toy projects, for example a keyboard configuration.

So reverts alone cannot give 100 bad PRs without checking about 7,000 PRs. The label has to include fixes within 30 days, which means tracing which later commit changed the same lines. That tracing is noisy, so it needs the 50-PR hand check. The sample must also be limited to real projects, for example at least 100 stars, as AIDev-pop does.

**3. Power for study 3 (300 PRs, one third faulted, one checkpoint).** Each run has 100 faulted points against 200 clean ones.
- **Departure gap of 0.10 (0.20 against 0.10):** power 0.64 per run, about 0.98 pooled over three runs.
- **Detection (H2):** Study 1's effects were 0.40 to 0.57, so detection will show.
- **Guard benefit (G2):** In study 1 it was 0.02 to 0.03 AUC, with an interval of about ±0.01 on 1,200 points. On 300 points the interval doubles to about ±0.02, so G2 will probably **not** be significant in study 3.

Study 3 can confirm detection on code. It cannot confirm the guard's benefit unless it grows to about 1,000 PRs.

**4. Claude Code on the Max plan can run the study's prompts.** The tools allow it:
- `claude -p --system-prompt` replaces Claude Code's own instructions with ours;
- `--tools ""` turns all tools off;
- `--resume` continues the step-1 conversation.

The problem is the usage limit, not the tools. Max has a 5-hour limit and a weekly limit, and both are shared with claude.ai. At the advertised minimum of 225 short messages per 5 hours on Max 5x, 28,800 study 2 calls for Sonnet and Opus is about a month of the whole allowance.

**5. Costs, 5 December 2026.** Input runs to about 34 million tokens per LLM for study 1. The unknown is the hidden thinking tokens, which are billed as output.

| Run | Model class | Estimate |
|---|---|---|
| Study 1, Gemini | Flash class, batch ($0.375 in / $1.875 out per million, **until 31 Dec 2026**; doubles on 1 Jan 2027) | $20 to $35 |
| Study 1, Gemini | Pro class, batch ($1 to $2 in / $5 to $10 out) | $100 to $190 |
| Study 1, open model (OpenRouter) | DeepSeek Flash class ($0.02 / $0.20) to Kimi or DeepSeek Pro class ($0.13 to $0.25 / $4.40 to $8.80) | $2 to $60 |
| Study 2, open model and Haiku | API | $10 to $25 |
| Study 2, Sonnet | API batch, if moved off Max | about $60 to $80 |
| Study 3, open model | 3,600 calls of about 5,000 tokens | $3 to $15 |

Total with a Flash-class Gemini and Sonnet on the API: **about $100 to $215**. With a Pro-class Gemini: up to about $370.

**6. Training cut-off is the hidden constraint.** Several open models on OpenRouter were released from October to December 2026, for example DeepSeek V4.1 Flash (17 Oct) and Kimi K3.1 Pro (23 Oct). Their training data may reach past July 2026. If so, they may have seen how our Red Hat sprints (July to October 2026) ended. They may also have seen the study 3 PRs. Rule 6 of PREREGISTRATION_2.md already reports such a model on the sprints after its cut-off. But a cut-off after October leaves no clean sprints at all. **Pick models with a stated cut-off before July 2026.**

## What would make it fail, most likely first

1. **Study 3 labels.** Bad outcomes are rare (reverts 1.4%) and fix tracing is noisy. If fewer than 5% of PRs in starred repositories are bad, or hand-checked precision is under 0.8, there is no study 3, and so no TSE.
2. **A new LLM with a late cut-off.** Its results replicate nothing on Red Hat. This is avoided by the choice of model.
3. **Sonnet and Opus left out of study 2.** Then the study 2 claims rest on the open model and Haiku only. That is acceptable, because the open model was always the confirmatory LLM.
4. **Time.** You teach full-time. The plan below assumes about 8 to 10 hours a week from you, mostly running commands and checking labels.

## What to do (applied to the plan)

1. **Run study 1 for Gemini and the open model before 31 December**, while Flash pricing is at the introductory rate. Choose models with a cut-off before July 2026, and write each cut-off in `models.json` first.
2. **Study 2 for Sonnet: your decision.** Either move it to the API (about $60 to $80, same pipeline as study 1, clean) or drop it. Opus: drop it from study 2 either way. **Not changed in the preregistration until you decide.**
3. **New study 3 gate, moved to 15 January 2027.** It replaces the PR-count test. All of these must hold:
   - Sample PRs from repositories with at least 100 stars.
   - The bad rate (reverted or fixed within 30 days) is at least 5% in a pilot of 500 PRs.
   - Precision is at least 0.8 on 50 PRs checked by hand.
   - The good model's AUC is at least 0.65.
   - Study 3 is powered for detection (H2) only. The guard is reported as exploratory there, unless the sample can grow to about 1,000 PRs at the same cost, which it can for the open model.
4. **Timeline.**

   | Dates | Work |
   |---|---|
   | 6 to 31 Dec | Study 1 runs (Gemini, open model) and study 2 runs (open model, Haiku, Sonnet if approved) |
   | 2 to 15 Jan | Study 3 pilot and gate |
   | 15 Jan to 5 Feb | Study 3 runs, if the gate passes |
   | February | Writing |

   Submit to IEEE Access in early February without study 3, or to TSE in early March with it.

## How the checks were done

- **PR counts:** GitHub search API, `is:pr is:merged author:app/copilot-swe-agent created:2026-07-01..2026-10-31` (and `app/devin-ai-integration`).
- **Revert probe:** 12 PRs from each of six 10-day windows between July and October. For each, a search for `repo:<repo> is:pr "Reverts <repo>#<number>"`, run in the browser on 5 December 2026. The list is in the workstream note.
- **Prices:**
  - Gemini: ai.google.dev pricing pages.
  - OpenRouter: openrouter.ai/api/v1/models.
- **Claude Code flags:** code.claude.com CLI and headless docs.
- **Max limits:** support.claude.com Max plan usage article.
- **Power:** two-proportion arcsine test, alpha 0.05.
