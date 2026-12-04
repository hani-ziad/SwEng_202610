# Who Checks the AI Approver? How to redo everything by hand

Last updated 5 December 2026. So far the workstream has a literature review and a plan. There is no data or code yet.

## 1. Literature search (round 1, 4 and 5 December 2026)

1. **Scopus.** Sign in through the university library. Use Advanced search with TITLE-ABS-KEY, limited to computer science. Run these themes and read every abstract:
   - agent-authored pull requests with revert, post-merge or follow-up fix;
   - LLM or agent code review with approve, merge decision or auto-merge;
   - defect prediction or risk score with LLM, agent, reliance or decision support;
   - "selective labels" or "selection bias" with code review, pull request or defect prediction (4 records on 5 Dec, none about code review).
2. **ACM Digital Library** full-text collection, 2024 to 2027, same themes. "selective labels" with code review or defect prediction gave 3 hits, all FAccT proceedings volumes.
3. **IEEE Xplore**, 2024 to 2027: "agentic pull requests", "auto-merged agentic pull requests", "LLM code review approval reverted".
4. **Google Scholar**, since 2025, signed in:
   - "selective labels" with code review, pull request or defect prediction;
   - reviewer leniency instrumental variable with code review;
   - LLM reviewer with agent-authored pull requests, reverted and follow-up fix;
   - forecasting pull requests with an LLM, live.
5. **arXiv and the web.** Search agent-PR fate, AI auto-approval, live forecasting benchmarks, conformal risk control with delayed feedback, and AI-reviewer adoption studies. Read the abstract and method of each close paper, not just the title.

## 2. Literature search (round 2, full texts, 5 December 2026)

1. **Scopus** (TITLE-ABS-KEY, computer science):
   - selection bias, survivorship bias, missing not at random, selective labels or counterfactual, each with pull request, code review or code change;
   - rejected, abandoned or unmerged PRs with "would have", counterfactual or label bias;
   - auto-merge with bots or agents and with failure (0 hits);
   - PU learning or label noise with JIT defect prediction;
   - time-aware JIT evaluation;
   - LLM contamination with defect prediction, code review or PRs;
   - conformal, risk control, selective classification or abstention with code review or defect prediction;
   - conformal with censoring or delayed feedback;
   - selective-labels methods with human decision-makers;
   - prospective or live LLM forecasting.
2. **IEEE Xplore** (2020 to 2027): eleven phrases, including "selective labels code review", "retrospective evaluation just-in-time defect prediction validity", "conformal defect prediction" and "abstention code review large language model".
3. **ACM** full text:
   - "selection bias" AND "merged pull requests" AND rejected or unmerged (only proceedings volumes);
   - Dependabot or Renovate with auto-merge and failure.
4. **Google Scholar:**
   - "selective labels" "pull requests" since 2023 (0 results);
   - conformal with code review, merge gate or PR, plus false approval or risk control.
5. **Papers read in full.** The ones that change the claims are listed in `docs/literature_summary.md`. Read them again before writing each paper.

## 3. Check every number

Open the paper itself (the arXiv HTML page) and search for the number. Example: Who Finishes the Job? (arXiv 2609.26847) reports 22.9% candidate and 4.5% verified follow-up fixes out of 4,505 merged agent PRs, and 3.68% vs 2.34% in the shared window.

## 4. First checks (not run yet)

1. **Full-label repositories.**
   - Load AIDev v5 from Hugging Face (`hf://datasets/hao-li/AIDev@v5`). The PR table is about 6.7 GB, so load only the columns you need.
   - Per repository, compute the share of agent PRs that were merged. Keep repositories at 99% or more with at least 20 agent PRs.
   - Count their reverts and verified follow-up fixes within 30 and 90 days.
2. **Cost pilot.** Run one agent review (approve or escalate, with and without the risk model as a tool) on 50 recent agent PRs through Claude Code on the Max plan. Record the share of the usage cap each review uses.
3. **Sample size.** To tell a 4% failure rate among approved PRs from 2% (alpha 0.05, power 0.8) needs about 1,140 merged PRs per arm. At 6% vs 3% it needs about 750; at 10% vs 5%, about 430.

## 5. Recheck novelty

Repeat sections 1 and 2 before each submission. J1 is the paper most at risk of being scooped.

## Link to the pilot (5 December 2026)

The pilot's guard is `agent-journal/study/guard.py` (run `python -m study.guard` from `agent-journal`). If the pilot's study 3 goes ahead, its PR pull (July to October 2026) can reuse the same GH Archive and GitHub API code as J1. Keep J1's live rounds at January 2027 or later so the two papers never score the same PRs.
