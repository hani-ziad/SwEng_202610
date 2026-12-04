# Who Checks the AI Approver? Measuring and Bounding the Errors of AI Code Approval for Agent-Written Changes

PhD thesis workstream of Hani AbuSharkh (UAEU, supervisor Dr Salah Bouktif). Started 5 December 2026.

## The question

Can an AI agent be trusted to approve code that other AI agents wrote? Companies already let AI approve code changes: Meta's RADAR, PyTorch GreenLight, Intercom and others. They report their own numbers. Nobody outside has measured how often such an approver lets through changes that later have to be reverted or fixed.

Two biases hide the true answer:

- **Time.** The model may have seen old pull requests, and what happened to them, during training.
- **Selection.** Outcomes exist only for merged code. Code that humans rejected never shows whether it would have failed.

## Plan: one pilot and three journal papers

| Paper | Question | Data | Novelty (5 Dec 2026) |
|---|---|---|---|
| Pilot | Does a risk score shown to an LLM help or hurt its decision, and can a check outside the LLM catch a broken score? | 600 sprints, the `agent-journal` folder; optional study 3 on 300 agent PRs from Jul to Oct 2026 | medium |
| J2, selection | How biased is evaluation on merged PRs, and how can it be corrected? | AIDev v5 agent PRs, reverts and verified fixes | high |
| J1, time | How much do tests on old data overstate AI approvers? | Monthly frozen rounds on new agent PRs from GH Archive | medium-high |
| J3, guarantee | Can a gate keep false approvals under a set limit with late, censored and selective labels? | J1's live stream and J2's full-label repositories | medium-high |

The pilot targets IEEE TSE if its study 3 passes a gate on 20 December 2026, otherwise IEEE Access. Its guard (a label-free check outside the LLM) is the simplest form of this thesis's question. Study 3 uses PRs from July to October 2026 and asks how an LLM uses a risk score; J1 scores live verdicts from January 2027 on. The windows do not overlap and no result is reused.

J2 starts now on existing data. J1's first live round is planned for January 2027. J3 builds on both.

## Status

- Literature review and two novelty checks done (Scopus, IEEE, ACM, Google Scholar, arXiv). Full review with sources: https://claude.ai/artifact/D1AEB4rb1fZHamXjWbVumV. Summary: `docs/literature_summary.md`.
- No data pulled and no code yet.
- First checks:
  1. Count the AIDev v5 repositories that merge more than 99% of agent PRs, with their revert and verified-fix counts. This is free.
  2. Price one agent review on 50 real PRs. Claude runs use the Max plan; only other vendors cost money (about $100 to $500 for the whole thesis).

## Folders

- `guide/Rebuild_Manual.md`: how to redo the literature search and the first checks by hand.
- `guide/Plain_Explanation.md`: the idea in plain words.
- `docs/literature_summary.md`: closest work and verdicts.
