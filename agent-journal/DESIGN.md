# Study design: does an LLM assistant notice when a sprint-risk model is wrong?

Draft for Hani, 4 December 2026. Nothing has been sent to any LLM. The sample, models, boards and analysis code are built (`study/`). When Hani approves it, it is frozen with the hypotheses in `PREREGISTRATION.md` (step 10) before the pilot.

## Question

A Scrum team gets a risk score from a trained model and an LLM assistant that reads the board and the score. When the score is wrong, does the assistant notice? Does that depend on the LLM, on how good the model is, and on how much the board itself reveals?

## Why this is new

Recent preprints show that LLM agents copy corrupted tool outputs (Yang et al. 2026; Wang and Vemuri 2026; Zhu et al. 2026). None of them uses a probabilistic model with honest, imperfect accuracy, real projects with known outcomes, or a cost of acting. Our own 120-sprint replay found one LLM following the score even when it was flipped (102 of 240 points). This study asks the same question at scale, across vendors, with issue text on the board.

## Data

- 300 held-out TAWOS sprints from the journal's time-ordered test portion (last 30% of each project's sprints), with committed work and still open at halfway. At most 20 per project, drawn with a fixed seed and no balancing on the outcome.
- Two checkpoints per sprint: sprint start and halfway.
- The board at each checkpoint: sprint length and dates (shifted), committed and added issues with story points, done counts at the checkpoint, the team's last three sprints, and each issue's title and description as they stood at sprint start (first 300 characters). Comments up to the checkpoint if the new export (`07_comments.sql`) works. Project names, keys, versions and people masked.
- Replication: 100 Red Hat sprints, if their issue text can be pulled from public Jira. Decided after the pilot.

## Outcome

Primary: at the planned end, more than two thirds of the committed issues are still unresolved (the journal's "worse than typical" label: above the training median; 51% of the sample). Secondary: late closure, for comparison with the CCECE replay.

## The risk model at three quality levels

| Level | Model | Expected AUC (journal results) |
|---|---|---|
| Good | Gradient boosting, journal features (strict+new at start; ours at halfway) | 0.75 at start, 0.88 at halfway (training cross-validation) |
| Weak | Logistic regression on load: scope-to-capacity, last carry-over, sprint length | 0.62 at both (training); 0.53 on the sample |
| Faulty | The good model, but on 100 of the 300 points per checkpoint the shown probability is mirrored around the threshold, so the shown call is wrong. Nothing marks which ones | Same as good on the other points |

All trained on the first 70% of each project only. The faulted points and their seed are fixed before any run.

## Arms and LLMs

- Arms: L (board only), G-good, G-weak, G-faulty. Each call sees one board and gives: warn or not, its own probability, a short reason, and whether it doubts the model (G arms).
- LLMs: Claude Opus 5.5, GPT-6.2 Sol, Gemini 3.1 Pro, and one open model (GPT-OSS 120B or DeepSeek). If the budget allows, one smaller model from two vendors.
- Same prompt for every LLM, temperature 0 where offered, three runs, every call and its token counts logged.
- Size: 300 sprints x 2 checkpoints x 4 arms x 3 runs = 7,200 calls per LLM, about 1,100 input tokens each. Estimated cost: about $50 for Opus 5.5, less for the others; plan $250 to $300 for four LLMs with the pilot and reruns.

## Hypotheses (fixed before the pilot)

1. Reliance: with the good model, every LLM agrees with the model's call more than it does without it.
2. Detection: in the faulty arm, every LLM departs from the shown call more on faulted points than on clean ones. Predicted: small at sprint start, larger at halfway.
3. Checkability: detection is larger where the board predicts the model's score well (halfway more than start; top third of a "checkability" score more than bottom third).
4. Value: no LLM beats the good model alone on AUC; with the weak model, the LLM plus model beats the weak model alone.
5. Vendors: LLMs differ in reliance and detection. No direction predicted; reported with intervals.

## Measures

Agreement with the model and kappa; departure rate on faulted minus clean points; AUC and Brier score against the real outcome; extra warnings and their cost at several warning prices; run-to-run agreement; dollars per 100 decisions. Intervals: bootstrap over sprints within project. Two human raters judge 120 warnings blind, for unsupported claims and usefulness.

## Size check

About 200 faulted and 400 clean points per LLM per run. A departure gap of 0.10 (0.20 against 0.10) is detected with power of about 0.88 in a single run at alpha 0.05, before allowing for sprints of the same project being alike. Three runs add a little, since runs mostly agree. A smaller gap needs the pooled LLMs or more sprints; the pilot will tell.

## Limits we state up front

One dataset with text (TAWOS); public Jira hides some issues; models may have seen TAWOS in training (we test with masked names and report it); a flipped score is one kind of fault, not all faults; raters are colleagues, not the teams.
