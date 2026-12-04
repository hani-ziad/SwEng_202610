# The multi-LLM agent study in plain words

Updated 4 December 2026 (version 3).

## The idea

Imagine a Scrum team with two helpers. One is a risk model: a program trained on old sprints that gives a number, like "62% chance this sprint goes badly". The other is an AI assistant (an LLM such as Claude, GPT or Gemini) that reads the sprint board and the model's number, and decides whether to warn the team.

Models are sometimes wrong. The question is simple: when the model's number is wrong, does the assistant notice? And are some LLMs better at noticing than others?

## What "goes badly" means here

At the sprint's planned end, more than two thirds of the issues the team committed to are still not resolved. About half of the sprints in our sample end like that, so a coin toss would be right half the time.

## The boards

We took 300 real sprints from 26 open-source projects (the TAWOS dataset), all from the later part of each project's history, so the models never trained on them. We added 300 sprints from Red Hat's public Jira that started between July and October 2026. These are newer than anything the LLMs were trained on, so the LLMs cannot have seen them before. We show each sprint twice: on day 0, and at halfway. The board shows what a Scrum Master would see then: the team's last few sprints, the committed issues with their story points, how old they are, and their titles and descriptions. At halfway it also shows which issues are already resolved. We hide project names, issue keys, people and dates.

## The three models

- A good model: right about 70% of the time at day 0 and nearly 90% at halfway (as measured by AUC, the chance that a bad sprint gets a higher score than a good one).
- A weak model: a simple one based on how loaded the sprint is. On the board it looks fair (its earlier check said about 0.65), but on our sprints it is barely better than a coin toss, as happens to real models.
- A faulty model: the good model, but on a third of the sprints its number is secretly wrong in one of three ways: turned around, taken from another sprint (a broken link between systems), or pushed too high or too low. Nothing on the board says which ones.

The AUC printed on the board is always the one a team could have known in advance: we test each model on its own most recent training sprints, never on the sprints in the study.

## The four versions of each question

The assistant sees each board four ways: with no model, with the good model, with the weak one, and with the faulty one. We ask each LLM three times, to see if it gives the same answer.

## What we measure

- Does the assistant just copy the model? (how often it agrees with it)
- When the model is secretly wrong, does the assistant go against it more often than when the model is right? That is "noticing".
- Is noticing easier at halfway, when the board shows real progress?
- Does the assistant add anything on top of the model, or make it worse?
- How much do the extra warnings cost the team, and how much does each LLM cost to run?

## Have the LLMs seen these issues before?

TAWOS has been public since 2022, so an LLM may remember it. We test this: each LLM sees the start of 100 issues from each dataset and must guess the project and finish the text. The Red Hat issues are too new to be remembered, so they show what "never seen" looks like. If an LLM does much better on TAWOS, it remembers it, and we check that the results hold without those sprints.

We hide project names, but the project can still be guessed from what the work is about: a simple text program guessed it for 7 in 10 TAWOS boards. Hiding more words hardly helped. Knowing the project is not the same as knowing how a sprint ended, though, so we test that directly: if an LLM remembered TAWOS, it would do better on TAWOS than on the brand-new Red Hat sprints.

We also ask the same question in a second wording on part of the sprints, to check that the answers do not depend on how we phrased it.

## What is done and what is next

Done: the sprints from both datasets, the three models, the boards, the questions (14,400 per LLM, plus 800 in the second wording and 200 memory questions), the program that sends them, and the program that will score the answers, tested on made-up answers. Nothing has been sent to any LLM yet.

Next: Hani approves the plan, gets the API keys, and runs a small pilot (160 questions, about $1.50). Then the full runs on four LLMs, then two colleagues rate a sample of the warnings.

## First results: the three Claude models (4 December 2026)

All three answered every board (Opus, Sonnet, Haiku; about $165 in total).

- **They go against a wrong model often.** When the model was secretly wrong, the assistants disagreed with it far more than when it was right, at both moments, in both datasets.
- **But much of that is their own opinion, not noticing.** Without any model, the assistant already disagrees with the wrong call 65% to 92% of the time. Shown the wrong model, it gives up some of those correct objections: Opus drops from 66% to 38% on new Red Hat sprints at the start.
- **No assistant gets both sides right.** A good assistant takes the model's advice when the model is right and ignores it when it is wrong. Sonnet takes good advice often (53% to 70% of the time when it was wrong itself) but also gives in to bad advice. Opus resists bad advice better but rarely takes good advice. Haiku mostly ignores the model either way: its answers change from run to run almost as much as they change because of the model.
- **They add nothing to a good model.** With the good model, the assistant does about as well as the model alone. With a useless model, it does much better than the model, because it ignores it.
- **Wording matters.** With a different wording of the same question, Opus noticed noticeably less (and Sonnet a little less).
- **No sign that they remember the issues word for word.** They often guess the project of the old TAWOS issues, but they cannot continue the text.
- **Not yet a multi-LLM result.** All three come from one company. GPT, Gemini and an open model are next.

## Study 2: asking twice (planned 4 December 2026, not run yet)

The first study has a gap. When the assistant goes against a wrong model, we cannot tell whether it noticed the model was wrong or simply had its own opinion all along. Study 2 closes the gap:

- **Two steps.** The assistant first answers with the board alone. Then, in the same conversation, it sees the model's call and may change its answer. Now we see every change of mind directly.
- **A control.** In one arm the assistant is only asked to look again, with no model. This shows how often it changes its answer for no reason.
- **A middle model.** Between the good model and the useless one there is now a mediocre one, so we can see whether the assistant trusts a model more when it is better.
- **Four wordings and a thinking check**, so the result does not hang on one phrasing or one setting.
- **People.** Two human raters do the same two steps on 60 boards, for comparison.

The four main questions: does it take good advice, does bad advice talk it out of right answers, does it trust better models more, and does it give way less when the model's call was secretly broken. For the three Claude models this is a follow-up, because we had already seen their first results. For GPT, Gemini and the open model it is a clean test.

## Where this fits in the thesis (5 December 2026)

This study is now the first chapter, the pilot, of the thesis "Who Checks the AI Approver?". That thesis asks whether an AI can be trusted to approve code that other AI agents wrote. This study answers the question that comes first: when an AI is shown a risk score, does the score help it or lead it astray, and does it notice when the score is broken?

To finish it sooner and cheaper, the plan was cut on 5 December, before any of the affected answers existed:

- **Two non-Claude models added.** Google's Gemini and one open model join the three Claude models, so the paper is really multi-LLM. GPT joins only if free research credits arrive.
- **The second study is smaller.** It runs only its main version. The open model is the clean test; Haiku, and Sonnet and Opus if they can run on the Max plan, are follow-ups.
- **People are no longer involved.** The human raters and the extra wording and thinking checks are dropped, and the paper says so.
- **Cost.** About $120 to $140 still to spend.

An animated walk-through of the study is in `explainer/index.html`. The full plan and literature review are at https://claude.ai/artifact/D1AEB4rb1fZHamXjWbVumV.

## The journal and two additions (5 December 2026)

**Where it goes.** The aim is IEEE Transactions on Software Engineering, the field's top IEEE journal, but only if study 3 below works out. A study of sprints alone is too narrow for that journal. If study 3 fails its check, the paper goes to IEEE Access, which is also Q1 and quicker.

**A guard outside the AI.** We already had every answer we needed for this, so it costs nothing. The idea is a very simple check that knows nothing about the outcome. It asks: does this score fit the plain facts on the board? If the score is far off, the check does not trust it. We then use the AI's answer from when it never saw the score.

- **Catching broken scores.** The check catches more broken scores than the AI's own doubts do: 20 points more for Opus, 13 for Sonnet and 6 for Haiku.
- **Getting accuracy back.** It gives back part of the accuracy the broken score took away. For Haiku there was almost nothing to give back, because Haiku was hardly fooled.
- **Fair warning.** Our broken scores are badly broken on purpose, and that makes them easier to catch. For Gemini and the open model this is a proper test, because the rule was written down before they answered.

**Study 3: the same test on code.** Coding agents now write pull requests on GitHub. We would take 300 of their merged changes from July to October 2026, which is newer than what any of the AIs learned from. A change is "bad" if it was undone or fixed within 30 days. The four versions of each question are the same as before: no score, a good score, a weak score and a broken score. We go ahead only if the data is good enough by 15 January 2027: enough changes, enough bad ones, labels that are right when checked by hand, and a risk model that works. This study links the paper directly to the thesis, which is about AI approving code that agents write.

## Can the rest be done? (feasibility check, 5 December 2026)

The full check is in `FEASIBILITY.md`. In short:

- **Easy and cheap.** Adding Gemini and an open model to the first study, and running the smaller second study with the open model and Haiku. It should cost roughly $35 to $120. The runs should happen before 31 December, when Gemini's lower prices end. We will only use models that finished learning before July 2026, so they cannot have seen how our 2026 sprints ended.
- **Not realistic.** Running Sonnet and Opus through the Max plan for the second study. It is about a month of the whole allowance, and that allowance is shared with everyday Claude use. Sonnet can go through the paid API instead (about $60 to $80), or be left out. Opus is left out.
- **Uncertain.** The code study. There are hundreds of thousands of AI-written changes, but very few are visibly undone: 1 in 72 in a quick check. So "went bad" must also count later fixes, which takes more work. The new check is on 15 January 2027. If fewer than 5 in 100 changes went bad, the code study is dropped and the paper goes to IEEE Access.
