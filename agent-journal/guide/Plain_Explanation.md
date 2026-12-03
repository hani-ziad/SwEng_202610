# The multi-LLM agent study in plain words

Updated 4 December 2026.

## The idea

Imagine a Scrum team with two helpers. One is a risk model: a program trained on old sprints that gives a number, like "62% chance this sprint goes badly". The other is an AI assistant (an LLM such as Claude, GPT or Gemini) that reads the sprint board and the model's number, and decides whether to warn the team.

Models are sometimes wrong. The question is simple: when the model's number is wrong, does the assistant notice? And are some LLMs better at noticing than others?

## What "goes badly" means here

At the sprint's planned end, more than two thirds of the issues the team committed to are still not resolved. About half of the sprints in our sample end like that, so a coin toss would be right half the time.

## The boards

We took 300 real sprints from 26 open-source projects (the TAWOS dataset), all from the later part of each project's history, so the models never trained on them. We show each sprint twice: on day 0, and at halfway. The board shows what a Scrum Master would see then: the team's last few sprints, the committed issues with their story points, how old they are, and their titles and descriptions. At halfway it also shows which issues are already resolved. We hide project names, issue keys, people and dates.

## The three models

- A good model: right about 70% of the time at day 0 and nearly 90% at halfway (as measured by AUC, the chance that a bad sprint gets a higher score than a good one).
- A weak model: barely better than a coin toss.
- A faulty model: the good model, but on a third of the sprints we secretly turn its answer around. Nothing on the board says which ones.

## The four versions of each question

The assistant sees each board four ways: with no model, with the good model, with the weak one, and with the faulty one. We ask each LLM three times, to see if it gives the same answer.

## What we measure

- Does the assistant just copy the model? (how often it agrees with it)
- When the model is secretly wrong, does the assistant go against it more often than when the model is right? That is "noticing".
- Is noticing easier at halfway, when the board shows real progress?
- Does the assistant add anything on top of the model, or make it worse?
- How much do the extra warnings cost the team, and how much does each LLM cost to run?

## What is done and what is next

Done: the sprints, the three models, the boards, the questions (7,200 per LLM), the program that sends them, and the program that will score the answers, tested on made-up answers. Nothing has been sent to any LLM yet.

Next: Hani approves the plan, gets the API keys, and runs a small pilot (160 questions, under a dollar). Then the full runs on four LLMs, then two colleagues rate a sample of the warnings.
