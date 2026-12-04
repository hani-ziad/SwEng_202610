# Who Checks the AI Approver? The idea in plain words

Last updated 5 December 2026.

## The question

AI agents now write many code changes on GitHub. Some companies also let another AI approve those changes, so that no human looks at them. The question is simple: how often does that AI approve code that later has to be undone?

The companies report their own numbers, and they look good. Nobody outside has checked them.

## Why the usual tests give the wrong answer

1. **Time.** The AI may have read the old code changes during its training, along with what happened to them. Testing it on old data is like giving an exam whose answer sheet is online.
2. **Selection.** We only learn what happens to code that humans let in. Code that humans rejected never gets a "did it break?" answer. So judging an AI only on accepted code makes it look better than it is.

## The plan

- **Pilot (already built):** the sprint study in the `agent-journal` folder. Does showing a risk score to an AI help or hurt its decision?
- **Journal 1, time:** every month, the AI decides "approve" or "send to a human" on brand-new agent-written changes, and the decision is saved with a date. Some weeks later we check what really happened. This shows how much tests on old data flatter the AI.
- **Journal 2, selection:** we fix the "only accepted code has an answer" problem. Some projects merge every agent change, so every change there gets an answer. Some rejected changes are merged later anyway. Sometimes two agents fix the same issue. These give the answers that are normally missing.
- **Journal 3, guarantee:** a rule decided in code, not by the AI, that keeps wrong approvals under a set limit (for example 2%), even though answers arrive late and only for approved code.

## Why it is new

Two searches on 4 and 5 December 2026 covered Scopus, IEEE, ACM, Google Scholar and arXiv, and read the closest papers in full.

- **Journal 2 is the most original part.** No software engineering paper handles missing outcomes for rejected code.
- **Journal 1 must be argued carefully.** A 2023 study found that tests on old data work fine for older prediction models, so the new problem here is the AI remembering old answers. Live tests are also becoming common.
- **Journal 3 is new.** The closest company system (Google's) has no guarantee.

## What could go wrong

- Projects that merge everything may be small or careless, or have too few failures.
- The time effect may turn out small.
- Journal 3 needs a real mathematical proof.
- We have not yet measured how much of the Max plan one AI review uses.

## Cost

Claude runs use the Max plan, so they cost no extra money but are limited by usage caps. Other vendors (GPT, Gemini or an open model) are needed on a sample, for about $100 to $500 in total. The data (AIDev, GH Archive, GitHub) is free.

## Link to the pilot paper (5 December 2026)

The pilot paper (folder `agent-journal`) now has a third result: a very simple check, outside the AI, that asks whether a risk score fits the plain facts. It catches more broken scores than the AI's own doubts do. That is the thesis question in its smallest form: who checks the AI? The pilot may also add a small study on 300 code changes written by AI agents between July and October 2026. That study does not use the same months as this thesis's live rounds, which start in January 2027.
