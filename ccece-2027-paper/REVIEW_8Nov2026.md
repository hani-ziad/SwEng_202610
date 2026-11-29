# CCECE sprint-risk paper: review record, 8 November 2026

Four passes on the same day: my data-checked review (morning), a second pass of my own, an independent blind review, and a second blind review of the rewritten paper. Every number below comes from a file in `reviewer_checks/` or from the existing result files, and `verify_numbers.py` checks each of them.

## Verdict

Not submittable as it stood this morning. The revised version is a defensible negative-result and audit paper. Expect a borderline outcome at CCECE. It would be a weak reject at a top SE or ML venue, because the novelty is thin once Choetkiertikul et al. (2018) is cited.

## Findings, ranked by rejection risk, and what was done

| # | Finding | Evidence | Fix applied |
|---|---|---|---|
| 1 | Late-closure 0.751 is mostly between-project separation | Within-project GB mean 0.634 (0.409 to 0.828); team's own past late rate 0.510 within (pooled 0.635); LR 0.492 within | Within column in Table III, row 2 in Table II, abstract and conclusion rewritten; "a team's own record ranks its next sprints" removed |
| 2 | Reconstruction is not new | Choetkiertikul et al., IEEE TSE 44(6) 2018, rebuilt iteration state from change logs at 0/30/50/80% | Cited; contribution reframed as an audit; title changed |
| 3 | Spillover label is mechanical | Committed count 0.881 vs scope-only LR 0.885; 29 test negatives (10 in Mule) | Row 8, Table III row, text |
| 4 | Spillover records rollover | 37% of committed issues resolved by planned end, 39% more than 30 days later; 44% of commitments re-commit an earlier issue; scoring at actual closure moves spillover rate by 1 point | Outcomes section and Threats |
| 5 | In-sprint model ties a plain count | Open committed count .925/.945/.954 vs GB .926/.957/.953; paired intervals all include zero (count minus GB at 50%: -0.013 [-0.034, 0.010]); count beats GB under LOPO | Table IV rows, row 14, text; old "model beats counting" claim removed |
| 6 | Size-normalised label fails too | Carry share >= 0.5 (86% positive): RF 0.615, GB 0.583, count 0.562, scope-only 0.526 | Row 9, Section IV-F |
| 7 | Timing fix does not raise AUC | Legacy content with strict timing, LOPO: LR -0.023 [-0.074, 0.023], RF -0.039 [-0.053, -0.007]; adding past lateness: LR +0.103, RF +0.081 (both CIs above 0); GB LOPO 0.632 -> 0.627 | Section IV-B rewritten |
| 8 | "Mostly on past lateness" unsupported for GB | Shapley is on RF; removing past lateness costs GB only 0.007 on the time split | Removed from abstract; attribution text limited to RF |
| 9 | Confluence Cloud resolution-date defect | 51% of its commitments lack a resolution date (3-16% elsewhere); 74% of its sprints show nothing done at planned end (Confluence Server 48%); without it spillover 0.885 -> 0.908 | Section IV-B |
| 10 | Empty sprints partly an artefact | 33% get their first issue within 1 h after start, 42% within a day | Section III-A |
| 11 | External transfer overstated | Only 2 of 8 GB intervals exclude 0.5; scope-only below 0.5 in 7 of 8; on MariaDB's own split GB 0.690 < project rate 0.745 | Section IV-D |
| 12 | Population trap understated | On the 786 test sprints the nonempty flag alone scores 0.956 and the committed count 0.989 | Section IV-A |
| 13 | Best-of-five headline | Repeats mean 0.696 +/- 0.054 | Abstract and IV-A |
| 14 | Weak comparators chosen | Spillover scope-only vs strongest model (RF): +0.045 [-0.010, 0.088]; carry share vs prior-sprint value: -0.017 [-0.029, -0.003]; days late vs project median 2.63 | Row 7 and Section IV-F use the strongest comparators |
| 15 | Fig. 1 described the old paper | Showed advisor and "calibrated intervals" | Redrawn (make_fig1.py), half the height |
| 16 | Late closure includes idle sprints | Within project, smaller scope goes with later closure (count AUC 0.422); nonempty only: GB 0.713 pooled, 0.586 within | Section IV-A and Threats |
| 17 | Statistics | 8 clusters, no multiple-comparison correction; RF seed SD 0.003; GB deterministic | Stated in III-D |
| 18 | Shapley details | 9 groups at checkpoints; in-sprint groups 61% (spillover) and 18% (late), not 6%; capacity partly restates scope | III-E and IV-G |
| 19 | Class weights | LR/RF balanced, GB not, so F1 and Brier not comparable | Stated in III-D |
| 20 | Missing citations | Hanley-McNeil, Kapoor-Narayanan (leakage), Tantithamthavorn (validation), Janzing (interventional Shapley) | Added; XGBoost and Molnar removed as unused |
| 21 | Writing | Aphoristic sentences flagged as machine-like | Whole paper rewritten in plain declarative sentences |

## Second blind review of the rewrite (evening) and what was done

| # | Finding | Evidence (rechecked by me) | Fix applied |
|---|---|---|---|
| 22 | Late-closure signal is short administrative lag | 40% of late sprints are 1-3 days late (median 4.0); planned end Fri/weekend (38% of sprints) late 57% vs 28%; >3 days: GB .727 vs project rate .705, within .623; >7 days: GB .638 vs .623, within .502 | Abstract, IV-A paragraph, Table II row 3, Threats, conclusion recommendation (3) |
| 23 | "37% of committed issues" had the wrong denominator | Among all 20,579 commitments: 32% resolved by planned end, 35% more than 30 days later, 12% never | Abstract and III-B corrected |
| 24 | MariaDB pooled 0.710 repeats the pooled-AUC flaw | Per project .699 (ColumnStore, 54% late) and .592 (MaxScale, 15% late) | Row 6 and IV-D |
| 25 | "No model exceeds 0.62" only at one threshold | Carry share >= .25: count .775 beats best model (RF .730); >= .5: RF .615, count .562 | Rows 10-11, IV-F, abstract reworded |
| 26 | "Statistically tied" is an equivalence claim | Interval -0.034 to 0.010 | "cannot be distinguished" |
| 27 | Timing section mixed two GB pipelines | Time-split GB figures came from a simplified rerun (0.747, not 0.751) | GB time-split numbers dropped; LOPO rerun stated (LR exact, RF within 0.007); legacy + past lateness RF 0.682 reported; strict minus past lateness LR .496, RF .563 |
| 28 | "Reproduces GB exactly and RF within 0.005" was false | Several models differ by up to 0.007 | Threats corrected |
| 29 | "Team" history is project history | No board/team ID in TAWOS | Wording and Threats |
| 30 | Within-project AUC had no interval | Sprint bootstrap within projects: 0.634 [0.570, 0.695]; Mesos 6 and Titanium Mobile 7 test positives | Interval added, "7 of 8" dropped |
| 31 | Overclaims on numeric targets | Days late vs train median CI includes zero; issues completed CI includes zero; carry R2 claim only on time split | Reworded |
| 32 | Explanations wording | GB is stronger for late closure but RF for spillover; nine checkpoint groups not listed; capacity is in recent history at checkpoints | Fixed; groups listed. Ablation 0.652 verified in week-12 assignment_ablation.csv (legacy RF, nonempty) |
| 33 | Fig. 1 caption too broad | Repeats and external checks use other splits | Caption corrected; "x5" now "×5" |
| 34 | Oversampling case study under-specified | Comparison is duplication on training part vs whole pool; AUC .638 vs .688 | Stated with AUC |
| 35 | Drift sentence used the wrong windows | Repeat test windows 27% to 47% late | Corrected, softened to "consistent with drift" |
| 36 | Label timing inside the training split | 29 training sprints (1.6%) labelled only after the first test sprint started | Stated in III-D |
| 37 | Data cleaning | 3 sprints under 1 day, 6 over 60 days; field names matched case-insensitively (code checked) | Stated in III-A |
| 38 | Missing related work, r3 misdescribed | Falessi et al. EMSE 2020 (verified), Choetkiertikul et al. ASE 2015 (verified); Tawosi et al. found Deep-SE did not consistently beat mean/median | Added; r3 corrected; EMSE 2017 delay paper not added because volume/pages could not be verified |
| 39 | Table hygiene | Comparators, captions, uncited rows | Table II rebuilt (14 rows, all cited); captions rewritten |
| 40 | Bibliography style | Months on some entries only; Janzing missing PMLR volume | Months removed; PMLR vol. 108 added |
| 41 | Paper ran to 7 pages (limit 6) | References spilled about a third of a page | Cut repeated or low-value text (two cross-check sentences now in Threats, MariaDB in-sprint gain, sensitivity range, raw delay range, reliability-bin sentence), tightened the numeric-targets and leakage paragraphs, shorter captions, Table IV in scriptsize, figures at 0.9 and 0.75 column width. Overleaf compile: 6 pages, no overfull boxes |
| 42 | Table II caption pointed the project-cluster AUC interval at row 9 | The interval [.818, .922] belongs to row 8 (scope-only LR); row 9 has none | Caption corrected |
| 43 | Conclusion said the count "matches or beats every model" on size-normalised labels | At the 0.5 carry-share threshold RF (.615) beats the count (.562) | Sentence removed; Results now say the model leads only where the count is weak |
| 44 | Version A (label audit) merged | A reported next-working-day late closure as GB .727, +.108 over past lateness, but pooled with a sprint-level bootstrap. Rerun within each project (phase-4-fixes experiment 6): GB .631 [.531, .689], past late rate .482; so the signal is not only project separation. Outside mean .546, 2 of 9 intervals above .5 | Two sentences in IV-A instead of A's subsection and Table II rows 21-24 |
| 45 | A's "heavy carry-over is a label size no longer explains" holds only pooled | Within a project GB .521, past carry share .520, committed count .621 | One passage in IV-F; claim not carried over. Fig. 2 (Shapley bars, RF only, numbers already in the text) dropped to stay at 6 pages; UTC caveat for the working-day rule added to Threats |

Not changed, with reason: Fig. 1 kept (helps non-specialist readers, now half height); Obike et al. kept but presented as an example; Zenodo DOI and data licence wording left to you.

## Still open (need you)

1. Overleaf is updated and compiles to exactly 6 pages with almost no slack, so any added line will push it to 7. Download the PDF from Overleaf and replace the local CCECE_2027_Sprint_Risk_Prediction.pdf (still the 4 Nov version).
2. Run `python ccece-2027-paper\verify_numbers.py` (full run) and check it ends with `FAILS: []`.
3. Co-authors must agree to the new title and the reframing.
4. Read Choetkiertikul et al. (2018) in full.
5. Not fixable from the data we have: planned sprint dates and issue status history are not in the TAWOS export used here, so they are stated as threats.
| 46 | Hidden issues not reported (found in the journal's Red Hat work, 14 Nov) | Public Jira omits private, deleted and moved issues but keeps their numbers. Share of issue numbers missing since each project's first sprint issue (reviewer_checks/hidden_issues.py on the week-12 TAWOS export): Mesos 0.4%, DM 2.8%, TIDOC 10.7%, TIMOB 22.0%, CONFSERVER 29.8%, TISTUD 36.2%, MULE 41.2%, CONFCLOUD 66.1%; median 25.9%. A hidden issue in a sprint lowers the reconstructed committed scope | One sentence added to Threats (Reconstruction); scikit-learn rerun sentence and UTC sentence shortened to hold 6 pages; four checks added to verify_numbers.py |

## External referee report (Elicit, 15 Nov 2026) and what was done

New checks: `reviewer_checks/elicit_review_checks.py` (inputs: phase-2 modelling frame and tawos_sprint.csv). `verify_numbers.py` has 13 new checks.

| # | Reviewer's point | Evidence (new run) | Fix applied |
|---|---|---|---|
| 47 | 29 training labels known only after the first test sprint; no calendar-time split | Removing the 29: GB 0.749 pooled, 0.623 within (was 0.751, 0.634). One calendar cut (19 Jan 2018), training only on sprints closed before it (1,803 train, 781 test, 18 straddling sprints dropped): GB 0.745 pooled, 0.640 within [0.574, 0.708] | One sentence in III-D |
| 48 | No weekday baseline | Flag for planned end on Friday or weekend, training rates only: 0.637 pooled, 0.613 within [0.581, 0.647]. GB minus the flag within a project: 0.021 [-0.037, 0.082]. GB with the flag added: 0.770 pooled, 0.675 within (gain 0.041 [-0.000, 0.087]) | Baseline listed in III-D; result in IV-A, abstract and conclusion; recommendation (6) now says "count, rate or calendar rule" |
| 49 | "Skill disappears", "at chance" without intervals | 7-day threshold within-project 0.502 [0.402, 0.572]; 3-day 0.623 [0.530, 0.700] | Interval added; both phrases replaced by the numbers |
| 50 | "Mechanical" and "match" overclaim | Wording only | "depends strongly on sprint size"; "score about as high as" |
| 51 | Denominator of the empty-sprint shares unclear | 33% and 42% are of the 911 empty sprints (planning_checks.csv) | Stated in III-A |
| 52 | F1 and Brier "not comparable" is wrong | Wording only | "a fixed threshold means something different for each" |
| 53 | Odd sprint durations kept | 1 to 60 days only (2,593 sprints): GB 0.751 pooled, 0.641 within | Checked, not added to the paper (no room, no change) |

Cut to hold 6 pages: the three-day threshold sentence, the capacity-group sentence, the oversampling spillover sentence, the late-closure F1 clause in the leakage paragraph, the UTC sentence, the history-cost sentence in the conclusion, and half of the future-work sentence.

Not done, with reason: sprint-date and issue-status histories are not in the TAWOS export (stays a threat); manual label validation; a full external-validation table (no room in 6 pages); the 0.957/0.958 mid-sprint comparator (already explained in IV-G and the Table II caption); Shapley background sensitivity.

Later the same evening (15 Nov), three one-clause fixes from the same report, still 6 pages:

| # | Reviewer's point | Fix applied |
|---|---|---|
| 54 | Abstract quoted 0.957 beside an interval computed against the rebuilt model (0.958) | Abstract now says "a rebuilt copy of the best model (0.958)", as in the Table II caption |
| 55 | Missing story points versus real zeros | III-B: coded as zero "and cannot tell apart from a true zero estimate" |
| 56 | "Exact" Shapley uses a finite background sample | III-E: "exact over coalitions only" |

Cut to make room: "The 70% cut is also the most favourable one", the rest of the future-work sentence, the process-monitoring clause in Related Work, and shorter wording for the environment line, the per-project range and the GB-deterministic sentence.

## Second Elicit report on the revised paper (15 Nov, "weak reject") and what was done

| # | Reviewer's point | Fix applied |
|---|---|---|
| 57 | Reconstruction is partial; state it up front | Introduction: "planned dates and issue status are not replayed"; conclusion: "partly reconstructed, retrospective data" |
| 58 | Calendar-cut test not described | III-D now gives the cut (19 Jan 2018), 1,803 training sprints closed before it and 781 test sprints that start later |
| 59 | Weekday rule: interval in the abstract; was it chosen in advance? | Abstract gives 0.021 (-0.037 to 0.082); the rule is called post hoc in the abstract, III-D and the conclusion; dates are UTC |
| 60 | "Need no human judgement"; "fail"; "simplest rule"; "not that sprint risk is predictable" | Reworded: "can be computed without human labelling"; "find no support"; "a learning-free rule"; "not that a model adds to sprint size" |
| 61 | LOPO is a warm start | Said in III-D |
| 62 | Odd sprint durations | III-A: dropping sprints under 1 day or over 60 days leaves GB at 0.751 |

Cut to make room: the sentence pointing to Table II in the introduction, the Hearty et al. clause in Related Work (still cited in Table I), "several sprints are often open at once", and "We ran no hyperparameter search". verify_numbers.py: four more checks.

Not done: label renaming throughout, per-project count tables, dependence-aware bootstrap, external per-project account, weekday row in Table II (no room in 6 pages); "cannot be distinguished" kept, since it already claims no more than an undetected difference.

## Outside review, 29 Nov 2026 (night)

Verdict received: major revision. Applied:

| # | Comment | Change |
|---|---|---|
| 1 | Show how correcting resolution dates changes the comparisons | New `reviewer_checks/reopen_rerun.py`: the whole Phase 1-3 pipeline rerun with every TAWOS resolution event replayed (each issue's resolution date answers "resolved at time t?" from its history). Exported run reproduces .881 and .945. Replayed: completions at the planned end +3.1% of commitments (LSST 0.1%, Apache Mesos 13.8%; `reopen_rerun_by_project.csv`), 107 commitments dropped as already resolved at the start, 12 of 1,690 spillover labels change. Planning: count .854 vs GB .801 (diff -.053 [-.091, -.017]); mid-sprint: open count .934 vs GB .947 (+.013 [-.005, .028]); late-closure GB .747. Threats (Reconstruction) and one abstract sentence. The 3.7% figure from the journal rebuild is no longer quoted here. |
| 2 | Chronology across projects | New `reviewer_checks/cross_project_chronology.py`: 393 of 786 late-closure and 255 of 511 spillover test sprints start before some training sprint of another project. Section III-D now says so, that the calendar cut covers late closure only, and why the count-vs-model finding is conservative (a leak can only help the models). |
| 3 | "Cannot be distinguished" is not equivalence | Abstract and conclusion now say "no clear difference". |
| 4 | "Late closure is unaffected" too broad | Now: the label uses the completion stamp, but issue-derived inputs still use resolution dates. |
| 5 | Retrospective assessment vs predictive leakage | Related work: the end-of-sprint feature "suits a retrospective assessment but would leak the outcome into a warning given before the end"; Obike et al. "do not say whether the split came first"; "we do not claim their results are wrong". IV-H: "mechanisms", not "mistakes". |
| m1 | "Sections D and D" | Subsection references now print with the section number (III-D, IV-D) everywhere. |
| m2 | "administrative lags" overstates | "It is also sensitive to short closing lags". |
| m3 | Table II intervals | Caption says row 2 resamples sprints (projects fixed) and row 8 resamples projects. |
| m6 | No AI-use statement | Acknowledgment added (Claude wrote and ran the analysis code and drafted and edited the text; the first author set the questions, approved the design and checked every number and reference). |

Cut to stay at 6 pages: the Confluence-free half-threshold numbers and the issues-completed and days-late details (one summary sentence kept), two sentences in the timing-rule paragraph, the GB-determinism note, the LOPO always-late F1 note, GB on non-empty sprints only, "Only 32% of commitments..." in the abstract, the next-working-day label paragraph, the per-project range of late-closure AUC, the group-ablation sentence and the share of sprints open at each checkpoint. verify_numbers.py: the 3.7% checks replaced by 20 replay and chronology checks; FAILS: none.

Not done: m5 (the project rate is already "the project's training late rate"), m7 (clean run from a fresh clone).
