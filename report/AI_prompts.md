# AI prompt log

Required by the project handout: every prompt that materially shaped code, analysis, debugging,
interpretation or writing.

| Tool / model | Used for |
|---|---|
| Claude (Anthropic), used by Donovan | Data download and cleaning scripts, the first version of the model pipeline, debugging, checking results, and editing report sections |
| Claude (Anthropic), used by Mamoudou | Choosing the project idea, finding the datasets, the team email and proposal slide, reviewing the repo against the requirements, fixing bagging.py, and adding the bias–variance, baseline, tuned-threshold and leakage-check code |

## Prompts (Donovan)

1. **Nov 21, 2026:** "This is our general project proposal we have created. Help me with starting this project. Lets start with getting the datasources and creating files to clean them" → Claude found the three datasets and wrote the download and cleaning scripts and tests.
2. **Nov 21, 2026:** "Next lets work on the pipeline and create the scripts we need for the pipeline" → Claude helped write the first model pipeline (`models.py`, `evaluate.py`, `run_experiments.py`).
3. **Dec 10, 2026:** "Help me fully understand the different models and predictions along with code that you added." → Claude wrote a step-by-step walkthrough script explaining the models and results.
4. **Dec 11, 2026:** "Can you create an outline for the report using the professor guidelines." → Claude drafted the report outline we built the report from.
5. **Dec 11, 2026:** "What does smote do and what are the benefits of having it/ trade offs" → Claude explained SMOTE's trade-offs, which shaped how we present it as one of three strategies.
6. **Dec 13, 2026:** "Can you give me an update on any changes to the project" → Claude found that the BRFSS and vertebral results were out of date, so we reran them.
7. **Dec 13, 2026:** "Verify that all of our report numbers are accurate and up to date" → Claude checked our report's numbers against the final results and listed corrections.
8. **Dec 13, 2026:** "can you help make this part clearer…" (Sections 3–9) → Claude suggested clearer wording, which we edited into the report.
10. **Dec 13, 2026:** "Check to ensure the accuracy of the reference section" / "How can I improve the related work section" → Claude checked our references and found additional papers for Related Work.

## Prompts (Mamoudou)

1. **Oct 27, 2026**: "focus on the mini project and the project guideline… find ideas… that he accentuated" → Claude summarised the professor's grading rules and suggested project ideas.
2. **Oct 27, 2026**: "I need to propose ideas with my team… come up with good teams, good fit, like all the requirements" → Claude made an idea menu doc for the team.
3. **Nov 1, 2026**: "let's talk about arthritis… is there a way… public data, do a deep study" → Claude found US prevalence figures and public datasets (NHANES, BRFSS, UCI Vertebral).
4. **Nov 1, 2026**: "How should I describe that idea to my team" / "send him the idea as an email" → Claude drafted the team message and the email to the professor.
5. **Nov 2, 2026**: "give me the slide" / "A simple powerpoint slide" → Claude made the one-slide proposal.
6. **Nov 26–28, 2026**: "let's find the data", "give me the direction to identify the file in the website cdc", "check this one out" → Claude built cleaned NHANES files, gave CDC download steps, and checked that my CDC downloads matched.
7. **Dec 12, 2026**: "check out this [repo]" → Claude reviewed the repo against the professor's requirements and listed gaps.
8. **Dec 12, 2026**: "Claude Code, review my bagging.py implementation and compare it against the project requirements and starter code… make the necessary edits directly to bagging.py" → Claude Code reviewed and fixed bagging.py. It also worked on src/run_bias_variance.py, src/compare_datasets.py and tests/test_bagging.py, adding the baseline, the tuned cut-off, the ROC and confusion-matrix figures, and the leakage checks. I reviewed the changes and committed them myself.
9. **Dec 12–14, 2026**: "check git hub repo and grade based on everything he said" / "Check report" → Claude graded the repo and report against the handout and listed fixes.
