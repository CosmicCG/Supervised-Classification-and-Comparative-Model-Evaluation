# AI prompt log

Required by the project handout: every prompt that materially shaped code, analysis, debugging,
interpretation or writing.

| Tool / model | Used for |
|---|---|
| Claude (Anthropic), used by Donovan | Data download and cleaning scripts, the first version of the model pipeline, debugging, checking results, and editing report sections |
| Claude (Anthropic), used by Mamoudou | *(Mamoudou to fill in)* |

## Prompts (Donovan)

1. **Nov 21, 2026:** "this is our general project proposal help me start/do this project. lets start with getting the datasources and stuff" → Claude found the three datasets and wrote the download and cleaning scripts and tests.
2. **Nov 21, 2026:** "okay i think all the data files are downloaded… whats next" → Claude wrote the first model pipeline (`models.py`, `evaluate.py`, `run_experiments.py`).
3. **Dec 10, 2026:** "help me run and understand this project… the different models and predictions" → Claude wrote a step-by-step walkthrough script explaining the models and results.
4. **Dec 11, 2026:** "Can you create an outline for the report" → Claude drafted the report outline we built the report from.
5. **Dec 11, 2026:** "do i need smote and what are the benefits of having it/ fall offs" → Claude explained SMOTE's trade-offs, which shaped how we present it as one of three strategies.
6. **Dec 13, 2026:** "My teammate updated the project can you tell me about the updates and if that's all we need" → Claude found that the BRFSS and vertebral results were out of date, so we reran them.
7. **Dec 13, 2026:** "i already have a doc… look at it and see what i need to update" → Claude checked our report's numbers against the final results and listed corrections.
8. **Dec 13, 2026:** "can you make this part clearer…" (Sections 3–9) → Claude suggested clearer wording, which we edited into the report.
9. **Dec 13, 2026:** "what do i put for table 4" / "what should be on table 5" → Claude built Tables 4 and 5 from our results files.
10. **Dec 13, 2026:** "are the references good and accurate" / "how can i improve the related work section" → Claude checked our references and found additional papers for Related Work.
11. **Dec 13, 2026:** "i didnt really have predictions so hel pme come up with plausible… predictions" → Claude declined to invent predictions and suggested an honest framing instead.

## Prompts (Mamoudou)

*(Mamoudou to fill in)*
