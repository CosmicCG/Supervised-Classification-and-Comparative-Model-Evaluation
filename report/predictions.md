# What we expected, and what happened

## What we expected vs what happened

- **Which model would win?** We expected Random Forest to do best, since complex models tend to outperform simpler ones. In fact, Logistic Regression and Random Forest tied for first on most tasks, and Logistic Regression clearly won on NHANES arthritis (0.33 vs 0.27).
- **Would the back-pain answers and spine exam help?** We expected both to be useful predictors. The back-pain answers raised PR-AUC from 0.22 to 0.32, but the spine exam added nothing for arthritis. It was only useful for IBP. Removing NSAID use barely changed the results.
- **Would bagging beat Logistic Regression?** We expected it to, since bagging improves unstable models like decision trees. Bagging did reduce the tree's variance about 10 times, but it still scored below Logistic Regression (0.26 vs 0.33), because most of the remaining error was bias, which bagging cannot fix.
- **Our biggest surprise:** Naive Bayes ranked people reasonably well (ROC-AUC 0.74), but its probabilities were far off: it labelled 94% of people as positive. It assumes features are independent, so it counts related pain answers several times and pushes its probabilities to extremes.

## Summary

| Question | Expected | Result |
|---|---|---|
| Best model | Random Forest | Logistic Regression and Random Forest tied on most tasks; Logistic Regression won on NHANES arthritis (0.33 vs 0.27) |
| Do back-pain answers help? | Yes | Yes: PR-AUC 0.22 → 0.32 on NHANES arthritis |
| Does the spine exam help? | Yes | Not for arthritis; useful only for IBP |
| Does bagging beat Logistic Regression? | Yes | No (0.26 vs 0.33): variance fell about 10×, but most error is bias |
| Biggest surprise | — | Naive Bayes ranks reasonably (ROC-AUC 0.74) but labels 94% of people positive |
