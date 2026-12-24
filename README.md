# Predicting FDA Food Recall Severity: Structured Fields vs. Recall Text

**Business Question:** When a food company recalls a product, FDA classifies the recall weeks
later: Class I (a reasonable probability of serious harm or death), Class II (temporary or
reversible harm) or Class III (harm unlikely). Can a model flag the most serious recalls when they
start, and does the recall text predict the class better than the structured fields?

The project has two parts on the same openFDA data, each with its own README:

| Part | Predicts | Input | Models |
|---|---|---|---|
| [Part 1](part1/) | Class I or not | Structured fields: firm history, distribution, quantity, dates | Logistic regression vs tuned XGBoost |
| [Part 2](part2/) | Class I, II or III | Recall text: reason for recall and product description | XGBoost on Part 1's fields, TF-IDF, BiLSTM, fine-tuned DistilBERT |

## Results

- **Part 1:** tuned XGBoost led logistic regression by 12.9 points on validation but not on test
  (event-level PR-AUC 0.461 vs 0.479), because it was tuned on a single validation window. Part 2
  tunes on three rolling-origin folds instead.
- **Part 2:** the text predicts the class better than the structured fields. Fine-tuned DistilBERT
  ranks Class I best on test (Class I PR-AUC 0.777, against 0.628 for XGBoost on Part 1's fields),
  and it scores higher on firms it never saw, so there is no sign it relies on remembering firms.

## Data

`food-enforcement-0001-of-0001.json.zip` is the openFDA food enforcement snapshot both parts use
(last updated 2026-08-27, public domain). Unzip it into `part1/` to run Part 1, or upload it to
Google Colab to run Part 2. A fresh openFDA download is newer and gives different numbers.
