# Predicting FDA Food Recall Severity from Recall Text (Part 2)

**Business Question:** Can the free text of an FDA food recall report (the reason for recall and the
product description) predict the class FDA will assign, and does it add signal beyond the structured
fields used in [Part 1](../part1/)?

## Why it matters

FDA classifies every recall after review. Class I means a reasonable probability of serious health
consequences or death, Class II temporary or reversible harm, and Class III harm that is unlikely [2].
The class sets how urgently a recall is communicated. A model that ranks likely Class I recalls first
could help reviewers read the most dangerous reports first. Part 1 used structured fields only; Part 2
reads the text.

## Data

- **Source:** openFDA food enforcement reports [1], snapshot last updated 2026-08-27 (public domain).
- **Size:** 29,197 product rows in 7,835 recall events after cleaning. Class I is 43.9% of rows,
  Class II 50.1% and Class III 6.0%.
- **Time-based split:** events are sorted by start date and kept whole. Oldest 70% train (2008 to
  January 2021), next 15% validation (to August 2023), newest 15% test (August 2023 to July 2026),
  used once at the end.

## Approach

Five models, simplest first, on the same split and metric:

| Model | Input |
|---|---|
| B0: majority class | nothing (the no-skill line) |
| B1: XGBoost [3] | 17 structured fields from Part 1, with three Part 1 bugs fixed |
| B2: TF-IDF + logistic regression | the text as word counts |
| B3: BiLSTM [4] | the text as word sequences, trained from scratch |
| **DistilBERT [5], fine-tuned** | the text as one pair, using Hugging Face Transformers [6] |

- **Tuning:** rolling-origin cross-validation over three folds, the lesson from Part 1, where settings
  tuned on one validation window did not hold up. Every model is tuned on Class I PR-AUC.
- **Reporting:** Class I cutoffs for 80%, 90% and 95% recall are set on validation and applied
  unchanged on test. Three seeds per model, and a bootstrap over whole recall events for the gap to B2.
- **Firm check:** every model is also scored on firms never seen in training vs returning firms,
  because a model can score well on this data by remembering firms [7].

## Results

On the test set (August 2023 to July 2026):

| Model | Class I PR-AUC | Macro-F1 | 90% target: recall reached | 90% target: recalls flagged |
|---|---|---|---|---|
| B0: majority class | 0.439 | | | |
| B1: XGBoost | 0.628 | 0.393 | 77.9% | 70.4% |
| B2: TF-IDF + LR | 0.667 | 0.535 | 83.7% | 60.9% |
| B3: BiLSTM | 0.708 | 0.524 | 90.8% | 67.1% |
| **DistilBERT** | **0.777** | **0.605** | 85.3% | 53.9% |

- **The text predicts the class and beats the structured fields.** Every text model ranks Class I
  better than B1.
- **DistilBERT ranks best, but the lead is not certain.** It is 11.0 points ahead of B2, with a 95%
  interval of -1.6 to +22.6 points, because the test set holds only 1,467 recall events. On the tuning
  folds the three text models were within 1.1 points.
- **Not deployable yet.** At the planned 90% target, the only setting fixed before the test, DistilBERT
  is not deployable: it caught 85.3% of Class I recalls on test, missing about 1 in 7. The 95% target
  caught 95.1% while flagging 68.7% of recalls, which makes it the setting to confirm next. It was
  picked after seeing these results, so it needs a fresh test on recalls newer than July 2026 before
  any use.
- **No sign of firm memory.** The text models score higher on firms they never saw (DistilBERT 0.825
  vs 0.713 on returning firms).
- **Where the text fails.** New hazards (muscimol and yellow oleander are named in 46 test rows and no
  training row) and undeclared allergens. The structured fields catch most of these: in the "other"
  hazard group B1 catches 92.8% of Class I recalls, DistilBERT 16.5%.

![Test Class I PR-AUC](fig_test_pr_auc.png)

*Test Class I PR-AUC per model. The grey line is B0, the majority-class baseline: it gives every recall the same score, so
its PR-AUC equals the Class I share.*

## Documentation

- [System_Documentation.pdf](System_Documentation.pdf): the pipeline, every design choice and its
  rationale, and the full evaluation with error analysis.
- [Model_Card.pdf](Model_Card.pdf): a model card for DistilBERT in the format of Mitchell et al. [8],
  with results by class, text length, hazard and firm, intended uses and ethical considerations.

## Reproducing

Open `Part2_RecallText.ipynb` in Google Colab with a GPU runtime (T4), upload the zip from the top
of the repo through the file sidebar, and run all cells. It takes about an hour, mostly B3 and DistilBERT. The zip is the exact
snapshot used; a fresh openFDA download is newer and gives different numbers. Seeds are fixed, but GPU
training and XGBoost's sampling are not exactly repeatable across machines, so a rerun elsewhere can
differ slightly.

| File | What it is |
|---|---|
| `Part2_RecallText.ipynb` | The full analysis, with results explained next to the code |
| `../food-enforcement-0001-of-0001.json.zip` | Data snapshot at the top of the repo (upload to Colab before running) |
| `System_Documentation.pdf`, `Model_Card.pdf` | The written documentation |
| `fig_test_pr_auc.png` | The figure above |

## References

1. U.S. Food and Drug Administration. openFDA Food Enforcement Reports API. https://open.fda.gov/apis/food/enforcement/
2. U.S. Food and Drug Administration. Recalls background and definitions. https://www.fda.gov/safety/industry-guidance-recalls/recalls-background-and-definitions
3. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794. https://doi.org/10.1145/2939672.2939785
4. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735
5. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter. arXiv:1910.01108. https://doi.org/10.48550/arXiv.1910.01108
6. Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 38-45. https://doi.org/10.18653/v1/2020.emnlp-demos.6
7. Tang, J.-S., Li, P., & Chen, J. (2026). Hazard-portfolio patterns in US food recall severity reveal transferable pathogen signals and firm-specific compliance signals. *Scientific Reports*, 16, 27140. https://doi.org/10.1038/s41598-026-57837-z
8. Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220-229. https://doi.org/10.1145/3287560.3287596
