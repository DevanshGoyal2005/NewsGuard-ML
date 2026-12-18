# NewsGuard-ML

Supervised fake news text classification using **TF-IDF** and **linear ML models** (`LogisticRegression`, `LinearSVC`), paired with an explicit **dataset-bias and shortcut audit** across WELFake and ISOT.

> **Scope Note:** NewsGuard-ML classifies articles into dataset-defined categories (`0 = Fake News`, `1 = Real News`) based on textual patterns. It is **not** a factual verification or real-world fact-checking system.

## Tech Stack
* Python 3.12 | Jupyter Notebook
* `pandas`, `numpy`, `re`
* `scikit-learn` (`TfidfVectorizer`, `GroupShuffleSplit`, `LogisticRegression`, `LinearSVC`, `DummyClassifier`)
* `joblib` (model + vectorizer bundle serialization)

## Pipeline & Notebooks
| Notebook | Description |
| :--- | :--- |
| `01_data_exploration.ipynb` | Raw WELFake inspection, missing/whitespace audit, duplicate-body analysis |
| `02_data_preprocessing.ipynb` | Drops `Unnamed: 0`, standardizes whitespace to NA, removes 8,456 exact duplicate rows (72,134 → 63,678) |
| `03_model_training.ipynb` | In-memory label correction (`0 = Fake, 1 = Real`), 80/20 `GroupShuffleSplit` by article body, TF-IDF (50k features, 1–2 n-grams), model training & bias audits |
| `04_external_validation.ipynb` | ISOT deduplication (44,689 articles), cross-dataset evaluation of saved `.joblib` bundles, Reuters/subject confounding diagnostics |

## Results Summary

### WELFake Held-Out Evaluation (Group-Aware 80/20 Split)
| Model | Test Size | Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: |
| Logistic Regression | 12,573 | **0.9497** | 0.95 |
| Original Linear SVM | 12,573 | **0.9613** | 0.96 |
| Reuters-Excluded Linear SVM | 9,286 | **0.9485** | 0.94 |
| Metadata-Cleaned Linear SVM | 9,286 | **0.9458** | 0.94 |

### ISOT External Validation (`n = 44,689`)
| Model | Full ISOT Accuracy | Non-Reuters ISOT (`n = 25,265`) |
| :--- | :---: | :---: |
| Original Linear SVM | **0.9912** | **0.9846** |
| Reuters-Excluded Linear SVM | **0.9723** | **0.9885** |
| Metadata-Cleaned Linear SVM | **0.9712** | **0.9886** |

*Note: WELFake and ISOT scores are kept separate and should not be interpreted as proof of real-world fact-checking capability.*

## Key Bias & Shortcut Findings
* **Reuters Dateline Confounding:** All `19,412` Reuters-dateline articles in cleaned WELFake and all `19,424` in ISOT (`91.58%` of Real News) belong solely to the Real class. A Reuters-only rule achieves **96.00%** accuracy on ISOT.
* **ISOT `subject` Separation:** The `subject` column perfectly separates ISOT classes (**100%** accuracy rule). It was *not* fed into the TF-IDF models, indicating dataset-construction confounding.
* **Diagnostic Baselines (WELFake):** Majority class = **55.48%**, title/body length only = **70.18%**, 10 source-keyword flags only = **89.88%**.
* **Scraping/Temporal Artifacts:** Even after stripping Reuters datelines and `"Getty Images"` / `"Featured image"`, linear SVM coefficients reflect strong predictive associations with outlet names (`breitbart`, `reuters`), social links (`twitter com`, `flickr`), and 2016–2017 temporal tokens.

## Limitations & Future Work
* **Limitations:** Dataset-specific labels, persistent source/formatting shortcuts, 2016–2017 U.S. political temporal bias, and TF-IDF's inability to verify factual claims.
* **Future Work (not yet implemented):** Qualitative error analysis, probability calibration, REST API/web deployment, drift monitoring, pipeline refactoring, and out-of-domain transformer benchmarks.