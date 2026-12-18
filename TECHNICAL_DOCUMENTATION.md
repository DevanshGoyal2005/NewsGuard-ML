# NewsGuard-ML: Technical Project Documentation

## 1. Project Overview

**NewsGuard-ML** is a supervised Natural Language Processing (NLP) and text classification project developed to categorize news articles into two dataset-defined classes:
* **Fake News** (`label = 0`)
* **Real News** (`label = 1`)

The system analyzes the combined headline (`title`) and article body (`text`) using TF-IDF vectorization and linear classification models (Logistic Regression and Linear Support Vector Machine).

> **Important Scope Clarification:** NewsGuard-ML is a **supervised text classification model** trained on labelled benchmark datasets. It is **not** a factual verification engine, knowledge-graph checker, or comprehensive fact-checking system—it cannot independently verify whether individual claims inside an article are objectively true or false.

### Project Objectives
1. Build an end-to-end, reproducible ML pipeline from exploratory data analysis (EDA) through external validation.
2. Evaluate linear text classifiers under a group-aware train/test split designed to reduce duplicate-body leakage.
3. Audit the datasets and trained models for spurious correlations, source-attribution shortcuts, and structural biases.
4. Assess cross-dataset generalization using an external corpus (ISOT) rather than relying solely on held-out WELFake scores.

---

## 2. Repository Structure & Supplied Files Audit

The documentation below is grounded directly in the four supplied Jupyter notebooks:

| File | Primary Responsibility |
| :--- | :--- |
| `01_data_exploration.ipynb` | Raw WELFake inspection, missing/whitespace audit, duplicate-body & label-conflict analysis |
| `02_data_preprocessing.ipynb` | Index removal, whitespace-to-NA standardization, exact deduplication, saving `WELFake_Cleaned.csv` |
| `03_model_training.ipynb` | Label-convention correction, group-aware split, TF-IDF vectorization, Logistic Regression & Linear SVM variants, bias/shortcut audits, model serialization |
| `04_external_validation.ipynb` | ISOT preparation, loading serialized `.joblib` bundles, external evaluation, Reuters/subject confounding diagnostics |

* **Artifact Note:** Only the four notebooks above were supplied for inspection; no standalone consolidated results report, existing `README.md`, `requirements.txt`, or web/API deployment code was included in the provided files.

### Technology Stack
Based strictly on the imports and runtime metadata in the notebooks, the project uses:
* **Language & Environment:** Python 3.12.10, Jupyter Notebook (ipykernel)
* **Data Manipulation:** `pandas`, `numpy`, `re` (standard library)
* **Machine Learning & Evaluation:** `scikit-learn` (`GroupShuffleSplit`, `TfidfVectorizer`, `StandardScaler`, `make_pipeline`, `LogisticRegression`, `LinearSVC`, `DummyClassifier`, `accuracy_score`, `classification_report`, `confusion_matrix`, `f1_score`)
* **Model Serialization:** `joblib` (saving `model` and `vectorizer` dictionaries together)

*(No deep learning frameworks or transformer libraries—such as TensorFlow, PyTorch, Hugging Face, BERT, RoBERTa, or LangChain—are used in the supplied implementation.)*

---

## 3. Datasets

### 3.1 Primary Training Dataset: WELFake
The raw file `../data/raw/WELFake_Dataset.csv` was inspected and cleaned before modeling:

| Metric | Raw WELFake | Cleaned WELFake (`WELFake_Cleaned.csv`) |
| :--- | :--- | :--- |
| **Rows** | 72,134 | 63,678 |
| **Columns** | `Unnamed: 0`, `title`, `text`, `label` | `title`, `text`, `label` |
| **Exact Duplicate Rows Removed** | — | 8,456 |
| **Records Involved in Duplicate Groups** | — | 16,359 (includes retained first occurrences) |
| **Remaining Exact Duplicates** | 0 (due to unique `Unnamed: 0`) | 0 |
| **Null Values (pre-fill)** | `title`: 558, `text`: 39, `label`: 0 | `title`: 0, `text`: 0, `label`: 0 |
| **Empty Strings (post-fill)** | 0 empty titles, 744 whitespace-only texts | 518 empty titles, 568 empty texts |
| **Records Missing Both Fields** | 0 | 0 |
| **Label Distribution (Raw Encoding)** | `0`: 35,028 \| `1`: 37,106 | `0`: 34,791 \| `1`: 28,887 |

**Key Duplicate-Removal & Data-Quality Findings:**
* **Duplicate rows removed vs. records involved in duplicate groups:** After dropping the unique `Unnamed: 0` index column and converting whitespace-only strings to `pd.NA`, `df_clean.duplicated().sum()` identified **8,456 exact duplicate rows** to drop. Separately, `df_clean.duplicated(keep=False)` flagged **16,359 total rows** participating in duplicate groups (counting both the first occurrence kept and the 8,456 redundant copies removed). Dropping the redundant copies reduced the dataset from **72,134** to **63,678** rows with **0** remaining exact duplicates.
* All 558 missing titles and 39 missing article bodies in the raw file belonged to raw `label = 1`.
* In `01_data_exploration.ipynb`, 738 records shared a single-space body (`' '`), causing 1 apparent text-level label conflict (`737` with raw label `1`, `1` with raw label `0`). Once empty/whitespace-only texts were excluded, `71,351` records contained usable article bodies with **0** conflicting labels across duplicate bodies.

#### Critical Label-Convention Correction
During validation against article content and Reuters datelines, the downloaded WELFake CSV was found to encode labels **opposite** to the common semantic convention (`0 = Fake`, `1 = Real`):
* In the untouched raw CSV and saved `WELFake_Cleaned.csv`, all `19,608` raw Reuters-dateline articles (and mainstream news samples) carried raw `label = 0`, whereas sensationalist/blog-style samples carried raw `label = 1`.
* A merge check across `71,390` matching records confirmed 100% agreement between `WELFake_Dataset.csv` and `WELFake_Cleaned.csv`—meaning **`WELFake_Cleaned.csv` on disk was NOT permanently relabeled**.
* Instead, the label encoding was inverted **in memory during model training** using:
  ```python
  df["label"] = 1 - df["label"]
  ```
* Under the corrected semantic convention used for training and evaluation:
  * **0 = Fake News:** 28,887 records (~45.36%)
  * **1 = Real News:** 34,791 records (~54.64%)

### 3.2 External Validation Dataset: ISOT
ISOT was loaded from two separate files—`Fake.csv` (`23,481` rows, 3 exact duplicates) and `True.csv` (`21,417` rows, 206 exact duplicates)—with columns `['title', 'text', 'subject', 'date']` and no missing values.

After deduplication and explicit label assignment (`Fake.csv` → `0`, `True.csv` → `1`):
* **Fake News (`0`):** 23,478 articles
* **Real News (`1`):** 21,211 articles
* **Total:** 44,689 articles (0 remaining duplicates, 0 empty combined texts)

ISOT was kept strictly as an external validation set rather than the primary training corpus due to its narrower two-source construction and strong source/subject confounding (detailed in Section 7). Because of those same confounding artifacts, high ISOT accuracy should **not** be treated as standalone proof of real-world generalization or fact-checking capability.

---

## 4. Preprocessing, Feature Engineering & Splitting

The text preprocessing pipeline is intentionally straightforward:
1. **Cleaning (`02_data_preprocessing.ipynb`):** Drop `Unnamed: 0`, convert whitespace-only strings (`^\s*$`) to `pd.NA`, drop rows where both fields are missing (0 removed), remove 8,456 exact duplicate rows, reset index, and replace remaining `NA` values with empty strings `""`.
2. **Input Construction:** Concatenate headline and body with a single space:
   ```python
   df["combined_text"] = df["title"].fillna("") + " " + df["text"].fillna("")
   ```
   Combining both fields allows the vectorizer to capture headline style and phrasing alongside body content, and prevents records missing one field from becoming empty inputs.
3. **Group-Aware Train/Test Split:**
   * Method: `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` grouped by article body text (`df["text"].fillna("").astype(str)`).
   * **Why grouping matters:** Because WELFake contains repeated article bodies paired with slightly different headlines, a random row split can leak the same body into both training and test sets. Grouping ensures all copies of an identical body remain in the same partition.
   * **Split Sizes:**
     * *Full WELFake (`63,678` rows):* Train `51,105` (`0`: 23,290; `1`: 27,815) | Test `12,573` (`0`: 5,597; `1`: 6,976)
     * *Reuters-excluded & Metadata-cleaned (`44,266` rows, `43,308` unique body groups):* Train `34,980` (`0`: 22,604; `1`: 12,376) | Test `9,286` (`0`: 6,283; `1`: 3,003)
4. **TF-IDF Vectorization:** Fitted strictly on `X_train` and applied to `X_test` (and ISOT) to avoid vocabulary/IDF leakage:
   ```python
   TfidfVectorizer(
       max_features=50000,
       stop_words="english",
       ngram_range=(1, 2),
       min_df=2,
       max_df=0.95
   )
   ```
   * **TF-IDF** weights terms by how frequently they appear in a document relative to how rare they are across the training corpus.
   * **`ngram_range=(1, 2)`** captures both unigrams (e.g., `reuters`, `breaking`) and bigrams (e.g., `featured image`, `washington reuters`).
   * **`stop_words="english"`** removes high-frequency English function words that add dimensionality with limited discriminative signal.
   * **`max_features=50000`, `min_df=2`, `max_df=0.95`** bound memory/runtime cost while filtering singletons and near-universal terms.

---

## 5. Model Development & Serialized Artifacts

The notebooks train two primary linear model families on TF-IDF features, plus two ablated SVM variants designed to probe dataset shortcuts:

1. **Logistic Regression (`lr_model`):** `LogisticRegression(max_iter=1000, random_state=42)` on the full cleaned WELFake dataset.
2. **Original WELFake Linear SVM (`svm_model`):** `LinearSVC(random_state=42, max_iter=2000)` on the full cleaned WELFake dataset (`63,678` rows). Saved to `../models/welfake_svm_original.joblib`.
3. **Reuters-Excluded Linear SVM (`svm_nr`):** Trained on the `44,266`-row subset after removing `19,412` articles matching the Reuters dateline regex `^\s*[A-Z\s,./-]+\s*\(Reuters\)\s*-`. Purpose: measure performance when the strongest publisher-dateline shortcut is removed. Saved to `../models/welfake_svm_reuters_excluded.joblib`.
4. **Metadata-Cleaned Linear SVM (`svm_meta`):** Uses the same Reuters-excluded subset (`44,266` rows) with regex removal of the formatting phrases `"Getty Images"` and `"Featured image"` from both `title` and `text`. Purpose: test sensitivity to recurring scraping/image-credit artifacts. Saved to `../models/welfake_svm_metadata_cleaned.joblib`.

Each `.joblib` bundle stores a dictionary `{"model": <LinearSVC>, "vectorizer": <TfidfVectorizer>}` so external validation always transforms text with the exact matching vocabulary. Additionally, the top 30 Fake-associated and top 30 Real-associated features from the metadata-cleaned SVM were exported to `../reports/metadata_cleaned_feature_analysis.csv`.

> **Notebook Execution-Order Audit Note:** Both `03_model_training.ipynb` and `04_external_validation.ipynb` show evidence of out-of-order re-execution during label debugging (for example, `df_no_reuters` and `df_cleaned_metadata` labels were flipped multiple times across cells, and early ISOT validation cells printed inverted accuracies such as `0.0088`, `0.0277`, and `0.0288`). The final saved cells in `03_model_training.ipynb` (execution counts `74`, `80`, and `81`) and the final fresh validation run in `04_external_validation.ipynb` (execution counts `24–26`) use the consistent semantic convention `0 = Fake, 1 = Real`. All metrics reported below are drawn from those final consistent runs.

---

## 6. Experimental Results

WELFake held-out evaluation, ISOT external validation, and diagnostic baselines are reported separately and never combined into a single performance figure. Neither benchmark constitutes proof of real-world fact-checking capability.

### 6.1 WELFake Held-Out Test Evaluation (Group-Aware 80/20 Split)

| Model | Test Size | Accuracy | Fake P / R / F1 | Real P / R / F1 | Macro F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 12,573 | **0.9497** | 0.94 / 0.94 / 0.94 | 0.95 / 0.96 / 0.95 | 0.95 | `[[5272, 325], [308, 6668]]` |
| **Original Linear SVM** | 12,573 | **0.9613** | 0.96 / 0.95 / 0.96 | 0.96 / 0.97 / 0.97 | 0.96 | `[[5333, 264], [223, 6753]]` |
| **Reuters-Excluded SVM** | 9,286 | **0.9485** | 0.96 / 0.97 / 0.96 | 0.93 / 0.91 / 0.92 | 0.94 | `[[6064, 219], [259, 2744]]` |
| **Metadata-Cleaned SVM** | 9,286 | **0.9458** | 0.95 / 0.97 / 0.96 | 0.93 / 0.90 / 0.92 | 0.94 | `[[6074, 209], [294, 2709]]` |

*Note on Original SVM Subgroups (WELFake test set):* On the `4,009` Reuters-dateline test articles (all Real), Original SVM reached **0.9993** accuracy (`1.00` F1 on Real). On the `8,564` non-Reuters test articles, accuracy dropped to **0.9435** (Fake P/R/F1: `0.96/0.95/0.96`, Real P/R/F1: `0.91/0.93/0.92`, Macro F1: `0.94`).

### 6.2 ISOT External Validation (`n = 44,689`: Fake = 23,478, Real = 21,211)

| Model | Subset | Accuracy | Fake P / R / F1 | Real P / R / F1 | Macro F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Original SVM** | Full ISOT (44,689) | **0.9912** | 1.00 / 0.98 / 0.99 | 0.98 / 1.00 / 0.99 | 0.99 | `[[23094, 384], [8, 21203]]` |
| **Reuters-Excluded SVM** | Full ISOT (44,689) | **0.9723** | 0.96 / 0.99 / 0.97 | 0.99 / 0.95 / 0.97 | 0.97 | `[[23204, 274], [966, 20245]]` |
| **Metadata-Cleaned SVM** | Full ISOT (44,689) | **0.9712** | 0.96 / 0.99 / 0.97 | 0.99 / 0.95 / 0.97 | 0.97 | `[[23207, 271], [1017, 20194]]` |
| **Original SVM** | Non-Reuters (25,265) | **0.9846** | 1.00 / 0.98 / 0.99 | 0.82 / 1.00 / 0.90 | 0.95 | `[[23094, 384], [5, 1782]]` |
| **Reuters-Excluded SVM** | Non-Reuters (25,265) | **0.9885** | 1.00 / 0.99 / 0.99 | 0.87 / 0.99 / 0.92 | 0.96 | `[[23204, 274], [16, 1771]]` |
| **Metadata-Cleaned SVM** | Non-Reuters (25,265) | **0.9886** | 1.00 / 0.99 / 0.99 | 0.87 / 0.99 / 0.93 | 0.96 | `[[23207, 271], [16, 1771]]` |

*Note:* The non-Reuters ISOT subset contains `23,478` Fake and only `1,787` Real articles, so Real-class precision is much more sensitive to false positives.

### 6.3 Diagnostic Baselines

| Experiment | Dataset | Features Used | Accuracy | Fake P / R / F1 | Real P / R / F1 | Macro F1 | Confusion Matrix |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority-Class Dummy** | WELFake (12,573) | None (always predicts `1`) | **0.5548** | 0.00 / 0.00 / 0.00 | 0.55 / 1.00 / 0.71 | 0.36 | — |
| **Article-Length-Only LR** | WELFake (12,573) | `title_length`, `text_length` | **0.7018** | 0.73 / 0.52 / 0.61 | 0.69 / 0.85 / 0.76 | 0.68 | `[[2923, 2674], [1075, 5901]]` |
| **Source-Keyword-Only LR** | WELFake (12,573) | 10 binary keyword flags | **0.8988** | 0.87 / 0.91 / 0.89 | 0.92 / 0.89 / 0.91 | 0.90 | `[[5090, 507], [765, 6211]]` |
| **Reuters-Dateline Rule** | ISOT (44,689) | Regex match `is_reuters` | **0.9600** | 0.93 / 1.00 / 0.96 | 1.00 / 0.92 / 0.96 | 0.96 | `[[23478, 0], [1787, 19424]]` |
| **Subject-Only Rule** | ISOT (44,689) | `subject` in `{politicsNews, worldnews}` | **1.0000** | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | `[[23478, 0], [0, 21211]]` |

*(Exact unrounded accuracies recorded in notebook outputs: Article-length LR `0.701821363238686`, Majority-class `0.5548397359420981`, Source-keyword LR `0.8988308279646863`, Reuters-excluded SVM `0.9485246607796683`, Metadata-cleaned SVM `0.9458324359250485`; ISOT Original SVM `0.991228266463783`, Reuters-excluded SVM `0.9722526796303341`, Metadata-cleaned SVM `0.9711785898095728`.)*

---

## 7. Dataset Bias & Shortcut Investigation

A central contribution of NewsGuard-ML is auditing *why* linear models achieve ~94–99% accuracy on these benchmarks. The investigation uncovered multiple strong dataset-construction shortcuts:

### A. Reuters Dateline Association in WELFake
* `19,412` cleaned WELFake records matched the Reuters dateline regex `^\s*[A-Z\s,./-]+\s*\(Reuters\)\s*-`, and **all 19,412** belonged to the same class (semantic `Real News`, raw `label = 0`).
* A classifier can learn tokens like `reuters`, `washington reuters`, and `moscow reuters` as high-confidence class shortcuts instead of evaluating journalistic content.

### B. Reuters Dateline Association in ISOT
* In ISOT, `19,424` articles carried a Reuters dateline: **all 19,424** were `Real News` (`91.58%` of Real articles), and **0** were `Fake News`.
* A single-rule Reuters-only heuristic achieved **96.00%** accuracy on ISOT (`[[23478, 0], [1787, 19424]]`).

### C. ISOT `subject` Field Separation (Confounding, Not Direct Leakage)
* The `subject` column perfectly partitioned ISOT:
  * Fake (`0`): `News` (9,050), `politics` (6,838), `left-news` (4,459), `Government News` (1,570), `US_News` (783), `Middle-east` (778).
  * Real (`1`): `politicsNews` (11,220), `worldnews` (9,991).
* A subject-only rule achieved **100%** accuracy.
* **Important distinction:** `subject` was **never** passed into the TF-IDF classifiers, so this is evidence of **dataset-construction confounding** (different source/category pools), not direct feature leakage into the trained models.

### D. Source-Keyword-Only Experiment (10 Keywords)
Using only binary presence flags for 10 manually selected outlet names (`Reuters`, `Breitbart`, `Associated Press`, `The New York Times`, `Washington Post`, `CNN`, `BBC`, `Fox News`, `The Guardian`, `Daily Mail`), a balanced Logistic Regression achieved **89.88%** accuracy on WELFake. The strongest learned coefficients were `Reuters` (+5.6021), `The New York Times` (+3.6303), `Breitbart` (+3.0072), and `Associated Press` (+1.4927).
* While concerning, this diagnostic does **not** prove the full 50,000-feature SVM relies exclusively on those 10 words; rather, it demonstrates that publisher mentions alone carry strong predictive signal in WELFake.

### E. Article-Length-Only Baseline
Using only two numeric features (`title_length` and `text_length`), Logistic Regression achieved **70.18%** accuracy (well above the 55.48% majority-class baseline), reflecting structural differences: Fake titles averaged `81.50` chars (`std = 29.87`) vs. Real `68.81` chars (`std = 14.40`), and Fake bodies averaged `3,009.17` chars vs. Real `3,498.91` chars.

### F. Keyword-Filtered Subset (Not Adopted)
Removing any article containing at least one of the 10 source keywords eliminated `39,670` articles and left `24,008` records—**heavily imbalanced** (`21,480` Fake vs. `2,528` Real), yielding a majority-class baseline of **89.47%**. Because simply predicting Fake for every row achieves ~89.5%, this subset was **not** adopted as a training set.

### G. Metadata-Cleaned SVM Feature Coefficients (Predictive Associations)
Under the corrected semantic convention (`0 = Fake News`, `1 = Real News`), `LinearSVC` assigns **negative** weights to features associated with class `0` (Fake) and **positive** weights to features associated with class `1` (Real). Inspecting the top coefficients from `svm_meta` confirms that scraping, attribution, and temporal cues remained prominent even after removing Reuters datelines and `"Getty Images"` / `"Featured image"`:
* **Fake-associated (negative coefficients, pushing toward `label = 0`):** `twitter com` (-5.0753), `flickr` (-4.3065), `video` (-4.1692), `breaking` (-4.0502), `com` (-3.4309), `read` (-3.3922), `year old` (-3.3803), `anti` (-3.2388), `october` (-3.1856), `hillary` (-2.9652), `entire story` (-2.9611), `november 2016` (-2.4885), `screen capture` (-2.1397).
* **Real-associated (positive coefficients, pushing toward `label = 1`):** `breitbart` (+7.3062), `reuters` (+6.6356), `follow` (+4.9702), `president donald` (+4.6866), `york times` (+4.3288), `said` (+4.2598), `2017` (+3.5141), `twitter` (+3.4375), `follow twitter` (+3.0504), `mr` (+2.8069), `ms` (+2.6750), `factbox` (+2.5535).

*Interpretation Note:* These coefficients represent **predictive associations** learned by the linear hyperplane in the WELFake TF-IDF feature space—they are **not** causal explanations of why an article is true or false.

**Overall Interpretation:** High benchmark accuracy in NewsGuard-ML reflects a combination of stylistic/topical cues **and** substantial source, formatting, and collection-era shortcuts. It should not be interpreted as reliable detection of subtle misinformation from unseen publishers or current events.

---

## 8. Limitations

* **Dataset-Specific Labeling:** Models learn WELFake's source-level label definitions rather than ground-truth veracity of individual claims.
* **Dataset Confounding & Source Shortcuts:** Even after Reuters-dateline removal and stripping `"Getty Images"` / `"Featured image"`, outlet names (`breitbart`, `reuters`, `york times`), social links (`twitter com`, `flickr`), and formatting phrases (`entire story`, `screen capture`) remain dominant predictive features.
* **Temporal Distribution Shift:** Both WELFake and ISOT heavily reflect 2016–2017 U.S. political news (e.g., `november 2016` vs. `2017` in top SVM weights), limiting generalizability to modern news cycles, topics, and phrasing.
* **Cross-Dataset Overlap & Confounding:** ISOT shares similar 2016–2017 political coverage, a Reuters-heavy Real News pool (`91.58%`), and perfectly separated `subject` labels, limiting its independence as an external benchmark.
* **TF-IDF Limitations:** Bag-of-n-grams representations cannot capture factual entailment, discourse structure, sarcasm, or multi-sentence semantic reasoning—and cannot verify whether individual claims are true.
* **Reproducibility Gaps in Notebook State:** Out-of-order cell execution during label debugging means the notebooks should be re-run cleanly from top to bottom for an unambiguous linear execution history.

---

## 9. Future Work (Not Yet Implemented)

The following items are **not** implemented in the supplied notebooks and represent planned next steps:

1. **Systematic Error Analysis:** Conduct qualitative reviews of false positives and false negatives (especially non-Reuters Real articles misclassified as Fake) and compute calibrated probabilities (`CalibratedClassifierCV`) rather than raw `LinearSVC` margins.
2. **Production Deployment & API Integration:** Package the serialized `.joblib` model-vectorizer bundle behind a REST API (e.g., FastAPI) or lightweight web interface with input validation and automated tests.
3. **Monitoring & Drift Detection:** Add logging, prediction-distribution monitoring, and periodic re-evaluation pipelines to track temporal and publisher drift.
4. **Deterministic Pipeline Refactoring:** Consolidate notebook cells into modular Python scripts (or a single `sklearn.pipeline.Pipeline`) with a single upfront label-mapping step.
5. **True Out-of-Domain Evaluation & Attribution Masking:** Benchmark on post-2017, multi-publisher datasets held out by source/domain, and uniformly mask URLs, social handles, datelines, and outlet names before vectorization.
6. **Contextual Language Models:** Compare fine-tuned transformer baselines (e.g., DistilBERT/DeBERTa) against linear models specifically under out-of-publisher evaluation.