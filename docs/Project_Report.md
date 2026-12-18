# Student Academic Performance Prediction Using Supervised Machine Learning

**University Machine Learning Bootcamp — End-to-End Project Report**

---

## 1. Introduction

Academic underperformance in secondary-school and undergraduate Mathematics is a widespread educational challenge. Students who fall behind early often struggle to recover before final examinations, leading to course failure, delayed graduation, or loss of confidence. While schools routinely record mid-term grades, attendance logs, and study-support indicators, these records are rarely analyzed systematically to alert teachers before final grading takes place.

This project presents a complete, reproducible, end-to-end **Supervised Machine Learning** solution designed to predict whether a student will **PASS** or **FAIL** their final Mathematics course. Using real data from the **UCI Machine Learning Repository (Student Performance – `student-mat.csv`)**, we construct leak-free Scikit-learn preprocessing pipelines, compare three distinct classification algorithms (**Logistic Regression**, **Decision Tree**, and **K-Nearest Neighbors**) against a **DummyClassifier** baseline, diagnose overfitting, interpret feature importance, and validate hyperparameter improvements through cross-validation.

---

## 2. Background

Supervised Machine Learning learns mathematical decision patterns from labeled historical records so that predictions can be made for new, unseen instances. When the target variable belongs to discrete categories — here, `PASS` (`1`) versus `FAIL` (`0`) — the task is a **binary classification** problem.

The **UCI Student Performance Dataset** (Cortez & Silva, 2008) is a widely respected educational data mining benchmark collected from two Portuguese public secondary schools (*Gabriel Pereira* and *Mousinho da Silveira*). Each student record includes three sequential Mathematics period grades (`G1`, `G2`, and final grade `G3`, each scored from `0` to `20`), alongside attendance, past class failures, study habits, school/family support, and demographic background variables. Under the Portuguese grading system, a final grade of **`G3 >= 10`** constitutes a **PASS**, while **`G3 < 10`** constitutes a **FAIL**.

---

## 3. Problem Statement

Teachers often lack an objective, early-warning mechanism to identify students at risk of failing Mathematics before final assessments (`G3`) occur. Relying purely on intuition can leave borderline students without timely tutoring or mentoring.

- **Prediction Task:** Binary classification (`PASS` if `G3 >= 10`; `FAIL` if `G3 < 10`).
- **Prediction Timing:** Explicitly defined as a **pre-final intervention model**, executed after Period 1 (`G1`) and Period 2 (`G2`) grades are available and *before* the final examination (`G3`).
- **Primary Users & Decisions:** Mathematics instructors and academic advisors prioritizing tutoring sessions, revision clinics, and attendance check-ins.
- **Definition of Success:** Substantially outperforming a majority-class baseline on **Macro-F1** and **Accuracy**, while achieving **high Recall on the `FAIL` class** so that genuinely at-risk students are rarely missed.

---

## 4. Objectives

1. Acquire, inspect, and statistically explore the official UCI Mathematics dataset (`student-mat.csv`).
2. Define a clear, leak-free binary classification target (`G3 >= 10`) while strictly excluding `G3` from input features and excluding sensitive demographic attributes to promote fairness.
3. Build reproducible Scikit-learn preprocessing pipelines (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`) fitted exclusively on the training partition.
4. Train and fairly compare **Logistic Regression**, **Decision Tree**, and **K-Nearest Neighbors (KNN)** against a **DummyClassifier** baseline using 5-fold stratified cross-validation on training data.
5. Evaluate models using Accuracy, Precision, Recall (especially `FAIL` Recall), F1-score, Confusion Matrices, ROC-AUC, and Overfitting/Underfitting diagnostics.
6. Interpret key predictive features, test targeted hyperparameter and feature-selection improvements, and critically assess real-world applicability, limitations, and ethical risks.

---

## 5. Dataset Description

### 5.1 Source & Summary Statistics
- **Official Source:** UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/320/student+performance
- **File Used:** `student-mat.csv` (Mathematics course, semicolon-delimited)
- **Records & Columns:** **395 students** and **33 columns** (`16` numerical, `17` categorical)
- **Data Quality:** **0 missing values** and **0 duplicate rows**
- **Target Balance:** **265 PASS (67.09%)** and **130 FAIL (32.91%)**

| Numerical Attribute | Mean | Std Dev | Min | Median (50%) | Max | Correlation with PASS Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `G1` (Period 1 Grade) | 10.91 | 3.32 | 3 | 11.0 | 19 | `+0.665` |
| `G2` (Period 2 Grade) | 10.71 | 3.76 | 0 | 11.0 | 19 | `+0.725` |
| `G3` (Final Grade — *Target Source Only*) | 10.42 | 4.58 | 0 | 11.0 | 20 | `+0.770` *(by definition)* |
| `studytime` (1: <2h to 4: >10h/week) | 2.04 | 0.84 | 1 | 2.0 | 4 | `+0.075` |
| `failures` (Past Class Failures) | 0.33 | 0.74 | 0 | 0.0 | 3 | `-0.338` |
| `absences` (School Absences) | 5.71 | 8.00 | 0 | 4.0 | 75 | `-0.092` |

### 5.2 Exploratory Visualizations

![Target Variable Distribution](../outputs/figures/01_target_distribution.png)

*Figure 1: Target distribution showing moderate ~2:1 class imbalance (67.1% PASS vs. 32.9% FAIL).*

![Weekly Study Time Distribution](../outputs/figures/02_studytime_distribution.png)

*Figure 2: Distribution of weekly study time categories; 50.1% of students report 2–5 hours/week.*

![Previous Grades Distribution](../outputs/figures/03_previous_grades_distribution.png)

*Figure 3: First period (`G1`) and second period (`G2`) grade distributions relative to the passing threshold of 10.*

![School Absences Distribution](../outputs/figures/04_absences_distribution.png)

*Figure 4: Strongly right-skewed distribution of school absences (median 4, maximum 75), highlighting the need for feature scaling in distance-based and linear models.*

![Features vs Target](../outputs/figures/05_features_vs_target.png)

*Figure 5: Clear visual separation in `G2` between FAIL and PASS outcomes, steep drop in pass rates with past class failures, and slightly higher absence spread among failing students.*

![Correlation Heatmap](../outputs/figures/06_correlation_heatmap.png)

*Figure 6: Correlation heatmap confirming strong positive association of `G2` (`0.72`) and `G1` (`0.67`) with `PASS`, and negative association for `failures` (`-0.34`).*

---

## 6. Methodology

To maintain strict scientific rigor and prevent data leakage, the project follows a disciplined 10-stage workflow:

1. **Target Creation:** Derive binary `target = 1` (`G3 >= 10`) and `0` (`G3 < 10`).
2. **Feature Selection:** Drop `G3` (target leakage) and 18 sensitive/demographic attributes, retaining **14 academic, study-habit, attendance, and educational-support features**.
3. **Stratified Train/Test Split:** Partition data into **80% Training (`316` students: 212 PASS, 104 FAIL)** and **20% Unseen Testing (`79` students: 53 PASS, 26 FAIL)** using `train_test_split(..., test_size=0.20, random_state=42, stratify=y)`.
4. **Leak-Free Pipeline Construction:** Wrap `SimpleImputer`, `StandardScaler` (for LR and KNN), and `OneHotEncoder` inside `ColumnTransformer` and `Pipeline` so preprocessing parameters are fitted strictly on training folds.
5. **Training-Only Cross-Validation:** Use **5-Fold Stratified Cross-Validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)** on `X_train` to select initial models and tune hyperparameters via `GridSearchCV` (optimizing **Macro-F1**).
6. **Held-Out Test Evaluation:** Evaluate on `X_test` only after model training and tuning, comparing all models against a `DummyClassifier(strategy="most_frequent")` baseline.

---

## 7. Data Preprocessing

### 7.1 Selected vs. Excluded Features
- **Selected Numerical Features (8):** `G1`, `G2`, `studytime`, `failures`, `absences`, `traveltime`, `freetime`, `goout`.
- **Selected Categorical Features (6):** `schoolsup`, `famsup`, `paid`, `activities`, `higher`, `internet`.
- **Excluded — Target Leakage (1):** `G3` (directly defines `target`).
- **Excluded — Demographic & Sensitive Attributes (18):** `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `guardian`, `nursery`, `romantic`, `famrel`, `Dalc`, `Walc`, `health`. Excluding protected and family-background traits prevents the classifier from directly penalizing students based on gender, rural residence, or parental occupation/education.

### 7.2 Scikit-learn Pipeline Design
- **Numerical Pipeline:** `SimpleImputer(strategy="median")` followed by `StandardScaler()` for **Logistic Regression** and **KNN** (because both are sensitive to feature magnitude — e.g., `absences` ranges `0–75` while `studytime` ranges `1–4`). For **Decision Tree**, scaling is omitted because threshold splits are scale-invariant and unscaled grade cutoffs remain human-readable.
- **Categorical Pipeline:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`, expanding the 6 binary yes/no columns into 12 indicator columns (total **20 encoded features**).

---

## 8. Algorithms

1. **DummyClassifier (`strategy="most_frequent"` — Baseline):** Predicts `PASS` for every student without inspecting features. Establishes the minimum score any meaningful ML model must beat.
2. **Logistic Regression:** Models log-odds of passing as a linear weighted sum of standardized features passed through a sigmoid function (`P(PASS) ∈ [0, 1]`). Fast, interpretable, and well-suited for tabular binary classification.
3. **Decision Tree Classifier:** Recursively partitions students using `IF-ELSE` feature thresholds minimizing Gini impurity. Captures non-linear cutoffs naturally (such as the grade-10 passing threshold) and produces transparent rules, though unconstrained depth causes overfitting.
4. **K-Nearest Neighbors (KNN):** Classifies each new student by majority vote among the `K` closest training students in standardized feature space. Intuitive and non-parametric, though sensitive to noisy dimensions and feature scaling.

---

## 9. Experimental Results

### 9.1 Initial Models vs. Baseline (Before Hyperparameter Tuning)

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro-F1 | Train Accuracy | Test Accuracy | Test FAIL Recall | Test Macro-F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline | 0.6709 | 0.4015 | 0.6709 | 0.6709 | 0.0000 | 0.4015 | 0.5000 |
| **Logistic Regression (Default)** | **0.9050** | **0.8921** | 0.9335 | 0.8354 | 0.8462 | 0.8216 | **0.9390** |
| Decision Tree (Default) | 0.8765 | 0.8609 | 1.0000 | 0.8481 | 0.8846 | 0.8366 | 0.8574 |
| KNN (Default, `k=5`) | 0.8259 | 0.7883 | 0.8956 | 0.8228 | 0.7308 | 0.7993 | 0.8298 |

Strictly using 5-fold training CV Macro-F1 (without peeking at the test set), **Logistic Regression** (`0.8921` CV Macro-F1, `±0.0158`) was selected as the strongest initial model.

### 9.2 Hyperparameter Tuning & Feature Selection Experiments (`GridSearchCV` on Training Set Only)

Four systematic improvements were tested via 5-fold training cross-validation:
1. **Decision Tree Pruning (`max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight`):** Selected `max_depth=2, min_samples_split=2, min_samples_leaf=1, class_weight=None`.
2. **Logistic Regression Regularization & Class Weighting (`C`, `class_weight`):** Selected `C=10.0, class_weight="balanced"`.
3. **KNN Tuning (`n_neighbors`, `weights`, `metric`):** Selected `n_neighbors=7, weights="uniform", metric="euclidean"`.
4. **Compact Academic Feature Selection (Top 5 Features: `G1`, `G2`, `failures`, `absences`, `studytime` with Tuned LR):** Selected `C=2.0, class_weight="balanced"`.

| Improved Model | Best CV Macro-F1 (Train) | Train Accuracy | Test Accuracy | Test FAIL Recall | Test Macro-F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuned Decision Tree (`max_depth=2`) — FINAL** | **0.9229** | **0.9304** | **0.8734** | **0.9615** | **0.8656** | 0.9409 |
| Compact LR (Top 5 Academic Features) | 0.9040 | 0.9146 | 0.8481 | 0.9615 | 0.8407 | **0.9586** |
| Tuned Logistic Regression (`C=10, balanced`) | 0.8999 | 0.9272 | 0.8481 | 0.9231 | 0.8388 | 0.9427 |
| Tuned KNN (`k=7`) | 0.8290 | 0.8892 | 0.8228 | 0.7308 | 0.7993 | 0.8661 |

Based strictly on 5-fold training CV Macro-F1 (`0.9229`), **Tuned Decision Tree (`max_depth=2`)** was selected as the **Final Model**.

---

## 10. Model Evaluation

### 10.1 Baseline Comparison & Performance Charts

![Model Performance Comparison](../outputs/figures/07_model_comparison.png)

*Figure 7: Every supervised classifier substantially outperforms the Dummy Baseline (which achieves 67.1% accuracy but 0.0% FAIL recall and 0.402 Macro-F1).*

![Confusion Matrices](../outputs/figures/08_confusion_matrices.png)

*Figure 8: Confusion matrices of the three initial (default) models on the 79-student unseen test set.*

![ROC Curves](../outputs/figures/09_roc_curves.png)

*Figure 9: ROC curves on the unseen test set demonstrating strong discrimination across all three classifiers relative to random guessing (AUC = 0.500).*

### 10.2 Overfitting and Underfitting Analysis

![Overfitting Analysis](../outputs/figures/10_overfitting_analysis.png)

*Figure 10: Training vs. Test Accuracy and Macro-F1 for the default models. The default Decision Tree displays classic overfitting (1.000 train vs. 0.848 test accuracy).*

### 10.3 Final Tuned Model Results

![Original vs Tuned Improvement & Final Confusion Matrix](../outputs/figures/12_improvement_comparison.png)

*Figure 11: Comparison of original vs. tuned models (Macro-F1) and the Final Tuned Decision Tree confusion matrix (25/26 failing students caught; only 1 missed).*

**Final Selected Model (`Tuned Decision Tree, max_depth=2`) — Test Set Classification Report:**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **FAIL (0)** | 0.74 | **0.96** | 0.83 | 26 |
| **PASS (1)** | 0.98 | 0.83 | 0.90 | 53 |
| **Accuracy** | — | — | **0.87** | 79 |
| **Macro Avg** | 0.86 | 0.90 | **0.87** | 79 |
| **Weighted Avg** | 0.90 | 0.87 | 0.88 | 79 |

---

## 11. Discussion

### 11.1 Feature Importance & Error Analysis

![Feature Importance](../outputs/figures/11_feature_importance.png)

*Figure 12: Standardized Logistic Regression coefficients (left) and Decision Tree Gini importances (right).*

- **Dominant Predictive Signal:** Across Logistic Regression (`+3.91` standardized coefficient), Decision Tree (`75.5%` Gini importance), and Permutation Importance (`0.307` Macro-F1 drop), **`G2` (second period grade)** is overwhelmingly the strongest predictor of final `PASS`/`FAIL`, followed by `G1`, `absences`, and `failures`.
- **Why Pruning Worked So Well:** The unconstrained Decision Tree grew deep enough to memorize noise on individual students (100% training accuracy). Restricting depth to `max_depth=2` captured the clean academic boundary around `G2 <= 9.5` while ignoring noisy secondary splits — boosting **Test Accuracy to 87.3%**, **Macro-F1 to 0.866**, and **FAIL Recall to 96.2% (25/26)**.
- **Why Errors Still Occurred:** Inspection of all 13 test errors made by the initial Logistic Regression model revealed that **100% of errors occurred on borderline students** whose `G2` was `8–10` and whose final `G3` landed at `9`, `10`, or `11` (within ±1 point of the passing cutoff). Two students with `G2=8` and 3 past failures improved late in the term to barely pass (`G3=10`), illustrating that human effort and exam-day performance cannot be fully predicted from earlier terms.
- **Hypothetical Student Demonstration (Non-Real Examples):**
  - *Hypothetical At-Risk Student* (`G1=8, G2=8, studytime=1, failures=1, absences=14`): Predicted **FAIL** by both Logistic Regression (`P(PASS)=0.177`) and Tuned Decision Tree (`P(PASS)=0.040`).
  - *Hypothetical Strong Student* (`G1=14, G2=15, studytime=3, failures=0, absences=2`): Predicted **PASS** by both Logistic Regression (`P(PASS)=0.9995`) and Tuned Decision Tree (`P(PASS)=1.000`).
- **Correlation vs. Causation:** High importance or negative coefficients (such as `schoolsup_yes` having a negative coefficient) indicate statistical association — not causation. Students receive extra school support *because* they are struggling, not the reverse.

---

## 12. Fairness and Ethical Considerations

1. **Avoiding Unfair Labeling:** Automated risk flags must never be communicated as deterministic verdicts ("this student will fail"), which can trigger demotivation or self-fulfilling teacher bias. Flags should only trigger positive, voluntary support offers.
2. **Historical & Proxy Bias:** Even after removing 18 demographic/family columns (`sex`, `address`, `Mjob`, `Fjob`, `Medu`, `Fedu`), indirect socioeconomic proxy bias can still exist via `paid` classes, `internet` access, or prior grades (`G1`, `G2`).
3. **Human-in-the-Loop Governance:** Only trained teachers and academic counselors should review model outputs, combining statistical signals with direct personal knowledge of each student.
4. **Academic Demonstration Disclaimer:** This project is strictly an educational demonstration for a university Machine Learning Bootcamp. It is **not** a validated educational system and must **never** replace teachers' judgment or make automated academic decisions.

---

## 13. Limitations

- **Small Sample Size (`N = 395`, `Test = 79`):** One single student changes test accuracy by ~1.27%, creating natural variance across splits.
- **Geographic & Temporal Context:** Data was collected in 2005–2006 from two schools in Portugal; local validation on contemporary Sri Lankan or institutional data is required before real-world use.
- **Missing Context:** Learning disabilities, mental health, family emergencies, teacher quality, and sudden late-semester study effort are absent from the dataset.
- **Honest Tuning Trade-off (KNN):** Tuning KNN (`k=7`) improved CV Macro-F1 (`0.788 → 0.829`) and Test ROC-AUC (`0.830 → 0.866`), but did not improve unseen Test Accuracy (`82.3%`) or FAIL Recall (`73.1%`).

---

## 14. Conclusion

This project successfully delivered a complete, reproducible, leak-free supervised machine learning pipeline for **Student Academic Performance Prediction**. Every supervised model decisively outperformed the majority-class `DummyClassifier` baseline (`67.1%` accuracy, `0.0%` FAIL recall). Diagnosing overfitting in the default Decision Tree (`100%` train vs. `84.8%` test) led directly to targeted depth pruning via 5-fold cross-validation (`max_depth=2`), producing a transparent, high-performing final model with **87.3% Test Accuracy**, **0.866 Macro-F1**, **0.941 ROC-AUC**, and **96.2% FAIL Recall** (identifying **25 out of 26** failing students early). Used responsibly alongside human educators, such interpretable early-warning workflows illustrate how machine learning can support equitable, timely academic intervention.

---

## 15. References

1. Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* In A. Brito & J. Teixeira (Eds.), Proceedings of 5th Future Business Technology Conference (FUBUTEC 2008), pp. 5–12, Porto, Portugal. EUROSIS.
2. UCI Machine Learning Repository (2014). *Student Performance Dataset.* https://archive.ics.uci.edu/dataset/320/student+performance
3. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
4. McKinney, W. (2010). *Data Structures for Statistical Computing in Python.* Proceedings of the 9th Python in Science Conference.
5. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment.* Computing in Science & Engineering, 9(3), 90–95.
6. Waskom, M. L. (2021). *Seaborn: Statistical Data Visualization.* Journal of Open Source Software, 6(60), 3021.
