# Student Academic Performance Prediction — University Presentation (10 Slides + 3–5 Minute Speaking Script)

*Target Duration: 4 minutes (fits comfortably within 3–5 minutes)*  
*PowerPoint File: `docs/Student_Performance_Presentation.pptx`*

---

## Slide 1: Project Introduction
**Title:** Student Academic Performance Prediction Using Supervised Machine Learning  
**Subtitle:** University Machine Learning Bootcamp — End-to-End Practical Project  
- **Goal:** Identify Mathematics students at risk of failing *before* the final exam so teachers can offer early academic support.
- **Type:** Supervised Learning — Binary Classification (`PASS` vs. `FAIL`).
- **Tools:** Python, Google Colab, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn.

---

## Slide 2: Problem Statement and Target Definition
- **Problem:** Struggling students are often noticed only *after* final grades are released, when it is too late to help.
- **Target Variable (Derived from Final Grade `G3`, scale 0–20):**
  - **PASS (`1`):** `G3 >= 10` — **265 students (67.1%)**
  - **FAIL (`0`):** `G3 < 10` — **130 students (32.9%)**
- **Prediction Timing (No Leakage):** Run *after* Period 1 (`G1`) and Period 2 (`G2`) grades, *before* the final exam (`G3`). **`G3` is strictly excluded from inputs.**
- **Success Metric:** High **FAIL Recall** (catching nearly all failing students) + strong **Macro-F1** above a majority-class baseline.

---

## Slide 3: Real Public Dataset (UCI Student Performance)
- **Source:** Official UCI Machine Learning Repository (`student-mat.csv`, Cortez & Silva, 2008).
- **Size:** **395 students × 33 columns** (`16` numerical, `17` categorical).
- **Data Quality:** `0` missing values, `0` duplicate records.
- **Key Insights from EDA:**
  - Moderate ~2:1 class imbalance (`67.1% PASS` vs. `32.9% FAIL`).
  - `G2` (`r = 0.72`) and `G1` (`r = 0.67`) strongly correlate with passing; `failures` (`r = -0.34`) correlates negatively.
  - `absences` is strongly right-skewed (`median = 4`, `max = 75`).
- **Visual:** `outputs/figures/05_features_vs_target.png`

---

## Slide 4: Ethical Feature Selection & Leak-Free Preprocessing
- **Selected Features (14 total):**
  - *Numerical (8):* `G1`, `G2`, `studytime`, `failures`, `absences`, `traveltime`, `freetime`, `goout`.
  - *Categorical (6):* `schoolsup`, `famsup`, `paid`, `activities`, `higher`, `internet`.
- **Excluded Features:**
  - `G3` — dropped to prevent **target leakage**.
  - 18 demographic/sensitive attributes (`sex`, `age`, `address`, `Mjob`, `Fjob`, `Medu`, `Fedu`, etc.) — excluded to reduce socioeconomic and demographic bias.
- **Leak-Free Pipeline:**
  - Stratified **80/20 Train/Test Split** (`316` train / `79` unseen test, `random_state=42`).
  - Scikit-learn `ColumnTransformer` + `Pipeline` (`SimpleImputer`, `StandardScaler` for LR & KNN, `OneHotEncoder`), fitted **strictly on training data**.

---

## Slide 5: Machine Learning Algorithms & Tuning
1. **DummyClassifier Baseline (`most_frequent`):** Always predicts `PASS` → `67.1%` accuracy, **`0.0%` FAIL Recall** (benchmark to beat).
2. **Logistic Regression:** Linear model with sigmoid probabilities; fast, calibrated, and interpretable.
3. **Decision Tree Classifier:** Flowchart of `IF-ELSE` rules; default unpruned tree **overfit** (`100%` train accuracy vs. `84.8%` test).
4. **K-Nearest Neighbors (KNN):** Classifies students using similar scaled neighbors (`k=5`, tuned to `k=7`).
- **Fair Selection & Tuning:** All model selection and `GridSearchCV` hyperparameter tuning used **5-Fold Stratified Cross-Validation on training data ONLY**.

---

## Slide 6: Predictions & Error Analysis
- **Unseen Test Set Predictions (`79` students):**
  - Clear passing (`G2 >= 11`) and clearly struggling (`G2 <= 7`) students predicted with high confidence.
  - **Every single error** by the initial Logistic Regression model occurred on **borderline students** (`G2` of `8–10`, final `G3` of `9–11`, within ±1 point of passing!).
- **Hypothetical Student Examples *(Clearly Non-Real)*:**
  - *At-Risk Profile* (`G1=8, G2=8, studytime=1, failures=1, absences=14`) → Predicted **FAIL** (`P(PASS) = 17.7%` LR / `4.0%` Tuned DT).
  - *Strong Profile* (`G1=14, G2=15, studytime=3, failures=0, absences=2`) → Predicted **PASS** (`P(PASS) = 99.95%` LR / `100%` Tuned DT).

---

## Slide 7: Evaluation Results & Model Improvements

| Model | 5-Fold CV Macro-F1 | Train Acc | Test Acc | Test FAIL Recall | Test Macro-F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline | 0.402 | 67.1% | 67.1% | **0.0%** | 0.402 | 0.500 |
| Logistic Regression (Default) | 0.892 | 93.4% | 83.5% | 84.6% | 0.822 | 0.939 |
| Decision Tree (Default) | 0.861 | 100.0% | 84.8% | 88.5% | 0.837 | 0.857 |
| KNN (Default, k=5) | 0.788 | 89.6% | 82.3% | 73.1% | 0.799 | 0.830 |
| Tuned Logistic Regression | 0.900 | 92.7% | 84.8% | 92.3% | 0.839 | 0.943 |
| **Tuned Decision Tree (`max_depth=2`) — FINAL** | **0.923** | **93.0%** | **87.3%** | **96.2%** | **0.866** | **0.941** |

- **Key Result:** Pruning the Decision Tree cured overfitting and caught **25 out of 26 actual failing students** on the unseen test set (only 1 missed!).
- **Visual:** `outputs/figures/12_improvement_comparison.png`

---

## Slide 8: Feature Importance & Interpretation
- **`G2` (Second Period Grade)** is by far the #1 predictor across all methods (`+3.91` LR coefficient; `75.5%` DT Gini importance).
- **`G1`**, **`absences`**, and **`failures`** provide secondary predictive signal.
- **Simple, Transparent Final Tree Rule (`max_depth=2`):** Teachers can inspect and understand every split directly — no "black box."
- **Important Caution:** **Correlation ≠ Causation.** Features indicate statistical risk patterns, not guaranteed causes.
- **Visual:** `outputs/figures/11_feature_importance.png`

---

## Slide 9: Limitations, Fairness & Ethics
- **Limitations:**
  - Small dataset (`395` students; `79` test) from two Portuguese schools in 2005–2006.
  - Missing personal context (illness, exam anxiety, sudden late-term effort).
  - Student performance is dynamic — struggling students can improve!
- **Fairness & Ethics:**
  - Removed 18 demographic/family attributes to minimize socioeconomic bias, though proxy bias can still exist.
  - Risk flags must trigger **support**, never negative labels or self-fulfilling prophecies.
  - **Academic Demonstration Only:** Must **never** replace teachers' judgment in real student decisions.

---

## Slide 10: Conclusion & Key Takeaways
- Built a complete, leak-free, reproducible **Supervised Classification** pipeline using real UCI student data.
- Beat the `DummyClassifier` baseline decisively across all metrics (`+20.2%` test accuracy, `+96.2%` FAIL recall).
- Diagnosed Decision Tree overfitting and fixed it with depth pruning (`max_depth=2`), achieving **87.3% Test Accuracy**, **0.866 Macro-F1**, and **96.2% FAIL Recall (25/26)**.
- Demonstrated responsible, transparent ML designed to **assist — never replace — educators**.
- **Thank you! Questions?**

---

# 3–5 Minute Speaking Script (Simple English)

*(Estimated Speaking Time: ~4 minutes at a natural, clear pace)*

### Slide 1 — Introduction (25 seconds)
"Good morning everyone. Today I am presenting my end-to-end Supervised Machine Learning project: **Student Academic Performance Prediction**. The main goal of this project is to predict whether a Mathematics student is likely to **PASS** or **FAIL** before the final exam, so teachers can provide extra tutoring and academic support early. I built the complete workflow in Python and Google Colab using Pandas, Seaborn, Matplotlib, and Scikit-learn."

### Slide 2 — Problem & Target (25 seconds)
"In many schools, struggling students are noticed only after final results come out — when it is too late to help. Because we want to predict one of two categories — PASS or FAIL — this is a **Supervised Classification** problem. Using the final Mathematics grade `G3` on a 0 to 20 scale, we define **PASS** as `G3` greater than or equal to 10, and **FAIL** as `G3` below 10. Crucially, `G3` is used only to create the target and is completely removed from model inputs. Our model is designed to run after Period 1 (`G1`) and Period 2 (`G2`) grades are available, before the final exam."

### Slide 3 — Dataset (25 seconds)
"We used the real, publicly available **UCI Student Performance Mathematics dataset (`student-mat.csv`)**, which contains **395 students** and **33 columns**, with zero missing values and zero duplicates. In our exploratory analysis, 67.1% of students passed and 32.9% failed — roughly a 2-to-1 ratio. Charts showed strong separation in second-period grades `G2`, a clear drop in passing rates for students with past failures, and heavily skewed school absences."

### Slide 4 — Feature Selection & Preprocessing (30 seconds)
"To build a fair and leak-free model, we made two careful choices. First, we dropped `G3` to prevent data leakage and excluded 18 demographic and family-background columns — such as gender, address, and parents' jobs — so the model focuses purely on **14 academic, study-habit, attendance, and support features**. Second, we performed a stratified **80/20 train-test split** — 316 training students and 79 unseen test students — *before* fitting any preprocessing. Using a Scikit-learn `ColumnTransformer` and `Pipeline`, we applied median imputation, `StandardScaler` for Logistic Regression and KNN, and `OneHotEncoder` for categorical variables strictly on training data."

### Slide 5 — Models & Baseline (25 seconds)
"We trained three supervised classifiers: **Logistic Regression**, **Decision Tree**, and **K-Nearest Neighbors**, and compared them against a **DummyClassifier** baseline that always predicts PASS. We selected our models fairly using **5-fold stratified cross-validation on the training set only**, prioritizing **Macro-F1** and **FAIL Recall** — because missing a failing student is far more harmful than giving a borderline student an extra check-in."

### Slide 6 — Predictions & Error Analysis (25 seconds)
"When inspecting predictions on the unseen test set, our models handled clear PASS and FAIL cases accurately. Interestingly, **every single mistake** made by our initial Logistic Regression model happened on borderline students whose second-period grades were 8 to 10 and whose final grades landed at 9 or 10 — just one point from the cutoff. We also tested two clearly labeled hypothetical student profiles to verify sensible probability outputs."

### Slide 7 — Evaluation & Improvements (35 seconds)
"Here are our real experimental results. The Dummy Baseline achieved 67.1% accuracy simply by predicting PASS for everyone, which gave **0% FAIL Recall**. All three ML models beat the baseline strongly. However, our overfitting check revealed that the default Decision Tree scored **100% on training data** but dropped to 84.8% on test data — classic overfitting. By running `GridSearchCV` on training data to prune tree depth to **`max_depth = 2`**, we eliminated overfitting and achieved our best overall model: **0.923 CV Macro-F1**, **87.3% Test Accuracy**, **0.866 Test Macro-F1**, **0.941 ROC-AUC**, and **96.2% FAIL Recall** — catching **25 out of 26** actual failing students on the unseen test set!"

### Slide 8 — Interpretation (20 seconds)
"Across Logistic Regression coefficients, Decision Tree importances, and Permutation Importance, **`G2`** is overwhelmingly the most important predictor, followed by **`G1`**, **`absences`**, and past **`failures`**. And remember: feature importance reflects statistical correlation, not causation."

### Slide 9 — Limitations & Fairness (25 seconds)
"We must also be honest about limitations. The dataset is small — 395 students from two Portuguese schools — and cannot capture personal circumstances like health or sudden late-term effort. Ethically, risk predictions must never be used to label or discourage students; they should only help teachers offer supportive tutoring. This project is strictly an **academic demonstration**, never a replacement for teachers' decisions."

### Slide 10 — Conclusion (15 seconds)
"To conclude, we built a clean, leak-free, reproducible Machine Learning project that beats the baseline, fixes overfitting through cross-validated pruning, and catches over 96% of at-risk students on the test set while keeping fairness and human oversight at the center. Thank you very much — I am happy to answer any questions!"
