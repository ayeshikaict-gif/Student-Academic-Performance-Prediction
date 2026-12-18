# Student Academic Performance Prediction Using Supervised Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayeshikaict-gif/Student-Academic-Performance-Prediction/blob/main/Student_Academic_Performance_Prediction.ipynb)

A complete, beginner-friendly, reproducible, end-to-end **Supervised Machine Learning (Binary Classification)** project built for **Day 5 of the Machine Learning Bootcamp** practical assignment and 3–5 minute presentation.

**Author:** Sachini Ayeshika ([`@ayeshikaict-gif`](https://github.com/ayeshikaict-gif))

### Day 5 Bootcamp Submission Mapping
- **Working Google Colab Notebook:** [`Student_Academic_Performance_Prediction.ipynb`](Student_Academic_Performance_Prediction.ipynb) (runs top-to-bottom with 0 errors, text explanations above every code cell, 12 embedded charts).
- **Clean Python Script:** [`src/student_performance_ml.py`](src/student_performance_ml.py)
- **Full Written Report & Interpretation:** [`docs/Project_Report.md`](docs/Project_Report.md)
- **3–5 Minute Presentation & Speaking Script:** [`docs/Student_Performance_Presentation.pptx`](docs/Student_Performance_Presentation.pptx) & [`docs/Presentation_Slides.md`](docs/Presentation_Slides.md)

---

## 1. Project Description

This project develops and evaluates supervised classification models that predict whether a secondary-school Mathematics student is likely to **PASS** or **FAIL** their final Mathematics grade (`G3`), using real historical data from the **UCI Machine Learning Repository**.

- **Target Definition:**
  - **PASS (`1`):** Final Mathematics grade `G3 >= 10` (265 students, **67.09%**)
  - **FAIL (`0`):** Final Mathematics grade `G3 < 10` (130 students, **32.91%**)
- **Prediction Timing (Anti-Leakage Design):** Explicitly defined as a **pre-final early-warning system** executed *after* Period 1 (`G1`) and Period 2 (`G2`) grades are recorded and *before* the final examination (`G3`). `G3` is strictly excluded from all input features.
- **Fairness-Aware Feature Selection:** 18 demographic and sensitive personal-background attributes (`sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `guardian`, `school`, `reason`, `nursery`, `romantic`, `famrel`, `Dalc`, `Walc`, `health`) are excluded from modeling to minimize socioeconomic and demographic bias, leaving **14 academic, study-habit, attendance, and educational-support features**.

---

## 2. Problem Statement

Educators frequently identify struggling Mathematics students only after final exam results are released, when intervention is no longer possible. This project addresses that gap by building a transparent, leak-free supervised classification workflow that flags at-risk students early — prioritizing **high Recall on the `FAIL` class** so teachers can offer timely tutoring, revision plans, and attendance check-ins.

---

## 3. Dataset Source

- **Dataset:** UCI Student Performance Dataset — Mathematics (`student-mat.csv`)
- **Authors:** Paulo Cortez and Alice Silva (University of Minho, Portugal, 2008)
- **Official URL:** https://archive.ics.uci.edu/dataset/320/student+performance
- **Dimensions:** `395` rows × `33` columns (`0` missing values, `0` duplicate records)
- **Raw Feature Breakdown:** `16` numerical columns and `17` categorical columns

---

## 4. Technologies Used

- **Python 3** & **Google Colab / Jupyter Notebook**
- **Pandas** — data loading, inspection, and manipulation
- **NumPy** — numerical computations
- **Matplotlib** & **Seaborn** — statistical and evaluation visualizations
- **Scikit-learn** — `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`, `train_test_split`, `StratifiedKFold`, `GridSearchCV`, `DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`, and classification metrics
- **python-pptx** — generating the PowerPoint presentation deck

---

## 5. Project Structure

```text
Student_Acadamic_Progress_Prediction/
├── data/
│   ├── student-mat.csv                           # Real UCI Mathematics dataset (395 x 33)
│   └── student.txt                               # Official UCI attribute documentation
├── src/
│   └── student_performance_ml.py                 # Modular end-to-end Python ML pipeline
├── docs/
│   ├── Project_Report.md                         # 15-section university project report
│   ├── Presentation_Slides.md                    # 10-slide deck content + 3-5 min speaking script
│   └── Student_Performance_Presentation.pptx     # Ready-to-present PowerPoint deck
├── outputs/
│   ├── figures/                                  # 12 high-resolution EDA & evaluation charts
│   └── results_summary.json                      # Exact executed metrics & predictions
├── Student_Academic_Performance_Prediction.ipynb # Complete 25-section Google Colab notebook
├── requirements.txt                              # Python dependencies
└── README.md                                     # Project documentation
```

---

## 6. Installation Instructions

### Option A: Local Python Environment
```bash
# 1. Clone or open the project directory
cd Student_Acadamic_Progress_Prediction

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Option B: Google Colab
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `Student_Academic_Performance_Prediction.ipynb`.
3. Click **Runtime → Run all**. All required libraries are pre-installed in Colab, and the notebook automatically downloads `student-mat.csv` from the official UCI repository if not already present.

---

## 7. How to Run the Project

### Run the Python Pipeline Script
```bash
python src/student_performance_ml.py
```
This script loads (or downloads) the UCI dataset, generates all 12 plots in `outputs/figures/`, runs 5-fold cross-validation and `GridSearchCV` hyperparameter tuning, prints a summary comparison table, and saves verified results to `outputs/results_summary.json`.

### Run the Jupyter / Colab Notebook
```bash
jupyter notebook Student_Academic_Performance_Prediction.ipynb
```
Execute all cells sequentially from Section 1 to Section 25.

---

## 8. Machine Learning Workflow

1. **Problem Definition:** Supervised binary classification (`PASS` vs. `FAIL`, `G3 >= 10`).
2. **Dataset Collection & EDA:** Inspection of shape, types, missing values, duplicates, distributions, and correlations (`6` EDA visualizations).
3. **Feature Selection & Preprocessing:** Exclude `G3` (target leakage) and 18 sensitive demographic columns; build Scikit-learn `ColumnTransformer` + `Pipeline` (`SimpleImputer`, `StandardScaler` where appropriate, `OneHotEncoder`).
4. **Stratified Train/Test Split:** 80% train (`316` students) / 20% unseen test (`79` students), `random_state=42`, `stratify=y`. All preprocessing fitted **only** on training data.
5. **Model Training & Fair Selection:** Train `DummyClassifier` (most frequent baseline), `LogisticRegression`, `DecisionTreeClassifier`, and `KNeighborsClassifier`; select initial best model strictly via **5-Fold Stratified CV Macro-F1** on training data.
6. **Predictions & Error Analysis:** Inspect 15+ test predictions, highlight all misclassified borderline cases, and test clearly labeled hypothetical student profiles.
7. **Evaluation & Diagnostics:** Accuracy, Precision, Recall (especially **FAIL Recall**), F1-score, Confusion Matrix, ROC-AUC, baseline comparison, and train-vs-test overfitting analysis.
8. **Interpretation:** Logistic Regression coefficients, Decision Tree Gini importances, and Permutation Importance.
9. **Hyperparameter Tuning & Feature Selection:** 5-fold training `GridSearchCV` across all 3 models plus a compact top-5 academic feature experiment, followed by final evaluation on the unseen test set.
10. **Real-World Impact, Limitations & Fairness:** Critical ethical analysis and academic disclaimer.

---

## 9. Evaluation Metrics

Because `PASS` (67.1%) outnumbers `FAIL` (32.9%) roughly 2-to-1, **Accuracy alone is misleading** (a Dummy Baseline guessing `PASS` for everyone gets 67.1% accuracy while catching **0%** of failing students). Therefore, we prioritize:
- **FAIL Recall (Sensitivity for At-Risk Students):** Fraction of actual failing students correctly flagged early.
- **Macro-F1 Score:** Balanced average F1 across both `PASS` and `FAIL` classes.
- **Accuracy, Precision, Confusion Matrix, and ROC-AUC.**

---

## 10. Results

All results below are from actual execution on `student-mat.csv` (`316` train / `79` unseen test, `random_state=42`):

| Model | 5-Fold CV Macro-F1 (Train) | Train Accuracy | Test Accuracy | Test FAIL Recall | Test Macro-F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline (Most Frequent) | 0.4015 | 0.6709 | 0.6709 | 0.0000 | 0.4015 | 0.5000 |
| Logistic Regression (Default) | **0.8921** *(Best Initial)* | 0.9335 | 0.8354 | 0.8462 | 0.8216 | 0.9390 |
| Decision Tree (Default, Unpruned) | 0.8609 | 1.0000 *(Overfit)* | 0.8481 | 0.8846 | 0.8366 | 0.8574 |
| KNN (Default, k=5) | 0.7883 | 0.8956 | 0.8228 | 0.7308 | 0.7993 | 0.8298 |
| Tuned Logistic Regression (`C=10, balanced`) | 0.8999 | 0.9272 | 0.8481 | 0.9231 | 0.8388 | 0.9427 |
| Compact LR (Top 5 Academic Features) | 0.9040 | 0.9146 | 0.8481 | 0.9615 | 0.8407 | **0.9586** |
| **Tuned Decision Tree (`max_depth=2`) — FINAL** | **0.9229** | **0.9304** | **0.8734** | **0.9615** | **0.8656** | 0.9409 |
| Tuned KNN (`k=7, euclidean, uniform`) | 0.8290 | 0.8892 | 0.8228 | 0.7308 | 0.7993 | 0.8661 |

### Key Takeaways
- **Pruning cured Decision Tree overfitting:** Restricting depth to `max_depth=2` reduced training accuracy from an overfitted `100.0%` to `93.0%` while boosting 5-Fold CV Macro-F1 (`0.8609 → 0.9229`), Test Accuracy (`84.8% → 87.3%`), Test Macro-F1 (`0.8366 → 0.8656`), and Test ROC-AUC (`0.8574 → 0.9409`).
- **Outstanding At-Risk Detection:** The final **Tuned Decision Tree** achieved **96.2% FAIL Recall** on the unseen test set — correctly flagging **25 out of 26** actual failing students (missing only 1).
- **Strongest Predictors:** `G2` (second period grade) is overwhelmingly the top feature, followed by `G1`, `absences`, and `failures`.

---

## 11. Limitations & Ethical Notice

- **Small, region-specific dataset:** 395 students (79 in test) from two Portuguese schools in 2005–2006; results do not automatically generalize to other schools or countries.
- **Dynamic human performance:** Almost all prediction errors occur on borderline students (`G2` around 8–10, `G3` = 9 or 10) whose performance shifts late in the term.
- **Academic demonstration only:** This model is **not** a validated system for making real student decisions. Predictions must never stigmatize students or replace teachers' professional judgment.

---

## 12. References

1. Cortez, P., & Silva, A. (2008). *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of FUBUTEC 2008, pp. 5–12.
2. UCI Machine Learning Repository: [Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance).
3. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830.
