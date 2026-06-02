# 📊 Iris Species Classifier & KNN Pipeline

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Data Leakage Proof](https://img.shields.io/badge/data--leakage-prevented-success.svg)]()
[![Model Compliance](https://img.shields.io/badge/compliance-audited-brightgreen.svg)]()

An interactive, production-grade end-to-end Supervised Machine Learning pipeline utilizing the **K-Nearest Neighbors (KNN)** algorithm to classify flower species from the classic **Iris Benchmark Dataset**. 

Completed during my **DecodeLabs Industrial Training (Project 2)**, this repository serves as a masterclass in pipeline isolation, data scaling principles, cross-validation tuning, and defensive architectural audits.

---

## 🏛️ Pipeline Architecture

The machine learning pipeline is designed with a strict zero-data-leakage architecture:

```
[ Raw Iris Dataset (150 Samples) ]
              │
              ▼ (Stratified 80/20 Shuffled Split)
 ┌───────────────────────────┴───────────────────────────┐
 ▼ (120 Train Samples)                                  ▼ (30 Test Samples)
[ StandardScaler.fit_transform() ]                     [ StandardScaler.transform() ]
              │                                                     │
              ├─────────────────────────────────────────┐           │ (Predict)
              ▼                                         ▼           ▼
   [ Train KNN Model ] ───> [ Elbow Method Tuning ] ───> [ Evaluate Performance ]
                                                                    │
                                                                    ▼
                                                         [ Labeled Confusion Matrix ]
                                                         [ macro Precision/Recall/F1 ]
```

1. **Balanced Dataset Profiling**: Loads the 150-sample Iris dataset (50 samples per class: Setosa, Versicolor, and Virginica) and produces standard statistical summaries using Pandas.
2. **Stratified Train-Test Splitting**: Partitions features and labels using a stratified 80/20 train-test split (120 training / 30 test samples) to preserve precise, balanced label ratios and avoid class-distribution skew.
3. **No-Leakage Scaling**: Applies the `StandardScaler` to perform zero-mean, unit-variance normalization. **CRITICAL**: The scaler parameters (`mean_` and `scale_`) are fit **ONLY** on the training set and then applied to transform both training and testing subsets, mathematically safeguarding the pipeline against data leakage.
4. **KNN Proximity Classifier**: Trains the model based on neighbor distances with a default neighborhood size of $K=5$.
5. **Elbow Method Tuning**: Sweeps hyperparameters across $K=1 \dots 15$ values to construct a test-set error curve, generating an ASCII console chart and a high-resolution Matplotlib plot (`elbow_plot.png`) to identify optimal classification performance.
6. **Robust Multi-Class Evaluation**: Reports macro-averaged Precision, Recall, F1-Scores, and a structured Confusion Matrix to avoid the "Accuracy Mirage" associated with unbalanced evaluations.
7. **Architectural Pipeline Validator**: Runs automated compliance checks verifying partition dimensions, data leakage indices, scaling metrics, and algorithm criteria.

---

## 📂 Repository Structure

```
iris-species-classifier/
├── .gitignore                  # Git patterns to ignore virtual environments & cache folders
├── README.md                   # Premium project documentation & user guide
├── requirements.txt            # Python scientific package dependencies (numpy, pandas, sklearn, matplotlib)
├── main.py                     # Main interactive ML pipeline CLI, model, and validator (Production Entry)
├── test_pipeline.py            # Diagnostic script to run automated pipeline integrity checks
├── elbow_plot.png              # High-quality visualization plot of optimal K neighbors
└── docs/                       # Architectural manuals and development briefings
    ├── ARCHITECTURE_BLUEPRINT.md
    ├── ARCHITECTURE_BRIEFING_ANALYSIS.md
    ├── ANTIPATTERN_VS_BEST_PRACTICE.md
    ├── PROJECT_2_DOCUMENTATION.md
    ├── PROJECT_COMPLETION_SUMMARY.md
    ├── QUICK_REFERENCE.md
    ├── START_HERE.md
    └── TESTING_GUIDE.md
```

---

## ⚡ Quick Start

### Prerequisites
- **Python 3.8+**
- Virtual environment recommended.

### Installation
1. Navigate into the `iris-species-classifier` directory:
```bash
cd iris-species-classifier
```
2. Create and activate a Python virtual environment:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```
3. Install scientific packages:
```bash
pip install -r requirements.txt
```

### Running the Machine Learning Pipeline
Launch the interactive command-line application:
```bash
python main.py
```

### Running the Automated Tests
Verify pipeline and math compliance by executing:
```bash
python test_pipeline.py
```

---

## 🎮 Main Menu Options & Interactions

When you execute `python main.py`, you are presented with a premium, colored CLI dashboard:

```text
====================================================================
🌸  DECODELABS DATA CLASSIFICATION ENGINE (IRIS BENCHMARK)  🌸
====================================================================
Project 2: Supervised Learning & KNN Pipeline
Type numbers to select a menu option.
====================================================================

MAIN MENU:
1. Load & Explore Dataset (Descriptive Statistics)
2. Train & Evaluate KNN Model (Select K value)
3. Classify Custom Sample (Interactive Prediction)
4. Run Hyperparameter Tuning (Elbow Method Graph)
5. Run Pipeline Architecture Compliance Checks
6. Exit

Select Option (1-6): 
```

### Key Interactive Actions

*   **Option 1**: Outputs descriptive statistical metrics (min, max, mean, standard deviation) for all 4 features alongside class distributions.
*   **Option 2**: Re-trains the classifier with your chosen value of $K$ and prints classification macro statistics and actual vs. predicted confusion matrices.
*   **Option 3**: Prompts you to enter a custom flower's sepal and petal sizes and displays a **Confidence Profile Bar Graph** showing the exact probabilities of classification.
*   **Option 4**: Evaluates test-set error rates for $K = 1 \dots 15$, prints a neat ASCII horizontal elbow graph, and outputs a high-resolution plot to `elbow_plot.png`.
*   **Option 5**: Runs validation audits, proving that the training scaler is isolated from data leakage and that the mathematical splits are 100% accurate.

---

## 📈 Hyperparameter Tuning Plot

Running **Option 4** saves a beautiful visualization representing the Elbow Method curve, identifying the minimal error boundary (typically around $K=5$ or $K=3$ depending on split factors):

![Optimal K Selection Plot](elbow_plot.png)

---

## 🔬 Scientific Core Competencies Verified
*   **Prevented Data Leakage**: Standardized data using a training fit constraint, preventing test set properties from leaking into the training context.
*   **Multi-Class Evaluations**: Generated detailed confusion matrices and macro averages for precision and recall.
*   **Hyperparameter Sweeps**: Mapped and visualized test set error rates to isolate optimal models.
*   **Software Design**: Built a clean, decoupled, interactive CLI utilizing defensive input parsing.

---

*Project 2 completed under the industrial training curriculum of DecodeLabs.*  
**Developer:** Navidu ([GitHub Profile](https://github.com/Navidu2003))  
**Mentor/Institute:** DecodeLabs Tech (Greater Lucknow, India)
