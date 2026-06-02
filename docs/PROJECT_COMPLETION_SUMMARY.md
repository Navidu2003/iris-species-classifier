# PROJECT 2: DATA CLASSIFICATION USING AI
## DecodeLabs Industrial Training Kit - Complete Project Delivery

---

## 🎯 PROJECT OVERVIEW

You've been provided with a complete, production-grade Machine Learning classification framework for Project 2 of the DecodeLabs AI Internship. By exploring this project, you move from **rule-based exact match engines** to **supervised pattern recognition models** that learn directly from historical labels.

---

## 📦 WHAT YOU'VE RECEIVED

### 1. **iris_classifier.py** (The Pipeline)
- **What it is:** Production-grade interactive classifier CLI.
- **Key Features:**
  - Interactive menus with input sanitation.
  - Stratified data splitting and standardization.
  - Real-time prediction interface with confidence percentages.
  - Hyperparameter tuning using the Elbow method.
  - Built-in architecture compliance validator.
- **Run command:** `python iris_classifier.py`

### 2. **ARCHITECTURE_BRIEFING_ANALYSIS.md** (The Theory)
- **What it is:** Detailed briefing explaining the math and mechanics behind scaling, distances, splits, and evaluation.

### 3. **ANTIPATTERN_VS_BEST_PRACTICE.md** (The Comparison)
- **What it is:** Structural breakdown of proper pipeline design vs. common student bugs (like scaling leakage and accuracy traps).

### 4. **ARCHITECTURE_BLUEPRINT.md** (The Visuals)
- **What it is:** Diagrams showing data flows and decision boundaries.

### 5. **QUICK_REFERENCE.md** (The Cheat Sheet)
- **What it is:** Fast reference for formulas, parameters, and python syntax.

### 6. **PROJECT_2_DOCUMENTATION.md** (The User Guide)
- **What it is:** Complete manual for the software framework.

### 7. **TESTING_GUIDE.md** (The Validation)
- **What it is:** Guide for running functional, architectural, and edge case tests.

---

## 🎓 KEY LEARNING OUTCOMES

- **Features and Vectors**: How physical samples (Sepal, Petal sizes) are converted to coordinates in multi-dimensional space.
- **Standardization**: Rescaling datasets so all features contribute equally to classification, regardless of their original unit scale.
- **Data Leakage Prevention**: Separating training statistics from test observations to guarantee honest model evaluation.
- **KNN Classification**: How voting proximity is used to determine local boundaries.
- **Hyperparameter Optimization**: Locating optimal K values using error curves (Elbow method).
- **Multi-Metric Evaluation**: Moving past Accuracy to verify Precision, Recall, and F1-Scores.

---

## 📋 SUBMISSION CHECKLIST

Before submitting your portfolio link, verify:
- [ ] You have run `python iris_classifier.py` and checked option 5 (Pipeline checks pass).
- [ ] You have generated the file `elbow_plot.png` in the directory.
- [ ] You have run custom predictions and verified the inputs work without crashes.
- [ ] You have initialized Git and committed all Project 2 code and documents.
