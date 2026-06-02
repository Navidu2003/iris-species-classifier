# PROJECT 2: DATA CLASSIFICATION USING AI
## DecodeLabs Industrial Training Kit - Project Manual

This manual provides instructions for running, testing, and understanding the Machine Learning pipeline implemented in Project 2.

---

## 📦 1. COMPONENT DIRECTORY

The Project 2 classification package contains the following modules:
1. **`iris_classifier.py`**: The main executable. Contains the data pipeline logic, CLI menus, interactive classifier, elbow optimization method, and self-validator.
2. **`START_HERE.md`**: Guide for running the program.
3. **`QUICK_REFERENCE.md`**: Cheat sheet summarizing mathematical concepts.
4. **`PROJECT_COMPLETION_SUMMARY.md`**: Overview of deliverables.
5. **`ARCHITECTURE_BRIEFING_ANALYSIS.md`**: In-depth analysis of supervised classification concepts.
6. **`ANTIPATTERN_VS_BEST_PRACTICE.md`**: Comparison of pipeline anti-patterns.
7. **`ARCHITECTURE_BLUEPRINT.md`**: Mermaid visualization charts.
8. **`TESTING_GUIDE.md`**: Step-by-step validation checklist.

---

## ⚙️ 2. PREPARATION & DEPENDENCIES

The data pipeline relies on standard scientific computing libraries. To ensure they are installed, run:

```bash
pip install numpy pandas scikit-learn matplotlib
```

---

## 🚀 3. OPERATION INSTRUCTIONS

Execute the pipeline CLI by running:
```bash
python iris_classifier.py
```

### Main Menu Options

#### Option 1: Load & Explore Dataset
Prints descriptive statistics of the Iris dataset. It displays the counts, minimums, maximums, means, and standard deviations for all 4 physical features across the 150 balanced samples.

#### Option 2: Train & Evaluate KNN Model
Prompts you to enter a value for the hyperparameter $K$ (neighbors count) between 1 and 15 (default is 5). The pipeline will:
1. Split the data 80/20.
2. Fit the standardizer strictly on the training set.
3. Standardize the sets.
4. Fit the KNN model.
5. Predict the test set.
6. Display a Confusion Matrix alongside macro Accuracy, Precision, Recall, and F1-Score.

#### Option 3: Classify Custom Sample
Prompts you to input custom measurements for sepal and petal sizes. It:
1. Standardizes your input using the training scaling parameters.
2. Runs the KNN model to classify the sample.
3. Displays the predicted class and confidence percentages.

#### Option 4: Run Hyperparameter Tuning
Evaluates test error rates for K values from 1 to 15.
- Displays a console-based ASCII bar chart showing the lowest error rate.
- Generates and saves a high-quality visualization named `elbow_plot.png` in the directory.

#### Option 5: Run Pipeline Architecture Compliance Checks
Runs self-diagnostics to verify pipeline integrity:
- Checks that the split sizes are exactly 120/30 (80/20 split).
- Verifies that scaling is fit only on the training set (no data leakage).
- Assures feature standardization parameters ($\mu=0, \sigma=1$ on scaled training set) are active.
