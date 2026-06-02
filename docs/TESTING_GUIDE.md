# TESTING & VALIDATION GUIDE
## DecodeLabs Industrial Training Kit - Project 2 Verification Guide

This guide outlines the validation procedures to verify that your data classification model runs correctly and complies with project specifications.

---

## 🧪 1. PIPELINE VERIFICATION SUITE

Run `python iris_classifier.py` and execute the following test scenarios:

### Test Case 1: Load and Statistics Verification
- **Input**: Select menu option `1` (Load & Explore Dataset).
- **Expected Behavior**: The terminal prints descriptive statistics of the Iris dataset. Verify that:
  - Count is 150.
  - Number of classes is 3.
  - Minimum and maximum ranges are displayed for all 4 features.

### Test Case 2: Hyperparameter Model Evaluation
- **Input**: Select menu option `2` (Train & Evaluate KNN Model).
- **K Value Inputs to Test**:
  1. Input: `5` (Default) -> Expected: Model trains and outputs test results. Accuracy should be high (~96.67%).
  2. Input: `20` -> Expected: Console catches boundary warning, prompting for values between 1 and 15.
  3. Input: `invalid` (characters) -> Expected: Console displays error and prompts again safely without crashing.

### Test Case 3: Custom Sample Classification (Prediction)
- **Input**: Select menu option `3` (Classify Custom Sample) and enter typical values:
  - Sepal Length: `5.1`
  - Sepal Width: `3.5`
  - Petal Length: `1.4`
  - Petal Width: `0.2`
- **Expected Behavior**: The classifier should predict **Setosa** with a confidence score close to 100%.

### Test Case 4: Hyperparameter Tuning (Elbow Optimization)
- **Input**: Select menu option `4` (Run Hyperparameter Tuning).
- **Expected Behavior**:
  - A console ASCII plot is rendered.
  - A PNG plot named `elbow_plot.png` is generated and saved in the `Project_2_Classification/` directory.

### Test Case 5: Architecture Integrity Audit
- **Input**: Select menu option `5` (Run Pipeline Architecture Compliance Checks).
- **Expected Behavior**: The terminal prints audit results. Verify that all 5 checklist points display `[✓] ALL CHECKS PASSED`.

---

## ⚠️ 2. INPUT SANITATION TESTS (CRASH TESTING)

Verify that the CLI catches invalid inputs without raising exceptions:

| Step | Interactive Prompts | Input Value | Expected Behavior |
|------|---------------------|-------------|-------------------|
| 1    | Select Option       | `abc`       | Logs error, asks again. |
| 2    | Select Option       | `` (empty)  | Logs error, asks again. |
| 3    | Train K Value       | `-5`        | Warns value out of range, asks again. |
| 4    | Custom Sepal length | `hello`     | Logs invalid decimal error, asks again. |
| 5    | Custom Sepal width  | `-1.2`      | Warns value out of boundary limits, asks again. |
| 6    | Custom Sepal width  | `50.0`      | Warns value out of boundary limits, asks again. |
