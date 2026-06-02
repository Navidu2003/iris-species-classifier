# QUICK REFERENCE: DATA CLASSIFICATION
## DecodeLabs Industrial Training Kit - Project 2 Cheat Sheet

---

## ⚡ CORE PIPELINE CHEAT SHEET

### 1. The IPO Architecture
- **INPUT**: Load Iris dataset + Normalization (`StandardScaler`).
- **PROCESS**: Split data (Stratified 80/20) + Train K-Nearest Neighbors Classifier ($k=5$).
- **OUTPUT**: Evaluate via Confusion Matrix + Precision, Recall, and F1-Score.

### 2. Preventing Data Leakage
Always fit the scaler **ONLY** on the training set, then transform both training and testing sets.
```python
# RIGHT WAY (No leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## 📐 MATHEMATICAL SUMMARY

### 1. Distance Metric (Euclidean)
The straight-line distance between two points $P$ and $Q$ in a $D$-dimensional feature space:
$$d(p, q) = \sqrt{\sum_{i=1}^{D} (p_i - q_i)^2}$$

### 2. Standardization Formula
Transforms features to have $\mu = 0$ (mean) and $\sigma = 1$ (standard deviation):
$$z = \frac{x - \mu}{\sigma}$$

### 3. Classification Metrics
- **Accuracy**: Fraction of correct predictions.
- **Precision**: Of all predicted positives, how many were actually positive?
  $$\text{Precision} = \frac{TP}{TP + FP}$$
- **Recall**: Of all actual positives, how many did we successfully find?
  $$\text{Recall} = \frac{TP}{TP + FN}$$
- **F1-Score**: Harmonic mean of Precision and Recall.
  $$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## 💻 PYTHON CORE SYNTAX Reference

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Scale
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 3. Train
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_s, y_train)

# 4. Predict & Evaluate
predictions = knn.predict(X_test_s)
cm = confusion_matrix(y_test, predictions)
print(classification_report(y_test, predictions))
```

---

## ⚠️ COMMON MISTAKES TO AVOID
1. **Scaler fitting trap**: Calling `scaler.fit_transform(X_test)` transforms the test set using its own statistics, causing data leakage. Use `.transform()` on testing data!
2. **Hardcoded K = 1**: Results in high variance, fitting noise (overfitting).
3. **Hardcoded K = N**: Results in high bias, predicting only the majority class (underfitting).
4. **Ignoring Scaling**: Features with large raw magnitudes (e.g. Sepal Length) dominate features with small raw magnitudes (e.g. Petal Width). Always scale!
