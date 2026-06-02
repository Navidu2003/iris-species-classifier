# ANTIPATTERNS VS. BEST PRACTICES: PIPELINE SANITATION
## DecodeLabs Industrial Training Kit - Project 2 Coding Design

---

## ❌ 1. THE DATA LEAKAGE TRAP (SCALING ANTIPATTERN)

Data Leakage occurs when parameters calculated from the test set are used during the preprocessing of the training set (or vice versa), making your model evaluate as "perfect" but fail on live data.

### ❌ The Anti-Pattern
Fitting the scaler on the entire dataset before splitting, or fitting a separate scaler on the test data.
```python
# CODE SMELL: Scaler is fit on the entire dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X) # <--- LEAKAGE OCCURS HERE
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
```
*Why this is bad:* The values in `X_train` are standardized using the mean and standard deviation of both the training and test sets. The model now knows characteristics of the test set during its training phase.

### ✅ The Best Practice
Fit the scaler **strictly** on the training set, and use it to transform both sets.
```python
# CORRECT ARCHITECTURE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # Fit and transform train
X_test_scaled = scaler.transform(X_test)       # Transform test ONLY (No fitting)
```

---

## ❌ 2. THE HARDCODED NEIGHBOR TRAP (K-TUNING ANTIPATTERN)

Choosing $K$ arbitrarily without understanding the relationship between variance and bias.

### ❌ The Anti-Pattern
Relying on $K=1$ because it gets "100% training accuracy", or choosing an extremely large K.
```python
# CODE SMELL: Overfitting on local noise
model = KNeighborsClassifier(n_neighbors=1)
model.fit(X_train, y_train)
```
*Why this is bad:* If $K=1$, the model builds complex boundaries fitting around outliers. If $K=N$ (all samples), it predicts only the majority class.

### ✅ The Best Practice
Use the **Elbow Method** to search for a range of stable K values where the test-set error is minimized, ensuring generalization.
```python
# CORRECT ARCHITECTURE
error_rates = []
for k in range(1, 16):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    error = 1.0 - accuracy_score(y_test, model.predict(X_test_scaled))
    error_rates.append(error)
# Select the K at the elbow of the error curve (usually K=3 or K=5)
```

---

## ❌ 3. SELF-TESTING TRAINS (TEST CONTAMINATION ANTIPATTERN)

Evaluating your trained model using the same records it was trained on.

### ❌ The Anti-Pattern
Evaluating accuracy on the training data and claiming the project is complete.
```python
# CODE SMELL: Zero validation integrity
model.fit(X_train, y_train)
train_predictions = model.predict(X_train)
print(f"Accuracy: {accuracy_score(y_train, train_predictions)}") # 100%!
```
*Why this is bad:* The model has seen all these samples before. It doesn't prove that the algorithm can generalize to new flower measurements.

### ✅ The Best Practice
Evaluate strictly on the **held-out testing partition**.
```python
# CORRECT ARCHITECTURE
model.fit(X_train_scaled, y_train)
test_predictions = model.predict(X_test_scaled)
print(f"Test Accuracy: {accuracy_score(y_test, test_predictions)}")
```

---

## ❌ 4. THE ACCURACY MIRAGE (METRICS ANTIPATTERN)

Evaluating model capabilities using only the overall accuracy score.

### ❌ The Anti-Pattern
Printing only the accuracy percentage.
```python
# CODE SMELL: Hides class-level failures
print(f"Accuracy: {model.score(X_test, y_test)}")
```
*Why this is bad:* In imbalanced datasets, high accuracy can hide a total failure to predict minority classes.

### ✅ The Best Practice
Output a **Confusion Matrix**, **Precision**, **Recall**, and **F1-Score** to audit classification boundaries per category.
```python
# CORRECT ARCHITECTURE
from sklearn.metrics import classification_report, confusion_matrix
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
```
