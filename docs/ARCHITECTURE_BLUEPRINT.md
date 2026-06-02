# ARCHITECTURE BLUEPRINT: PIPELINE INFRASTRUCTURE
## DecodeLabs Industrial Training Kit - Project 2 Pipeline Blueprint

This blueprint outlines the visual layout of our Machine Learning pipeline, tracing how raw measurement data flows from input features to predictive classification.

---

## 🏗️ 1. END-TO-END PIPELINE DATA FLOW

```mermaid
graph TD
    subgraph INPUT ["1. Input Phase (Data Prep)"]
        A[Raw Iris Dataset] --> B[Train-Test Partitioning]
        B -->|80% Train Set| C[Fit Scaler parameters]
        C --> D[Transform Train Set]
        B -->|20% Test Set| E[Transform Test Set with Train parameters]
    end

    subgraph PROCESS ["2. Process Phase (Training)"]
        D --> F[Instantiate KNeighborsClassifier]
        F --> G[Fit Model on Scaled Train Set]
    end

    subgraph OUTPUT ["3. Output Phase (Validation)"]
        E --> H[Generate Test Set Predictions]
        G --> H
        H --> I[Compute Confusion Matrix]
        H --> J[Compute Accuracy, Precision, Recall, F1]
    end

    style INPUT fill:#ebf5fb,stroke:#3498db,stroke-width:2px;
    style PROCESS fill:#eafaf1,stroke:#2ecc71,stroke-width:2px;
    style OUTPUT fill:#fef9e7,stroke:#f1c40f,stroke-width:2px;
```

---

## 📐 2. KNN DECISION PATHWAY (PREDICTION FLOW)

```mermaid
flowchart TD
    A([Start: Input Custom Sample]) --> B[Apply Fitted StandardScaler]
    B --> C[Compute Euclidean distance to all Train vectors]
    C --> D[Sort distances in ascending order]
    D --> E[Select top K closest samples]
    E --> F[Tabulate votes per target species]
    F --> G{Majority class identified?}
    G -->|Yes| H[Predict Majority Class]
    G -->|Tie| I[Fallback: Class with lowest average distance]
    H --> J([End: Output predicted label + probability])
    I --> J
```

---

## 📊 3. THE CONFUSION MATRIX MATRIX LAYOUT

```
                    PREDICTED CLASS
               Setosa   Versicolor   Virginica
             ┌─────────┬────────────┬──────────┐
      Setosa │   TP    │     FP     │    FP    │
             ├─────────┼────────────┼──────────┤
ACTUAL  Versi │   FN    │     TP     │    FP    │
CLASS        ├─────────┼────────────┼──────────┤
       Virgi │   FN    │     FN     │    TP    │
             └─────────┴────────────┴──────────┘
```

*Note: For multi-class evaluation, Precision and Recall are calculated per class and averaged using a macro-average calculation.*
- **Setosa TP**: Setosa samples correctly classified as Setosa.
- **Setosa FP**: Other species incorrectly classified as Setosa.
- **Setosa FN**: Setosa samples incorrectly classified as other species.
