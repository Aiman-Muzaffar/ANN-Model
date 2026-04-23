# ANN Student Performance Evaluator – Final Report

## Task 11: Final Explanation

---

### 1. What is an ANN in your own words?

An **Artificial Neural Network (ANN)** is a computer program loosely inspired by how the human brain works. Imagine a chain of filters — you feed raw information in at one end, and a decision pops out the other end. In between, the network has *layers of neurons* (mathematical functions) that each look at their inputs, apply a weighted sum, and pass the result forward. During training, the network adjusts those weights thousands of times using a feedback signal (how wrong it was) until its outputs closely match the real answers in the dataset. After training, the ANN has essentially memorized a mathematical pattern — a function — that maps inputs to outputs for new, unseen data.

---

### 2. What function did your model learn?

The model learned the function:

```
f(attendance, assignment, quiz, mid, study_hours) → {0 (Fail), 1 (Pass)}
```

Specifically, it learned that students with **high attendance (≥75%)**, **strong assignment and quiz scores**, **mid-term marks above ~55**, and **sufficient study hours (≥6/week)** are very likely to pass. Students who are weak across most of these dimensions are predicted to fail. The ANN captured non-linear interactions between these features — for example, a student who studies a lot but has poor attendance might still pass, a pattern a simple threshold rule would miss.

---

### 3. How does your system evaluate a new student?

When a new student's data is entered:

1. **Input collection** — gather `attendance`, `assignment`, `quiz`, `mid`, `study_hours`.
2. **Scaling** — transform each value using the *same* StandardScaler fitted during training (subtract training mean, divide by training std).
3. **Forward pass** — feed the scaled 5-element vector through:
   - Hidden layer 1 (64 neurons, ReLU)
   - Hidden layer 2 (32 neurons, ReLU)
   - Output neuron (sigmoid → probability of passing)
4. **Decision** — if P(Pass) ≥ 0.5, predict **Pass**; otherwise predict **Fail**.
5. **Output** — return the label, probability, and an interpretation string.

This entire pipeline is encapsulated in the `evaluate_student()` function in `predict.py`.

---

### 4. Why is scaling important?

StandardScaler transforms each feature to have **mean = 0** and **standard deviation = 1**.

| Without scaling | With scaling |
|---|---|
| `attendance` ranges 0–100 | All features ≈ −3 to +3 |
| `study_hours` ranges 0–20 | Equal contribution |
| Gradient descent is skewed toward large-magnitude features | Converges faster and more stably |
| Weights for small-scale features barely update | All weights train meaningfully |

In neural networks, the gradient update is proportional to the feature magnitude. Without scaling, features with large numerical ranges dominate, causing slow convergence or even failure to converge. **Both the model and the scaler must be saved and loaded together** because applying a different scaling at inference time corrupts the input distribution and produces wrong predictions.

---

### 5. What are the limitations of this model?

| Limitation | Explanation |
|---|---|
| **Small dataset** | 600 samples is limited. The model may not generalize well to very diverse student populations. |
| **Binary output only** | The model only says Pass/Fail. It cannot distinguish a student who barely passed from one who excelled. |
| **No temporal data** | All features are snapshots. There is no modeling of trends (e.g., improving over the semester). |
| **Synthetic data** | The dataset is synthetic, so real-world noise, missing values, and outliers are underrepresented. |
| **Black-box nature** | ANNs are not easily interpretable. We cannot easily say "attendance matters 3× more than quiz marks." |
| **Feature scope** | Other important factors (socioeconomic background, learning disabilities, motivation) are absent. |
| **Threshold sensitivity** | The 0.5 cut-off for Pass/Fail is arbitrary and could be tuned per-institution. |

---

### Bonus: ANN vs Logistic Regression (quick comparison)

| Aspect | Logistic Regression | ANN (MLP) |
|---|---|---|
| Model type | Linear boundary | Non-linear boundary |
| Interpretability | High (coefficients) | Low (black box) |
| Training speed | Very fast | Moderate |
| Performance on this data | Good baseline | Generally better |
| Risk of overfitting | Low | Higher (mitigated by early stopping) |

---

*Project files: `train_ann.py` · `predict.py` · `app.py` · `model.joblib` · `scaler.joblib` · `dataset.xlsx` · `requirements.txt`*
