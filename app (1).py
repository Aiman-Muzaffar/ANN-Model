"""
app.py
Task 9 – Streamlit User Interface
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    import joblib
    model  = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return model, scaler

model, scaler = load_artifacts()

# ── Evaluation function ───────────────────────────────────────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    features = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)
    prediction  = int(model.predict(features_scaled)[0])
    probability = float(model.predict_proba(features_scaled)[0][1])
    label = "Pass ✅" if prediction == 1 else "Fail ❌"
    if probability >= 0.80:
        interp = "Excellent performance expected. Keep it up!"
        color  = "#2ecc71"
    elif probability >= 0.60:
        interp = "Likely to pass. A bit more effort will secure it."
        color  = "#27ae60"
    elif probability >= 0.40:
        interp = "Borderline. Significant improvement needed."
        color  = "#e67e22"
    else:
        interp = "High risk of failing. Immediate attention required."
        color  = "#e74c3c"
    return prediction, label, round(probability * 100, 1), interp, color

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🎓 Student Performance Evaluator")
st.markdown("**Powered by an Artificial Neural Network (ANN)**")
st.markdown("---")

st.subheader("📋 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    attendance  = st.slider("📅 Attendance (%)",    0, 100, 75)
    assignment  = st.slider("📝 Assignment Marks",  0, 100, 70)
    quiz        = st.slider("🧩 Quiz Marks",        0, 100, 60)

with col2:
    mid         = st.slider("📖 Mid-term Marks",    0, 100, 55)
    study_hours = st.slider("⏰ Weekly Study Hours", 0, 30,  7)

st.markdown("---")

if st.button("🔍 Evaluate Student", use_container_width=True, type="primary"):

    pred, label, prob, interp, color = evaluate_student(
        attendance, assignment, quiz, mid, study_hours
    )

    # Result card
    st.markdown(
        f"""
        <div style="background:{color}22; border-left:6px solid {color};
                    padding:20px; border-radius:8px; margin-bottom:16px">
            <h2 style="color:{color}; margin:0">Predicted Result: {label}</h2>
            <p style="font-size:18px; margin:8px 0">
                Pass Probability: <strong>{prob}%</strong>
            </p>
            <p style="margin:0; color:#444">{interp}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Feature bar chart
    fig, ax = plt.subplots(figsize=(6, 3.5))
    features   = ["Attendance", "Assignment", "Quiz", "Mid-term", "Study Hrs×6"]
    raw_vals   = [attendance, assignment, quiz, mid, study_hours * 6]
    bar_colors = ["#3498db" if v >= 60 else "#e74c3c" for v in raw_vals]
    bars = ax.barh(features, raw_vals, color=bar_colors)
    ax.set_xlim(0, 100)
    ax.axvline(60, color="gray", linestyle="--", linewidth=1, label="Pass threshold (60)")
    ax.set_title("Student Profile")
    ax.set_xlabel("Score / Scaled Value")
    for bar, val in zip(bars, raw_vals):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                f"{val}", va="center", fontsize=9)
    ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Probability gauge
    fig2, ax2 = plt.subplots(figsize=(5, 2.5))
    ax2.barh(["Pass Probability"], [prob], color=color, height=0.4)
    ax2.barh(["Pass Probability"], [100 - prob], left=[prob],
             color="#ecf0f1", height=0.4)
    ax2.set_xlim(0, 100)
    ax2.axvline(50, color="gray", linestyle="--", linewidth=1)
    ax2.set_xlabel("Probability (%)")
    ax2.text(prob / 2, 0, f"{prob}%", ha="center", va="center",
             color="white", fontweight="bold", fontsize=13)
    ax2.set_title("Confidence Gauge")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# ── Sidebar info ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About This App")
    st.markdown("""
    This app uses a **Multi-Layer Perceptron (MLP)** trained on 600 student records.

    **Model architecture:**
    - Input: 5 features
    - Hidden layer 1: 64 neurons (ReLU)
    - Hidden layer 2: 32 neurons (ReLU)
    - Output: Pass / Fail (Softmax)

    **Features used:**
    | Feature | Range |
    |---------|-------|
    | Attendance | 0–100% |
    | Assignment | 0–100 |
    | Quiz | 0–100 |
    | Mid-term | 0–100 |
    | Study Hours | 0–30/week |
    """)
    st.markdown("---")
    st.caption("Built with scikit-learn + Streamlit")
