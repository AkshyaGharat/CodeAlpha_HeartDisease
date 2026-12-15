import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.set_page_config(
    page_title="CardioCare — Heart Disease Risk Assistant",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }
        @keyframes heartbeat {
            0%, 100% {
                transform: scale(1);
            }
            14% {
                transform: scale(1.22);
            }
            28% {
                transform: scale(1);
            }
            42% {
                transform: scale(1.15);
            }
            70% {
                transform: scale(1);
            }
        }
        .heart-beat {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: #E11D48;
            font-size: 1.25rem;
            animation: heartbeat 1.4s ease-in-out infinite;
            transform-origin: center;
        }
        .hero-heart {
            font-size: 1.9rem;
            color: #E11D48;
            animation: heartbeat 1.4s ease-in-out infinite;
            display: inline-block;
        }
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.85rem 1.25rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .brand-name {
            font-weight: 700;
            font-size: 1.05rem;
            color: #0F172A;
            letter-spacing: -0.01em;
        }
        .pill-badge {
            background: #F0FDFA;
            color: #0F766E;
            border: 1px solid #99F6E4;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
        }
        .hero-card {
            background: radial-gradient(circle at top right, #CCFBF1 0%, #F0FDFA 38%, #FFFFFF 80%);
            border: 1px solid #CBD5E1;
            border-radius: 18px;
            padding: 2.3rem 2.2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        .hero-kicker {
            display: inline-block;
            background: #0F766E;
            color: #FFFFFF;
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            letter-spacing: 0.03em;
        }
        .hero-h1 {
            font-size: 2.2rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0 0 0.65rem 0;
            line-height: 1.18;
            letter-spacing: -0.02em;
        }
        .hero-p {
            font-size: 1.02rem;
            color: #475569;
            max-width: 780px;
            line-height: 1.6;
            margin: 0;
        }
        .glass-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
            margin-bottom: 1rem;
        }
        .card-title-row {
            font-size: 1.02rem;
            font-weight: 650;
            color: #0F172A;
            margin-bottom: 0.85rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #F1F5F9;
        }
        .prob-display {
            font-size: 2.5rem;
            font-weight: 800;
            line-height: 1.05;
            margin: 0.2rem 0 0.6rem 0;
            letter-spacing: -0.02em;
        }
        .status-pill {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 650;
            margin-bottom: 0.65rem;
        }
        .status-high {
            background: #FEF2F2;
            color: #B91C1C;
            border: 1px solid #FECACA;
        }
        .status-low {
            background: #ECFDF5;
            color: #047857;
            border: 1px solid #A7F3D0;
        }
        .subtle-caption {
            font-size: 0.86rem;
            color: #64748B;
            line-height: 1.5;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

FRIENDLY_LABELS = {
    "age": ("Age (years)", "Patient age in years"),
    "trestbps": ("Resting Blood Pressure (mm Hg)", "Typical resting range: 90–120 mm Hg"),
    "chol": ("Total Cholesterol (mg/dL)", "Typical desirable range: < 200 mg/dL"),
    "thalch": ("Max Heart Rate (bpm)", "Peak heart rate achieved during exercise stress test"),
    "oldpeak": ("ST Depression (oldpeak)", "Exercise-induced ST depression relative to rest"),
    "ca": ("Major Vessels Colored (0–3)", "Number of major vessels (0–3) seen on fluoroscopy"),
    "sex": ("Sex", None),
    "cp": ("Chest Pain Type", None),
    "fbs": ("Fasting Blood Sugar > 120 mg/dL", None),
    "restecg": ("Resting ECG", None),
    "exang": ("Exercise Angina", None),
    "slope": ("ST Segment Slope", None),
    "thal": ("Thalassemia Status", None),
}

HIDDEN_INPUT_COLS = {"dataset"}
PAGES = ["Overview", "Risk Assessment", "Model Performance", "Methodology"]


@st.cache_resource
def load_bundle(path: str = "artifacts/heart_model_bundle.joblib"):
    return joblib.load(path)


def prettify_feature_name(raw_name: str) -> str:
    cleaned = raw_name
    for prefix in ("num__", "cat__"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break

    for col, (label, _) in FRIENDLY_LABELS.items():
        if cleaned == col:
            return label
        if cleaned.startswith(f"{col}_"):
            val = cleaned[len(col) + 1 :]
            return f"{label}: {val}"

    return cleaned.replace("_", " ").title()


def get_top_reasons(model, preprocessor, feature_names, x_row_df):
    x_proc = preprocessor.transform(x_row_df)[0]
    if hasattr(model, "feature_importances_"):
        weights = model.feature_importances_
        impact = x_proc * weights
    elif hasattr(model, "coef_"):
        weights = model.coef_[0]
        impact = x_proc * weights
    else:
        return None

    df_imp = pd.DataFrame(
        {
            "Factor": [prettify_feature_name(f) for f in feature_names],
            "Impact": np.round(impact, 4),
        }
    )
    df_imp["Effect"] = np.where(df_imp["Impact"] >= 0, "Higher Risk", "Lower Risk")
    df_imp["Abs"] = df_imp["Impact"].abs()
    top = df_imp.sort_values("Abs", ascending=False).head(5).copy()
    top["Signed Impact"] = top["Impact"]
    return top[["Factor", "Effect", "Signed Impact"]].set_index("Factor")


def build_threshold_curve(y_true, y_prob):
    thresholds = np.round(np.linspace(0.20, 0.80, 25), 2)
    rows = []
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        rows.append(
            {
                "Threshold": t,
                "Recall": round(recall_score(y_true, preds, zero_division=0), 3),
                "Precision": round(precision_score(y_true, preds, zero_division=0), 3),
                "F1 Score": round(f1_score(y_true, preds, zero_division=0), 3),
            }
        )
    return pd.DataFrame(rows).set_index("Threshold")


def go_to_page(page_name: str):
    st.session_state.active_page = page_name


def apply_preset(preset_name: str, all_num_cols, all_cat_cols, numeric_defaults, column_options):
    base = {
        **{c: numeric_defaults.get(c, 0.0) for c in all_num_cols},
        **{c: (column_options[c][0] if column_options.get(c) else "") for c in all_cat_cols},
    }
    if "dataset" in base and "Cleveland" in column_options.get("dataset", []):
        base["dataset"] = "Cleveland"

    if preset_name == "elevated":
        base["age"] = 63
        base["trestbps"] = 150.0
        base["chol"] = 265.0
        base["thalch"] = 115.0
        base["oldpeak"] = 2.4
        base["ca"] = 2
        if "cp" in column_options and "asymptomatic" in column_options["cp"]:
            base["cp"] = "asymptomatic"
        if "exang" in column_options and "True" in column_options["exang"]:
            base["exang"] = "True"

    st.session_state.form_values = base
    for col in all_num_cols:
        key = f"in_{col}"
        if key in st.session_state:
            st.session_state[key] = (
                int(round(float(base[col]))) if col in ["age", "ca"] else float(base[col])
            )
    for col in all_cat_cols:
        key = f"in_{col}"
        if key in st.session_state:
            st.session_state[key] = base[col]


def main():
    try:
        bundle = load_bundle()
    except FileNotFoundError:
        st.error("Model bundle not found at `artifacts/heart_model_bundle.joblib`. Run `python train_pipeline.py` first.")
        return

    models = bundle["models"]
    preprocessor = bundle["preprocessor"]
    feature_names = bundle["feature_names"]
    num_cols = [c for c in bundle["num_cols"] if c not in HIDDEN_INPUT_COLS]
    cat_cols = [c for c in bundle["cat_cols"] if c not in HIDDEN_INPUT_COLS]
    all_num_cols = bundle["num_cols"]
    all_cat_cols = bundle["cat_cols"]
    column_options = bundle["column_options"]
    numeric_defaults = bundle["numeric_defaults"]
    metrics_df = bundle["metrics_df"]
    best_model_name = bundle["best_model_name"]
    default_threshold = float(bundle["default_threshold"])
    y_test = bundle["y_test"]
    test_probs = bundle["test_probs"]

    if "active_page" not in st.session_state:
        st.session_state.active_page = "Overview"

    if "form_values" not in st.session_state:
        st.session_state.form_values = {
            **{c: numeric_defaults.get(c, 0.0) for c in all_num_cols},
            **{c: (column_options[c][0] if column_options.get(c) else "") for c in all_cat_cols},
        }
        if "dataset" in st.session_state.form_values and "Cleveland" in column_options.get("dataset", []):
            st.session_state.form_values["dataset"] = "Cleveland"

    with st.sidebar:
        st.markdown("### Navigation")
        selected_page = st.radio(
            "Page",
            PAGES,
            index=PAGES.index(st.session_state.active_page),
            label_visibility="collapsed",
        )
        st.session_state.active_page = selected_page

        st.divider()
        st.markdown("### Model & Cutoff")
        model_list = list(models.keys())
        default_idx = model_list.index(best_model_name) if best_model_name in model_list else 0
        selected_model = st.selectbox("Classifier Model", model_list, index=default_idx)

        threshold = st.slider(
            "Screening Cutoff",
            min_value=0.15,
            max_value=0.85,
            value=float(np.clip(default_threshold, 0.15, 0.85)),
            step=0.01,
            help=f"Optimal Youden's J cutoff for {best_model_name}: {default_threshold:.2f}",
        )
        st.divider()
        st.markdown(
            '<p class="subtle-caption"><strong>Cutoff Tip:</strong> Lower cutoffs catch more positive cases (higher recall); higher cutoffs reduce false alarms (higher precision).</p>',
            unsafe_allow_html=True,
        )

    best_auc = float(metrics_df.loc[metrics_df["Model"] == best_model_name, "ROC-AUC"].iloc[0])

    st.markdown(
        f"""
        <div class="topbar">
            <div class="brand-wrap">
                <span class="heart-beat">♥</span>
                <span class="brand-name">CardioCare Clinical Analytics</span>
            </div>
            <div style="display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap;">
                <span class="pill-badge">Model: {selected_model}</span>
                <span class="pill-badge">Best ROC-AUC: {best_auc:.3f}</span>
                <span class="pill-badge">Cutoff: {threshold:.2f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.session_state.active_page

    if page == "Overview":
        st.markdown(
            """
            <div class="hero-card">
                <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.7rem;">
                    <span class="hero-heart">♥</span>
                    <div class="hero-kicker">END-TO-END CLINICAL ML WORKSPACE</div>
                </div>
                <h1 class="hero-h1">Heart Disease Risk Screening & Model Insights</h1>
                <p class="hero-p">
                    Evaluate patient cardiovascular risk probabilities, tune clinical decision cutoffs to balance
                    sensitivity and precision, and inspect benchmark metrics across trained classifiers in one unified app.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        b1, b2, b3, _ = st.columns([1.45, 1.55, 1.35, 2.15])
        with b1:
            if st.button("Launch Risk Checker", type="primary", use_container_width=True):
                go_to_page("Risk Assessment")
                st.rerun()
        with b2:
            if st.button("Explore Benchmarks", use_container_width=True):
                go_to_page("Model Performance")
                st.rerun()
        with b3:
            if st.button("View Methodology", use_container_width=True):
                go_to_page("Methodology")
                st.rerun()

        st.markdown("")
        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-title-row">Patient Risk Simulator</div>
                    <p class="subtle-caption">
                        Enter clinical measurements or load preset profiles to inspect predicted probability,
                        risk status, and top contributing features immediately.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="card-title-row">Threshold & Model Tuning</div>
                    <p class="subtle-caption">
                        Switch between <strong>{len(models)}</strong> models (top AUC <strong>{best_auc:.3f}</strong>)
                        and slide the decision threshold around the optimal <strong>{default_threshold:.2f}</strong> balance point.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-title-row">Leak-Free ML Pipeline</div>
                    <p class="subtle-caption">
                        Cleans invalid zero readings, imputes and scales strictly inside fitted training steps,
                        and syncs saved artifacts directly with this UI.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption("Disclaimer: Educational and portfolio demonstration tool only; not a medical diagnostic device.")

    elif page == "Risk Assessment":
        st.markdown("### Patient Risk Assessment")
        st.markdown(
            '<p class="subtle-caption">Customize patient vitals and clinical attributes or load a quick sample profile.</p>',
            unsafe_allow_html=True,
        )

        p1, p2, p3 = st.columns([1.35, 1.5, 3.65])
        if p1.button("Typical Baseline", use_container_width=True):
            apply_preset("baseline", all_num_cols, all_cat_cols, numeric_defaults, column_options)
            st.rerun()

        if p2.button("Elevated-Risk Sample", use_container_width=True):
            apply_preset("elevated", all_num_cols, all_cat_cols, numeric_defaults, column_options)
            st.rerun()

        left_col, right_col = st.columns([1.32, 1], gap="large")

        with left_col:
            st.markdown('<div class="glass-card"><div class="card-title-row">Vitals & Clinical Measurements</div>', unsafe_allow_html=True)
            v1, v2 = st.columns(2)
            for idx, col in enumerate(num_cols):
                target_col = v1 if idx % 2 == 0 else v2
                label, tip = FRIENDLY_LABELS.get(col, (col, None))
                cur_val = st.session_state.form_values.get(col, numeric_defaults.get(col, 0.0))
                with target_col:
                    if col in ["age", "ca"]:
                        val = st.number_input(
                            label,
                            value=int(round(float(cur_val))),
                            step=1,
                            help=tip,
                            key=f"in_{col}",
                        )
                    else:
                        val = st.number_input(
                            label,
                            value=float(cur_val),
                            step=0.5,
                            help=tip,
                            key=f"in_{col}",
                        )
                    st.session_state.form_values[col] = val
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="glass-card"><div class="card-title-row">Symptoms & History</div>', unsafe_allow_html=True)
            s1, s2 = st.columns(2)
            for idx, col in enumerate(cat_cols):
                target_col = s1 if idx % 2 == 0 else s2
                label, tip = FRIENDLY_LABELS.get(col, (col, None))
                opts = column_options.get(col, [])
                cur_cat = st.session_state.form_values.get(col, opts[0] if opts else "")
                opt_idx = opts.index(cur_cat) if cur_cat in opts else 0
                with target_col:
                    val = st.selectbox(label, opts, index=opt_idx, help=tip, key=f"in_{col}")
                    st.session_state.form_values[col] = val
            st.markdown("</div>", unsafe_allow_html=True)

        with right_col:
            row_df = pd.DataFrame([dict(st.session_state.form_values)])[all_num_cols + all_cat_cols]
            model = models[selected_model]
            x_proc = preprocessor.transform(row_df)
            prob = float(model.predict_proba(x_proc)[0, 1])
            is_high_risk = prob >= threshold
            risk_color = "#DC2626" if is_high_risk else "#0F766E"
            badge_cls = "status-high" if is_high_risk else "status-low"
            badge_txt = "Elevated Risk Flagged" if is_high_risk else "Lower Risk Profile"

            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown('<div class="card-title-row">Risk Summary</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="status-pill {badge_cls}">{badge_txt}</span>', unsafe_allow_html=True)
            st.markdown('<div class="subtle-caption">Estimated Disease Probability</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prob-display" style="color:{risk_color};">{prob * 100:.1f}%</div>', unsafe_allow_html=True)
            st.progress(min(max(prob, 0.0), 1.0))

            if is_high_risk:
                st.error(f"Probability ≥ {threshold:.2f} screening cutoff — clinical review recommended.")
            else:
                st.success(f"Probability < {threshold:.2f} screening cutoff — below current risk threshold.")

            st.caption(f"Model: {selected_model} • Cutoff: {threshold:.2f} • Educational demo only.")
            st.markdown("</div>", unsafe_allow_html=True)

            reasons = get_top_reasons(model, preprocessor, feature_names, row_df)
            if reasons is not None:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title-row">Top Contributing Factors</div>', unsafe_allow_html=True)
                st.bar_chart(reasons["Signed Impact"], color="#0D9488", height=205)
                st.dataframe(reasons[["Effect", "Signed Impact"]], use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

    elif page == "Model Performance":
        st.markdown("### Model Performance & Threshold Trade-Offs")
        st.markdown(
            '<p class="subtle-caption">Test-set evaluation synced with your sidebar model and screening cutoff.</p>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title-row">Classifier Benchmark Table</div>', unsafe_allow_html=True)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        y_prob = test_probs[selected_model]
        y_pred = (y_prob >= threshold).astype(int)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="card-title-row">{selected_model} Metrics at Cutoff {threshold:.2f}</div>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
        m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.3f}")
        m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.3f}")
        m4.metric("F1 Score", f"{f1_score(y_test, y_pred, zero_division=0):.3f}")
        m5.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.3f}")

        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Healthy", "Actual: Disease"],
            columns=["Pred: Healthy", "Pred: Disease"],
        )
        st.markdown("**Confusion Matrix**")
        st.dataframe(cm_df, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title-row">Threshold Curve (Recall vs. Precision vs. F1)</div>', unsafe_allow_html=True)
        curve_df = build_threshold_curve(y_test, y_prob)
        st.line_chart(curve_df, height=250)
        st.markdown("</div>", unsafe_allow_html=True)

    elif page == "Methodology":
        st.markdown("### Pipeline & Methodology")
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title-row">Engineering & Modeling Highlights</div>
                <ul>
                    <li><strong>Data Cleaning:</strong> Converts invalid zero values in clinical measurements (resting blood pressure and cholesterol) into missing values prior to preprocessing.</li>
                    <li><strong>Leak-Free Preprocessing:</strong> Uses a stratified train/test split and fits median imputation, scaling, and encoding exclusively on training data.</li>
                    <li><strong>Threshold Optimization:</strong> Uses Youden's <em>J</em> statistic rather than a fixed <code>0.50</code> cutoff so you can weigh disease sensitivity against false positives.</li>
                    <li><strong>Synced Artifacts:</strong> <code>train_pipeline.py</code> exports trained models, metrics, and preprocessing objects into <code>artifacts/heart_model_bundle.joblib</code> for this interface.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("Portfolio & educational tool only—not a substitute for professional medical advice.")


if __name__ == "__main__":
    main()