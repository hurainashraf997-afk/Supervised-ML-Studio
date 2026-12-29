from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

st.set_page_config(
    page_title="Verdant | Supervised ML Studio",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- THEME ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root { --forest:#254b3b; --sage:#dce8dc; --cream:#f5f1e8; --paper:#fffefa; --ink:#26372e; --muted:#78877c; --line:#e5e8df; }
.stApp { background:var(--cream); color:var(--ink); font-family:'DM Sans',sans-serif; }
[data-testid="stSidebar"] { background:#e5ecdf; border-right:1px solid #d5dfd2; }
[data-testid="stSidebar"] * { color:#254b3b; }
h1,h2,h3 { color:var(--forest)!important; font-family:'Playfair Display',serif!important; }
.block-container { padding-top:2.1rem; padding-bottom:3rem; max-width:1440px; }
.hero { background:linear-gradient(120deg,#254b3b,#52745b); padding:30px 34px; border-radius:22px; color:#fff; margin-bottom:22px; box-shadow:0 10px 28px rgba(37,75,59,.12); }
.hero h1 { color:#fff!important; font-size:2.35rem; margin:0 0 6px 0; }
.hero p { color:#e4eee4; margin:0; font-size:1rem; }
.kpi { background:#fffefa; border:1px solid #e5e8df; border-radius:17px; padding:19px 20px; min-height:112px; box-shadow:0 5px 18px rgba(41,65,49,.04); }
.kpi-label { color:#78877c; font-size:.83rem; font-weight:600; letter-spacing:.03em; }
.kpi-value { color:#254b3b; font-size:1.75rem; font-weight:700; margin-top:7px; }
.section-card { background:#fffefa; border:1px solid #e5e8df; border-radius:18px; padding:20px; }
.small-note { color:#78877c; font-size:.88rem; }
div[data-testid="stMetric"] { background:#fffefa; border:1px solid #e5e8df; border-radius:15px; padding:14px; }
.stButton>button { background:#254b3b; color:white; border:0; border-radius:10px; padding:.65rem 1.15rem; font-weight:600; }
.stButton>button:hover { background:#426b52; color:white; border:0; }
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:#e8ede4; border-radius:10px 10px 0 0; padding:10px 18px; }
.stTabs [aria-selected="true"] { background:#fffefa!important; color:#254b3b!important; }
div[data-testid="stDataFrame"] {
    border:1px solid #d5dfd2;
    border-radius:12px;
    overflow:hidden;
    background:#fffefa !important;
}
div[data-testid="stRadio"] label,
div[data-testid="stRadio"] label p,
div[data-testid="stRadio"] label span,
div[role="radiogroup"] label,
div[role="radiogroup"] label p {
    color:#26372e !important;
    opacity:1 !important;
}
div[data-testid="stRadio"] [role="radio"] {
    accent-color:#315b45;
}
.stMarkdown, .stCaption, .stText {
    color:#26372e;
}
hr { border-color:#dfe5dc; }
</style>
""", unsafe_allow_html=True)

# ---------- HELPERS ----------
@st.cache_data
def load_csv(filename):
    path = DATA / filename
    return pd.read_csv(path) if path.exists() else None

@st.cache_resource
def load_model(filename):
    path = MODELS / filename
    return joblib.load(path) if path.exists() else None

def card(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="small-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def money(value):
    return f"PKR {value:,.0f}"

house = load_csv("house_prices.csv")
loan = load_csv("loan_eligibility.csv")
metrics_path = MODELS / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

# ---------- SIDEBAR ----------
st.sidebar.markdown("## ✳️ VERDANT")
st.sidebar.caption("SUPERVISED ML STUDIO")
st.sidebar.divider()
page = st.sidebar.radio(
    "WORKSPACE",
    ["Overview", "House Price Lab", "Loan Eligibility Lab", "Dataset Explorer", "Model Performance"]
)
st.sidebar.divider()
st.sidebar.markdown("**PROJECT STATUS**")
if metrics:
    st.sidebar.success("Models trained and ready")
else:
    st.sidebar.warning("Train models first")
st.sidebar.caption("Regression • Classification • Interactive Analytics")

# ---------- HEADER ----------
st.markdown("""
<div class="hero">
  <h1>Supervised ML Studio</h1>
  <p>Explore data, compare algorithms and turn machine learning models into interactive predictions.</p>
</div>
""", unsafe_allow_html=True)

if page == "Overview":
    st.subheader("Your machine learning workspace")
    st.write("A clean, interactive space for two supervised learning problems — regression and classification.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Learning problems", "02", "Regression + Classification")
    with c2: card("House records", f"{len(house):,}" if house is not None else "—", "Synthetic learning dataset")
    with c3: card("Loan records", f"{len(loan):,}" if loan is not None else "—", "Synthetic learning dataset")
    with c4: card("Trained models", "08" if metrics else "0", "Four algorithms per problem")
    st.write("")
    left, right = st.columns([1.15, .85])
    with left:
        st.markdown("### Explore the labs")
        st.markdown('<div class="section-card"><b>01 · House Price Regression</b><br><span class="small-note">Estimate a sample property price using area, rooms, age, location and parking.</span><hr><b>02 · Loan Eligibility Classification</b><br><span class="small-note">Explore a sample classification model and its class probabilities.</span></div>', unsafe_allow_html=True)
    with right:
        st.markdown("### Project workflow")
        st.markdown('<div class="section-card">① Load datasets<br><br>② Train four algorithms for each task<br><br>③ Compare evaluation metrics<br><br>④ Explore data and test predictions</div>', unsafe_allow_html=True)
    st.info("Start by running train_models.py once. Then open the two interactive labs.")
    st.caption("All included datasets are synthetic and intended for educational use.")

elif page == "House Price Lab":
    st.subheader("House Price Prediction")
    st.write("Adjust the property details and select a trained regression algorithm.")
    model_options = {
        "Linear Regression": "house_linear_regression.joblib",
        "KNN Regressor": "house_knn_regressor.joblib",
        "Decision Tree": "house_decision_tree.joblib",
        "Random Forest": "house_random_forest.joblib"
    }
    a, b = st.columns([1, 1.2])
    with a:
        model_label = st.selectbox("Regression model", list(model_options))
        area = st.slider("Area (square feet)", 500, 4500, 1600, 50)
        bedrooms = st.slider("Bedrooms", 1, 6, 3)
        bathrooms = st.slider("Bathrooms", 1, 5, 2)
        age = st.slider("Property age (years)", 0, 45, 8)
        location = st.selectbox("Location", ["Central", "Suburban", "Outskirts"])
        parking = st.selectbox("Parking", ["Yes", "No"])
        predict = st.button("Estimate house price", use_container_width=True)
    with b:
        st.markdown("### Property snapshot")
        st.markdown('<div class="section-card">Your selected property profile is sent to the chosen trained pipeline. The model handles categorical encoding and numeric scaling automatically.</div>', unsafe_allow_html=True)
        st.write("")
        st.metric("Area", f"{area:,} sq ft")
        st.metric("Rooms", f"{bedrooms} bedrooms · {bathrooms} bathrooms")
        st.metric("Location", location)
        if predict:
            model = load_model(model_options[model_label])
            if model is None:
                st.error("Model file not found. Run train_models.py first.")
            else:
                row = pd.DataFrame([{
                    "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
                    "age_years": age, "location": location, "parking": parking
                }])
                result = float(model.predict(row)[0])
                st.success("Prediction generated")
                st.markdown(f"## {money(result)}")
                st.caption("Educational estimate from a synthetic dataset — not a professional valuation.")

elif page == "Loan Eligibility Lab":
    st.subheader("Loan Eligibility Classification")
    st.warning("Educational demonstration only. This model must not be used to make real lending or eligibility decisions.")
    model_options = {
        "Logistic Regression": "loan_logistic_regression.joblib",
        "KNN Classifier": "loan_knn_classifier.joblib",
        "Decision Tree": "loan_decision_tree.joblib",
        "Random Forest": "loan_random_forest.joblib"
    }
    a, b = st.columns([1, 1.1])
    with a:
        model_label = st.selectbox("Classification model", list(model_options))
        income = st.number_input("Applicant income (PKR)", min_value=0, max_value=1000000, value=75000, step=5000)
        loan_amount = st.number_input("Requested loan amount (PKR)", min_value=50000, max_value=10000000, value=1200000, step=50000)
        credit = st.slider("Credit score", 450, 850, 690)
        term = st.selectbox("Loan term (months)", [120, 180, 240, 300, 360], index=3)
        employment = st.selectbox("Employment status", ["Salaried", "Self-Employed", "Unemployed"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        area_type = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
        predict = st.button("Run classification", use_container_width=True)
    with b:
        st.markdown("### Applicant profile")
        st.markdown('<div class="section-card">Choose a model to see its predicted class and probability distribution. This is a classroom model trained on synthetic data.</div>', unsafe_allow_html=True)
        if predict:
            model = load_model(model_options[model_label])
            if model is None:
                st.error("Model file not found. Run train_models.py first.")
            else:
                row = pd.DataFrame([{
                    "applicant_income": income, "loan_amount": loan_amount,
                    "credit_score": credit, "loan_term_months": term,
                    "employment_status": employment, "education": education,
                    "property_area": area_type
                }])
                prediction = model.predict(row)[0]
                st.success(f"Model output: {prediction}")
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(row)[0]
                    prob_df = pd.DataFrame({"Class": model.classes_, "Probability": probs})
                    fig = px.bar(prob_df, x="Class", y="Probability", color="Class",
                                 color_discrete_sequence=["#9aaf91", "#315b45"], text_auto=".1%")
                    fig.update_layout(template="simple_white", showlegend=False, yaxis_tickformat=".0%")
                    st.plotly_chart(fig, use_container_width=True)

elif page == "Dataset Explorer":
    st.subheader("Dataset Explorer")
    dataset_choice = st.radio("Choose dataset", ["House prices", "Loan eligibility"], horizontal=True)
    df = house if dataset_choice == "House prices" else loan
    if df is None:
        st.error("Dataset not found. Run train_models.py first.")
    else:
        f1, f2, f3 = st.columns(3)
        with f1: card("Rows", f"{len(df):,}")
        with f2: card("Columns", str(len(df.columns)))
        with f3: card("Missing values", str(int(df.isna().sum().sum())))
        st.write("")
        st.markdown("### Filter and inspect records")
        filtered = df.copy()
        cat_cols = filtered.select_dtypes(include=["object"]).columns.tolist()
        with st.expander("Add filters", expanded=True):
            selected_col = st.selectbox("Categorical filter", ["No filter"] + cat_cols)
            if selected_col != "No filter":
                choices = sorted(filtered[selected_col].dropna().unique().tolist())
                selected_values = st.multiselect("Keep values", choices, default=choices)
                filtered = filtered[filtered[selected_col].isin(selected_values)]
        st.caption(f"Showing {len(filtered):,} of {len(df):,} records")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button("Download filtered CSV", filtered.to_csv(index=False).encode("utf-8"), "filtered_dataset.csv", "text/csv")
        st.markdown("### Visual exploration")
        numeric = df.select_dtypes(include="number").columns.tolist()
        if numeric:
            col = st.selectbox("Numeric column", numeric)
            fig = px.histogram(df, x=col, nbins=24, color_discrete_sequence=["#52745b"])
            fig.update_layout(template="simple_white", plot_bgcolor="#fffefa", paper_bgcolor="#fffefa")
            st.plotly_chart(fig, use_container_width=True)
        if cat_cols:
            cat = st.selectbox("Category breakdown", cat_cols)
            counts = df[cat].value_counts().rename_axis(cat).reset_index(name="Records")
            fig = px.bar(counts, x=cat, y="Records", color_discrete_sequence=["#b7c8ae"])
            fig.update_layout(template="simple_white", plot_bgcolor="#fffefa", paper_bgcolor="#fffefa")
            st.plotly_chart(fig, use_container_width=True)

elif page == "Model Performance":
    st.subheader("Model Performance")
    if not metrics:
        st.warning("No evaluation results yet. Run train_models.py first.")
    else:
        task = st.radio("Choose task", ["Regression", "Classification"], horizontal=True)
        if task == "Regression":
            result_df = pd.DataFrame(metrics["regression"])
            st.markdown("### Regression comparison")
            st.dataframe(result_df.style.format({"r2":"{:.3f}", "mae":"{:,.0f}", "rmse":"{:,.0f}"}), use_container_width=True, hide_index=True)
            fig = px.bar(result_df, x="model", y="r2", text_auto=".3f", color_discrete_sequence=["#52745b"])
            fig.update_layout(template="simple_white", yaxis_title="R² score", xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Higher R² is generally better; lower MAE and RMSE indicate smaller prediction errors.")
        else:
            result_df = pd.DataFrame(metrics["classification"])
            st.markdown("### Classification comparison")
            st.dataframe(result_df[["model","accuracy","precision","recall","f1"]].style.format("{:.3f}", subset=["accuracy","precision","recall","f1"]), use_container_width=True, hide_index=True)
            fig = px.bar(result_df.melt(id_vars="model", value_vars=["accuracy","precision","recall","f1"]),
                         x="model", y="value", color="variable", barmode="group",
                         color_discrete_sequence=["#315b45","#9aaf91","#d9b98f","#758b77"])
            fig.update_layout(template="simple_white", yaxis_title="Score", xaxis_title="", yaxis_range=[0,1])
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Accuracy, precision, recall and F1-score summarize different aspects of classification performance.")

st.divider()
st.markdown('<p style="text-align:center;color:#78877c;font-size:.85rem;">VERDANT · SUPERVISED ML STUDIO &nbsp; | &nbsp; Built for learning and exploration</p>', unsafe_allow_html=True)
