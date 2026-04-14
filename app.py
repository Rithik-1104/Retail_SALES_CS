from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(
    page_title="Smart Indian Retail Analytics Lab",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).with_name("data_diwali_sales.csv")
DEFAULT_STATE = "Maharashtra"
INDIA_DATASET_NOTE = """
This virtual lab uses a real India-focused public retail transactions dataset commonly used for Diwali sales analysis.
Large private chains like D-Mart and Reliance do not publicly release customer-level transaction data, so this is the
best classroom-friendly real dataset for building an India-relevant analytics app.
"""


st.markdown(
    """
    <style>
        :root {
            --saffron: #f97316;
            --deep-blue: #0f3d5e;
            --teal: #0f766e;
            --cream: #fffaf0;
            --ink: #14213d;
            --muted: #5f6b7a;
            --card: rgba(255, 255, 255, 0.92);
            --border: rgba(15, 61, 94, 0.10);
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(249, 115, 22, 0.12), transparent 28%),
                radial-gradient(circle at top right, rgba(15, 118, 110, 0.10), transparent 24%),
                linear-gradient(180deg, #fffaf3 0%, #fffefc 42%, #f8fbfd 100%);
            color: var(--ink);
        }
        .hero {
            background: linear-gradient(125deg, #0f3d5e 0%, #155e75 48%, #ea580c 100%);
            padding: 2.2rem 2rem;
            border-radius: 24px;
            color: white;
            box-shadow: 0 22px 50px rgba(15, 61, 94, 0.18);
            margin-bottom: 1.2rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: -0.03em;
        }
        .hero p {
            margin: 0.55rem 0 0 0;
            font-size: 1.03rem;
            color: rgba(255, 255, 255, 0.92);
            max-width: 1000px;
        }
        .pill-row {
            display: flex;
            gap: 0.65rem;
            flex-wrap: wrap;
            margin-top: 1rem;
        }
        .pill {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.18);
            padding: 0.5rem 0.85rem;
            border-radius: 999px;
            font-size: 0.9rem;
            font-weight: 600;
        }
        .glass-card {
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 12px 35px rgba(15, 61, 94, 0.06);
            margin-bottom: 1rem;
        }
        .section-title {
            color: var(--ink);
            font-size: 1.35rem;
            font-weight: 800;
            margin-top: 0.4rem;
            margin-bottom: 0.8rem;
        }
        .small-note {
            color: var(--muted);
            font-size: 0.95rem;
        }
        .insight-box {
            background: linear-gradient(135deg, rgba(255, 247, 237, 0.9), rgba(236, 253, 245, 0.92));
            border-left: 4px solid var(--saffron);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.8rem;
        }
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.8rem;
            margin-top: 0.8rem;
        }
        .summary-tile {
            background: rgba(255,255,255,0.86);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 0.95rem 1rem;
            box-shadow: 0 10px 24px rgba(15, 61, 94, 0.05);
        }
        .summary-tile .label {
            color: var(--muted);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .summary-tile .value {
            color: var(--ink);
            font-size: 1.02rem;
            font-weight: 800;
            margin-top: 0.28rem;
        }
        .step-card {
            background: linear-gradient(135deg, rgba(255,255,255,0.95), rgba(255,247,237,0.95));
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem;
            min-height: 118px;
        }
        .step-card .step-no {
            color: var(--saffron);
            font-weight: 800;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .step-card .step-title {
            color: var(--ink);
            font-size: 1.02rem;
            font-weight: 800;
            margin: 0.4rem 0 0.3rem 0;
        }
        .step-card .step-desc {
            color: var(--muted);
            font-size: 0.93rem;
            line-height: 1.45;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fff7ed 0%, #ffffff 100%);
            border-right: 1px solid rgba(15, 61, 94, 0.08);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.65rem 1rem;
            background: rgba(15, 61, 94, 0.05);
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(15, 61, 94, 0.12), rgba(249, 115, 22, 0.18));
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            border: none;
            background: linear-gradient(135deg, #0f766e 0%, #ea580c 100%);
            color: white;
            font-weight: 700;
        }
        div[data-testid="metric-container"] {
            background: rgba(255, 255, 255, 0.84);
            border: 1px solid rgba(15, 61, 94, 0.08);
            padding: 0.75rem 1rem;
            border-radius: 16px;
            box-shadow: 0 10px 24px rgba(15, 61, 94, 0.05);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, encoding="latin1")
    df.columns = [col.strip().replace(" ", "_").lower() for col in df.columns]
    required_columns = {
        "user_id",
        "cust_name",
        "product_id",
        "gender",
        "age_group",
        "age",
        "marital_status",
        "state",
        "zone",
        "occupation",
        "product_category",
        "orders",
        "amount",
    }
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_columns)}")
    df = df.drop(columns=["status", "unnamed1"], errors="ignore")
    df["state"] = df["state"].astype(str).str.replace("\xa0", " ", regex=False).str.strip()
    df["zone"] = df["zone"].astype(str).str.strip()
    df["occupation"] = df["occupation"].astype(str).str.strip()
    df["product_category"] = df["product_category"].astype(str).str.strip()
    df["gender"] = df["gender"].astype(str).str.strip()
    df["age_group"] = df["age_group"].astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["orders"] = pd.to_numeric(df["orders"], errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["marital_status"] = pd.to_numeric(df["marital_status"], errors="coerce")
    df = df.dropna(subset=["amount", "orders", "age"])

    df["marital_label"] = df["marital_status"].map({0: "Unmarried", 1: "Married"}).fillna("Unknown")
    df["avg_amount_per_order"] = df["amount"] / df["orders"].replace(0, np.nan)
    df["avg_amount_per_order"] = df["avg_amount_per_order"].fillna(df["amount"])
    df["amount_segment"] = pd.qcut(
        df["amount"],
        q=4,
        labels=["Budget", "Value", "Premium", "Elite"],
        duplicates="drop",
    )
    df["high_value_flag"] = (df["amount"] >= df["amount"].quantile(0.75)).astype(int)
    return df


def format_inr(value: float) -> str:
    return f"Rs. {value:,.0f}"


def age_bounds_from_group(age_group: str, fallback_min: int, fallback_max: int) -> tuple[int, int]:
    if age_group == "0-17":
        return 0, 17
    if "+" in age_group:
        start = int(age_group.replace("+", "").strip())
        return start, fallback_max
    if "-" in age_group:
        start, end = age_group.split("-", 1)
        return int(start.strip()), int(end.strip())
    return fallback_min, fallback_max


def category_benchmark_text(df: pd.DataFrame, category: str, threshold: float) -> str:
    category_df = df[df["product_category"] == category]
    if category_df.empty:
        return "No benchmark is available for this product category."
    avg_amount = category_df["amount"].mean()
    high_share = (category_df["amount"] >= threshold).mean() * 100
    return (
        f"For {category}, the average bill in this dataset is {format_inr(avg_amount)} and only "
        f"{high_share:.1f}% of transactions fall into the high-value segment."
    )


def filtered_data(df: pd.DataFrame) -> pd.DataFrame:
    all_states = sorted(df["state"].unique())
    all_zones = sorted(df["zone"].unique())
    all_genders = sorted(df["gender"].unique())
    all_age_groups = sorted(df["age_group"].unique(), key=lambda item: (len(item), item))
    all_occupations = sorted(df["occupation"].unique())
    all_categories = sorted(df["product_category"].unique())
    amount_min, amount_max = int(df["amount"].min()), int(df["amount"].max())

    if "filter_state" not in st.session_state:
        st.session_state.filter_state = {
            "states": all_states,
            "zones": all_zones,
            "genders": all_genders,
            "age_groups": all_age_groups,
            "occupations": all_occupations,
            "categories": all_categories,
            "amount_range": (amount_min, amount_max),
            "preset": "All India",
        }

    st.sidebar.markdown("## Control Panel")
    st.sidebar.caption("Choose a simple preset first, then refine the filters only if needed.")

    preset = st.sidebar.radio(
        "Quick View",
        ["All India", "Tier 1 Focus", "Women Shoppers", "High Spending Range"],
        index=["All India", "Tier 1 Focus", "Women Shoppers", "High Spending Range"].index(
            st.session_state.filter_state.get("preset", "All India")
        ),
    )

    default_states = st.session_state.filter_state["states"]
    default_zones = st.session_state.filter_state["zones"]
    default_genders = st.session_state.filter_state["genders"]
    default_age_groups = st.session_state.filter_state["age_groups"]
    default_occupations = st.session_state.filter_state["occupations"]
    default_categories = st.session_state.filter_state["categories"]
    default_amount_range = st.session_state.filter_state["amount_range"]

    if preset == "All India":
        default_states = all_states
        default_genders = all_genders
        default_amount_range = (amount_min, amount_max)
    elif preset == "Tier 1 Focus":
        top_states = (
            df.groupby("state")["amount"].sum().sort_values(ascending=False).head(5).index.tolist()
        )
        default_states = top_states
    elif preset == "Women Shoppers":
        default_genders = ["F"] if "F" in all_genders else all_genders
    elif preset == "High Spending Range":
        q3 = int(df["amount"].quantile(0.75))
        default_amount_range = (q3, amount_max)

    with st.sidebar.form("filter_form"):
        states = st.multiselect("States", all_states, default=default_states)
        zones = st.multiselect("Zones", all_zones, default=default_zones)
        genders = st.multiselect("Gender", all_genders, default=default_genders)
        age_groups = st.multiselect("Age Group", all_age_groups, default=default_age_groups)
        show_advanced = st.toggle("Show advanced filters", value=False)
        if show_advanced:
            occupations = st.multiselect("Occupation", all_occupations, default=default_occupations)
            categories = st.multiselect("Product Category", all_categories, default=default_categories)
        else:
            occupations = default_occupations
            categories = default_categories
        amount_range = st.slider(
            "Purchase Amount Range",
            min_value=amount_min,
            max_value=amount_max,
            value=default_amount_range,
            step=100,
        )
        apply_filters = st.form_submit_button("Apply filters")

    if apply_filters:
        st.session_state.filter_state = {
            "states": states or all_states,
            "zones": zones or all_zones,
            "genders": genders or all_genders,
            "age_groups": age_groups or all_age_groups,
            "occupations": occupations or all_occupations,
            "categories": categories or all_categories,
            "amount_range": amount_range,
            "preset": preset,
        }

    active = st.session_state.filter_state
    states = active["states"]
    zones = active["zones"]
    genders = active["genders"]
    age_groups = active["age_groups"]
    occupations = active["occupations"]
    categories = active["categories"]
    amount_range = active["amount_range"]

    filtered = df[
        df["state"].isin(states)
        & df["zone"].isin(zones)
        & df["gender"].isin(genders)
        & df["age_group"].isin(age_groups)
        & df["occupation"].isin(occupations)
        & df["product_category"].isin(categories)
        & df["amount"].between(amount_range[0], amount_range[1])
    ].copy()

    st.sidebar.success(f"Showing {len(filtered):,} transactions.")
    st.sidebar.markdown(
        f"""
        **Active summary**

        - Preset: `{active['preset']}`
        - States: `{len(states)}`
        - Zones: `{len(zones)}`
        - Categories: `{len(categories)}`
        """
    )
    return filtered


@st.cache_data
def build_customer_summary(df: pd.DataFrame) -> pd.DataFrame:
    base = (
        df.groupby("user_id")
        .agg(
            total_spend=("amount", "sum"),
            total_orders=("orders", "sum"),
            avg_order_value=("amount", "mean"),
            age=("age", "median"),
            gender=("gender", lambda s: s.mode().iloc[0]),
            age_group=("age_group", lambda s: s.mode().iloc[0]),
            marital_label=("marital_label", lambda s: s.mode().iloc[0]),
            state=("state", lambda s: s.mode().iloc[0]),
            zone=("zone", lambda s: s.mode().iloc[0]),
            occupation=("occupation", lambda s: s.mode().iloc[0]),
            favorite_category=("product_category", lambda s: s.mode().iloc[0]),
            purchase_count=("product_id", "count"),
        )
        .reset_index()
    )
    base["spend_per_order"] = base["total_spend"] / base["total_orders"].replace(0, np.nan)
    base["spend_per_order"] = base["spend_per_order"].fillna(base["avg_order_value"])
    return base


@st.cache_resource
def train_high_value_model(df: pd.DataFrame):
    feature_cols = [
        "gender",
        "age_group",
        "age",
        "marital_label",
        "state",
        "zone",
        "occupation",
        "product_category",
        "orders",
    ]
    model_df = df[feature_cols + ["high_value_flag"]].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        model_df[feature_cols],
        model_df["high_value_flag"],
        test_size=0.25,
        random_state=42,
        stratify=model_df["high_value_flag"],
    )

    categorical_cols = ["gender", "age_group", "marital_label", "state", "zone", "occupation", "product_category"]
    numeric_cols = ["age", "orders"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    pre = model.named_steps["preprocessor"]
    feature_names = list(pre.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_cols))
    feature_names += numeric_cols
    importances = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.named_steps["classifier"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "confusion": confusion_matrix(y_test, preds),
        "report": classification_report(y_test, preds, output_dict=True),
        "test_rows": len(X_test),
        "positive_rate": float(probs.mean()),
    }
    return model, metrics, importances


def run_customer_clustering(customers: pd.DataFrame, n_clusters: int):
    numeric = customers[["total_spend", "total_orders", "avg_order_value", "age", "spend_per_order", "purchase_count"]].copy()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = kmeans.fit_predict(scaled)

    pca = PCA(n_components=2, random_state=42)
    embedded = pca.fit_transform(scaled)

    clustered = customers.copy()
    clustered["cluster_id"] = labels
    clustered["pca_x"] = embedded[:, 0]
    clustered["pca_y"] = embedded[:, 1]

    summary = (
        clustered.groupby("cluster_id")
        .agg(
            customers=("user_id", "count"),
            avg_total_spend=("total_spend", "mean"),
            avg_total_orders=("total_orders", "mean"),
            avg_order_value=("avg_order_value", "mean"),
            avg_age=("age", "mean"),
            dominant_state=("state", lambda s: s.mode().iloc[0]),
            dominant_category=("favorite_category", lambda s: s.mode().iloc[0]),
        )
        .reset_index()
        .sort_values("avg_total_spend", ascending=False)
    )

    names = []
    for _, row in summary.iterrows():
        if row["avg_total_spend"] >= summary["avg_total_spend"].quantile(0.66):
            names.append("Premium Festival Buyers")
        elif row["avg_total_orders"] >= summary["avg_total_orders"].median():
            names.append("Frequent Value Shoppers")
        else:
            names.append("Selective Budget Buyers")
    summary["segment_name"] = names
    name_map = dict(zip(summary["cluster_id"], summary["segment_name"]))
    clustered["segment_name"] = clustered["cluster_id"].map(name_map)
    return clustered, summary


def top_filters_summary(filtered: pd.DataFrame) -> list[str]:
    if filtered.empty:
        return ["No records match the current filters."]

    top_state = filtered.groupby("state")["amount"].sum().sort_values(ascending=False).index[0]
    top_category = filtered.groupby("product_category")["amount"].sum().sort_values(ascending=False).index[0]
    top_occupation = filtered.groupby("occupation")["amount"].mean().sort_values(ascending=False).index[0]
    female_share = (filtered["gender"].eq("F").mean()) * 100
    return [
        f"{top_state} contributes the highest revenue in the current view.",
        f"{top_category} is the strongest product category for the selected audience.",
        f"{top_occupation} customers have the highest average bill value in this slice.",
        f"Female customers account for {female_share:.1f}% of the selected transactions.",
    ]


def make_download_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


@st.cache_data
def build_state_tiers(df: pd.DataFrame) -> pd.DataFrame:
    state_df = (
        df.groupby("state")
        .agg(
            revenue=("amount", "sum"),
            transactions=("user_id", "count"),
            avg_purchase=("amount", "mean"),
            avg_orders=("orders", "mean"),
            unique_customers=("user_id", "nunique"),
            women_share=("gender", lambda s: s.eq("F").mean() * 100),
            top_category=("product_category", lambda s: s.mode().iloc[0]),
        )
        .reset_index()
    )

    state_df["revenue_rank"] = state_df["revenue"].rank(ascending=False, method="dense")
    state_df["avg_purchase_rank"] = state_df["avg_purchase"].rank(ascending=False, method="dense")
    state_df["customer_rank"] = state_df["unique_customers"].rank(ascending=False, method="dense")

    max_rank = float(state_df[["revenue_rank", "avg_purchase_rank", "customer_rank"]].max().max())
    state_df["retail_strength_score"] = (
        (max_rank - state_df["revenue_rank"] + 1) * 0.45
        + (max_rank - state_df["avg_purchase_rank"] + 1) * 0.35
        + (max_rank - state_df["customer_rank"] + 1) * 0.20
    )

    score_bins = state_df["retail_strength_score"].quantile([0.33, 0.66]).tolist()

    def assign_tier(score: float) -> str:
        if score >= score_bins[1]:
            return "Tier 1 Retail Leaders"
        if score >= score_bins[0]:
            return "Tier 2 Growth States"
        return "Tier 3 Emerging States"

    state_df["state_tier"] = state_df["retail_strength_score"].apply(assign_tier)
    state_df = state_df.sort_values("retail_strength_score", ascending=False).reset_index(drop=True)
    return state_df


def run_live_update(label: str) -> None:
    status = st.empty()
    bar = st.progress(0)
    for value in [20, 45, 70, 100]:
        status.info(f"{label}... {value}%")
        bar.progress(value)
    status.success(f"{label} complete.")


try:
    df = load_data()
    filtered = filtered_data(df)
    customers = build_customer_summary(filtered if not filtered.empty else df)
    model, model_metrics, importances = train_high_value_model(df)
    state_tiers = build_state_tiers(df)
except FileNotFoundError:
    st.error("The dataset file `data_diwali_sales.csv` was not found in the project folder.")
    st.info("Keep `app.py` and `data_diwali_sales.csv` in the same folder before running or deploying the app.")
    st.stop()
except ValueError as exc:
    st.error("The dataset format is not matching the expected project structure.")
    st.code(str(exc))
    st.stop()
except Exception as exc:
    st.error("The dashboard could not finish loading because of an unexpected data or model error.")
    st.code(str(exc))
    st.stop()

st.markdown(
    """
    <div class="hero">
        <h1>Smart Indian Retail Analytics Lab</h1>
        <p>
            An India-focused retail dashboard built to make analysis understandable. It shows what the dataset contains,
            how Indian states compare, what customer groups look like, and how machine learning can identify high-value purchases.
        </p>
        <div class="pill-row">
            <div class="pill">Real India retail dataset</div>
            <div class="pill">Interactive filters</div>
            <div class="pill">Statewise retail tiers</div>
            <div class="pill">K-Means clustering</div>
            <div class="pill">High-value purchase prediction</div>
            <div class="pill">State comparison lab</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(f"<div class='glass-card small-note'>{INDIA_DATASET_NOTE}</div>", unsafe_allow_html=True)

action_left, action_right, action_info = st.columns([0.18, 0.2, 0.62])
with action_left:
    if st.button("Refresh Dashboard", use_container_width=True):
        st.cache_data.clear()
        run_live_update("Refreshing dashboard")
        st.rerun()
with action_right:
    if st.button("Update State Tiers", use_container_width=True):
        run_live_update("Recalculating state tiers")
with action_info:
    st.markdown(
        """
        <div class='glass-card small-note'>
            Use <b>Refresh Dashboard</b> after changing filters to quickly demonstrate that the analytics are updating.
            Use <b>Update State Tiers</b> when explaining how the state ranking is recalculated from the latest visible data.
        </div>
        """,
        unsafe_allow_html=True,
    )

if filtered.empty:
    st.error("No rows match the selected filters. Widen the sidebar filters to continue.")
    st.stop()

total_revenue = filtered["amount"].sum()
avg_order_value = filtered["amount"].mean()
top_state_name = filtered.groupby("state")["amount"].sum().sort_values(ascending=False).index[0]
top_state_share = (
    filtered.loc[filtered["state"].eq(top_state_name), "amount"].sum() / total_revenue * 100 if total_revenue else 0
)

metric_cols = st.columns(4)
metric_cols[0].metric("Transactions", f"{len(filtered):,}")
metric_cols[1].metric("Revenue", format_inr(total_revenue))
metric_cols[2].metric("Average Bill", format_inr(avg_order_value))
metric_cols[3].metric(f"{top_state_name} Share", f"{top_state_share:.1f}%")

st.markdown("<div class='section-title'>Project Summary</div>", unsafe_allow_html=True)
st.markdown(
    """
    <div class="summary-grid">
        <div class="summary-tile"><div class="label">Purpose</div><div class="value">Understand Indian retail behavior using a real transaction dataset.</div></div>
        <div class="summary-tile"><div class="label">Analysis</div><div class="value">Clean the data, compare states, and explore customer spending patterns.</div></div>
        <div class="summary-tile"><div class="label">Segmentation</div><div class="value">Group customers into meaningful clusters with K-Means.</div></div>
        <div class="summary-tile"><div class="label">Prediction</div><div class="value">Estimate whether a transaction belongs to the high-value purchase segment.</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

step_cols = st.columns(4)
steps = [
    ("Step 1", "Filter the market", "Choose All India or a preset, then narrow the audience if needed."),
    ("Step 2", "Read the patterns", "Use charts to understand which states, age groups, and categories are stronger."),
    ("Step 3", "Compare states", "See how Indian states fall into retail tiers and compare two states directly."),
    ("Step 4", "Test the model", "Simulate a customer profile and view the predicted purchase segment."),
]
for column, (step_no, title, desc) in zip(step_cols, steps):
    with column:
        st.markdown(
            f"""
            <div class="step-card">
                <div class="step-no">{step_no}</div>
                <div class="step-title">{title}</div>
                <div class="step-desc">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div class='section-title'>Choose What To Explore</div>", unsafe_allow_html=True)
available_views = [
    "Overview",
    "Visual Analytics",
    "Statewise Intelligence",
    "Customer Segments",
    "Prediction Lab",
    "Dataset",
]
selected_views = st.multiselect(
    "Select the sections you want to see",
    available_views,
    default=["Overview", "Statewise Intelligence", "Prediction Lab"],
    help="Choose only the sections you want to demonstrate right now. This keeps the dashboard easier to read.",
)
if not selected_views:
    selected_views = ["Overview"]

selected_view_set = set(selected_views)
st.caption("Tip: For a quick demo, use Overview + Statewise Intelligence + Prediction Lab.")

insight_cols = st.columns([1.4, 1])
with insight_cols[0]:
    st.markdown("<div class='section-title'>What This Dashboard Predicts</div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="insight-box">
            We predict whether a transaction belongs to a <b>high-value purchase segment</b>. In this project,
            a transaction is marked <b>high-value</b> if its purchase amount is in the top 25% of the dataset.
            In simple terms, the model checks whether a customer profile is likely to generate a premium bill amount.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Important: this predicts bill value level, not whether a customer is likely to choose a product category.")
with insight_cols[1]:
    st.markdown("<div class='section-title'>Current Snapshot</div>", unsafe_allow_html=True)
    for note in top_filters_summary(filtered):
        st.markdown(f"<div class='insight-box'>{note}</div>", unsafe_allow_html=True)

if "Overview" in selected_view_set:
    st.markdown("<div class='section-title'>Overview</div>", unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])

    with left:
        st.markdown("<div class='section-title'>Revenue by State</div>", unsafe_allow_html=True)
        state_revenue = (
            filtered.groupby("state", as_index=False)["amount"]
            .sum()
            .sort_values("amount", ascending=False)
            .head(12)
        )
        fig_state = px.bar(
            state_revenue,
            x="amount",
            y="state",
            orientation="h",
            text="amount",
            color="amount",
            color_continuous_scale=["#ffd7ba", "#f97316", "#0f766e"],
        )
        fig_state.update_traces(texttemplate="Rs. %{text:,.0f}", textposition="outside")
        fig_state.update_layout(height=440, xaxis_title="Revenue", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig_state, use_container_width=True)

    with right:
        st.markdown("<div class='section-title'>Zone Revenue Mix</div>", unsafe_allow_html=True)
        zone_revenue = filtered.groupby("zone", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
        fig_zone = px.pie(
            zone_revenue,
            names="zone",
            values="amount",
            hole=0.55,
            color_discrete_sequence=["#f97316", "#0f766e", "#155e75", "#facc15", "#1d4ed8"],
        )
        fig_zone.update_layout(height=440)
        st.plotly_chart(fig_zone, use_container_width=True)

    st.markdown(
        "<div class='glass-card small-note'>This section gives a quick summary of which states contribute the most and how revenue is distributed across zones.</div>",
        unsafe_allow_html=True,
    )

    lower_left, lower_right = st.columns(2)
    with lower_left:
        st.markdown("<div class='section-title'>Age Group and Gender Pattern</div>", unsafe_allow_html=True)
        age_gender = (
            filtered.pivot_table(index="age_group", columns="gender", values="amount", aggfunc="mean")
            .fillna(0)
            .reset_index()
        )
        age_gender_long = age_gender.melt(id_vars="age_group", var_name="gender", value_name="avg_amount")
        fig_age_gender = px.bar(
            age_gender_long,
            x="age_group",
            y="avg_amount",
            color="gender",
            barmode="group",
            color_discrete_sequence=["#0f766e", "#f97316"],
        )
        fig_age_gender.update_layout(height=420, xaxis_title="Age Group", yaxis_title="Average Purchase")
        st.plotly_chart(fig_age_gender, use_container_width=True)

    with lower_right:
        st.markdown("<div class='section-title'>Occupation vs Average Spend</div>", unsafe_allow_html=True)
        occupation_spend = (
            filtered.groupby("occupation", as_index=False)["amount"]
            .mean()
            .sort_values("amount", ascending=True)
        )
        fig_occ = px.bar(
            occupation_spend,
            x="amount",
            y="occupation",
            orientation="h",
            color="amount",
            color_continuous_scale=["#dbeafe", "#0f766e", "#0f3d5e"],
        )
        fig_occ.update_layout(height=420, xaxis_title="Average Purchase", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig_occ, use_container_width=True)

if "Visual Analytics" in selected_view_set:
    st.markdown("<div class='section-title'>Visual Analytics</div>", unsafe_allow_html=True)
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.markdown("<div class='section-title'>Product Category Performance</div>", unsafe_allow_html=True)
        category_perf = (
            filtered.groupby("product_category", as_index=False)
            .agg(revenue=("amount", "sum"), transactions=("product_id", "count"))
            .sort_values("revenue", ascending=False)
        )
        fig_cat = px.treemap(
            category_perf,
            path=["product_category"],
            values="revenue",
            color="transactions",
            color_continuous_scale=["#fff7ed", "#f97316", "#0f766e"],
        )
        fig_cat.update_layout(height=470, margin=dict(t=20, l=10, r=10, b=10))
        st.plotly_chart(fig_cat, use_container_width=True)

    with row1_col2:
        st.markdown("<div class='section-title'>Purchase Amount Distribution</div>", unsafe_allow_html=True)
        fig_hist = px.histogram(
            filtered,
            x="amount",
            nbins=35,
            color="gender",
            opacity=0.78,
            color_discrete_sequence=["#0f766e", "#f97316"],
        )
        fig_hist.update_layout(height=470, xaxis_title="Purchase Amount", yaxis_title="Transactions")
        st.plotly_chart(fig_hist, use_container_width=True)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.markdown("<div class='section-title'>Orders vs Amount</div>", unsafe_allow_html=True)
        scatter_sample = filtered.sample(min(1500, len(filtered)), random_state=42)
        fig_scatter = px.scatter(
            scatter_sample,
            x="orders",
            y="amount",
            color="product_category",
            hover_data=["state", "occupation", "age_group"],
        )
        fig_scatter.update_layout(height=450, xaxis_title="Orders", yaxis_title="Purchase Amount")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with row2_col2:
        st.markdown("<div class='section-title'>Zone and Category Heatmap</div>", unsafe_allow_html=True)
        zone_cat = (
            filtered.pivot_table(
                index="zone",
                columns="product_category",
                values="amount",
                aggfunc="mean",
            )
            .fillna(0)
        )
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=zone_cat.values,
                x=zone_cat.columns,
                y=zone_cat.index,
                colorscale=[[0, "#fff7ed"], [0.5, "#f97316"], [1, "#0f3d5e"]],
                hoverongaps=False,
            )
        )
        fig_heat.update_layout(height=450, xaxis_title="Product Category", yaxis_title="Zone")
        st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown(
        "<div class='glass-card small-note'>These charts show spending patterns across customer groups and product categories in a simple visual way.</div>",
        unsafe_allow_html=True,
    )

if "Statewise Intelligence" in selected_view_set:
    st.markdown("<div class='section-title'>Statewise Intelligence</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Statewise Retail Tiers</div>", unsafe_allow_html=True)
    st.caption(
        "States are grouped into tiers using a combined retail strength score based on revenue, average purchase value, "
        "and unique customer reach. This keeps the logic transparent because every tier is derived from the same retail dataset."
    )

    tier_metrics = st.columns(3)
    tier_metrics[0].metric("Tier 1 States", f"{state_tiers['state_tier'].eq('Tier 1 Retail Leaders').sum()}")
    tier_metrics[1].metric("Tier 2 States", f"{state_tiers['state_tier'].eq('Tier 2 Growth States').sum()}")
    tier_metrics[2].metric("Tier 3 States", f"{state_tiers['state_tier'].eq('Tier 3 Emerging States').sum()}")

    tier_left, tier_right = st.columns([1.15, 0.85])
    with tier_left:
        fig_tier = px.bar(
            state_tiers,
            x="retail_strength_score",
            y="state",
            color="state_tier",
            orientation="h",
            text="retail_strength_score",
            color_discrete_map={
                "Tier 1 Retail Leaders": "#0f766e",
                "Tier 2 Growth States": "#f97316",
                "Tier 3 Emerging States": "#0f3d5e",
            },
        )
        fig_tier.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_tier.update_layout(height=520, xaxis_title="Retail Strength Score", yaxis_title="")
        st.plotly_chart(fig_tier, use_container_width=True)

    with tier_right:
        st.dataframe(
            state_tiers.rename(
                columns={
                    "state": "State",
                    "revenue": "Revenue",
                    "transactions": "Transactions",
                    "avg_purchase": "Avg Purchase",
                    "avg_orders": "Avg Orders",
                    "unique_customers": "Unique Customers",
                    "women_share": "Women Share %",
                    "top_category": "Top Category",
                    "retail_strength_score": "Retail Score",
                    "state_tier": "Tier",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("<div class='section-title'>State Comparison Lab</div>", unsafe_allow_html=True)
    state_options = sorted(df["state"].unique())
    default_index = state_options.index(DEFAULT_STATE) if DEFAULT_STATE in state_options else 0
    compare_cols = st.columns(2)
    state_a = compare_cols[0].selectbox("State A", state_options, index=default_index)
    state_b = compare_cols[1].selectbox("State B", state_options, index=0 if default_index != 0 else 1)

    focus_a = df[df["state"].eq(state_a)]
    focus_b = df[df["state"].eq(state_b)]

    compare = pd.DataFrame(
        {
            "Metric": ["Transactions", "Revenue", "Average Purchase", "Average Orders", "Women Share", "Retail Tier"],
            state_a: [
                len(focus_a),
                format_inr(focus_a["amount"].sum()),
                format_inr(focus_a["amount"].mean()),
                focus_a["orders"].mean(),
                focus_a["gender"].eq("F").mean() * 100,
                state_tiers.loc[state_tiers["state"].eq(state_a), "state_tier"].iloc[0],
            ],
            state_b: [
                len(focus_b),
                format_inr(focus_b["amount"].sum()),
                format_inr(focus_b["amount"].mean()),
                focus_b["orders"].mean(),
                focus_b["gender"].eq("F").mean() * 100,
                state_tiers.loc[state_tiers["state"].eq(state_b), "state_tier"].iloc[0],
            ],
        }
    )
    st.dataframe(compare, use_container_width=True, hide_index=True)

    spot_left, spot_right = st.columns(2)
    with spot_left:
        combined_occ = pd.concat(
            [
                focus_a.groupby("occupation", as_index=False)["amount"].sum().assign(state=state_a),
                focus_b.groupby("occupation", as_index=False)["amount"].sum().assign(state=state_b),
            ],
            ignore_index=True,
        )
        fig_focus_occ = px.bar(
            combined_occ,
            x="occupation",
            y="amount",
            color="state",
            barmode="group",
            color_discrete_sequence=["#0f766e", "#f97316"],
        )
        fig_focus_occ.update_layout(height=430, xaxis_title="", yaxis_title="Revenue")
        st.plotly_chart(fig_focus_occ, use_container_width=True)

    with spot_right:
        combined_cat = pd.concat(
            [
                focus_a.groupby("product_category", as_index=False)["amount"].mean().assign(state=state_a),
                focus_b.groupby("product_category", as_index=False)["amount"].mean().assign(state=state_b),
            ],
            ignore_index=True,
        )
        fig_focus_cat = px.bar(
            combined_cat.sort_values("amount", ascending=False).head(16),
            x="amount",
            y="product_category",
            color="state",
            orientation="h",
            barmode="group",
            color_discrete_sequence=["#0f766e", "#f97316"],
        )
        fig_focus_cat.update_layout(height=430, xaxis_title="Average Purchase", yaxis_title="")
        st.plotly_chart(fig_focus_cat, use_container_width=True)

    better_state = (
        state_a
        if state_tiers.loc[state_tiers["state"].eq(state_a), "retail_strength_score"].iloc[0]
        >= state_tiers.loc[state_tiers["state"].eq(state_b), "retail_strength_score"].iloc[0]
        else state_b
    )
    st.markdown(
        f"""
        <div class="insight-box">
            In this comparison, <b>{better_state}</b> shows the stronger overall retail profile based on the dataset's
            statewise retail strength score. This makes your project much easier to present because you can explain
            not just one state, but why some states behave like retail leaders while others are growth or emerging markets.
        </div>
        """,
        unsafe_allow_html=True,
    )

if "Customer Segments" in selected_view_set:
    st.markdown("<div class='section-title'>Customer Segments</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>K-Means Customer Segmentation</div>", unsafe_allow_html=True)
    st.caption(
        "Customer-level rows are created by grouping repeated transactions by user. We then cluster customers using "
        "spend, order behavior, age, and purchase frequency."
    )
    cluster_count = st.slider("Number of clusters", min_value=3, max_value=6, value=4)
    clustered_customers, cluster_summary = run_customer_clustering(customers, cluster_count)

    seg_left, seg_right = st.columns([1.2, 1])
    with seg_left:
        fig_cluster = px.scatter(
            clustered_customers,
            x="pca_x",
            y="pca_y",
            color="segment_name",
            hover_data=["state", "favorite_category", "total_spend", "total_orders"],
            color_discrete_sequence=["#0f766e", "#f97316", "#0f3d5e", "#eab308", "#dc2626", "#2563eb"],
        )
        fig_cluster.update_layout(height=500, xaxis_title="Customer Pattern Axis 1", yaxis_title="Customer Pattern Axis 2")
        st.plotly_chart(fig_cluster, use_container_width=True)

    with seg_right:
        summary_display = cluster_summary.copy()
        summary_display["avg_total_spend"] = summary_display["avg_total_spend"].round(0)
        summary_display["avg_total_orders"] = summary_display["avg_total_orders"].round(1)
        summary_display["avg_order_value"] = summary_display["avg_order_value"].round(0)
        summary_display["avg_age"] = summary_display["avg_age"].round(1)
        st.dataframe(
            summary_display.rename(
                columns={
                    "cluster_id": "Cluster",
                    "customers": "Customers",
                    "avg_total_spend": "Avg Spend",
                    "avg_total_orders": "Avg Orders",
                    "avg_order_value": "Avg Order Value",
                    "avg_age": "Avg Age",
                    "dominant_state": "Leading State",
                    "dominant_category": "Top Category",
                    "segment_name": "Segment Name",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    top_segment = cluster_summary.sort_values("avg_total_spend", ascending=False).iloc[0]
    st.markdown(
        f"""
        <div class="insight-box">
            The most valuable segment in the current filtered view is <b>{top_segment['segment_name']}</b>. These
            customers show an average spend of <b>{format_inr(top_segment['avg_total_spend'])}</b>, with the strongest
            presence in <b>{top_segment['dominant_state']}</b> and a preference for <b>{top_segment['dominant_category']}</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

if "Prediction Lab" in selected_view_set:
    st.markdown("<div class='section-title'>Prediction Lab</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>High-Value Purchase Prediction</div>", unsafe_allow_html=True)
    pred_left, pred_right = st.columns([1.1, 0.9])

    with pred_left:
        metric_a, metric_b, metric_c = st.columns(3)
        metric_a.metric("Model Accuracy", f"{model_metrics['accuracy'] * 100:.1f}%")
        metric_b.metric("F1 Score", f"{model_metrics['f1']:.2f}")
        metric_c.metric("Test Rows", f"{model_metrics['test_rows']:,}")

        cm = model_metrics["confusion"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted: Normal", "Predicted: High-Value"],
                y=["Actual: Normal", "Actual: High-Value"],
                colorscale=[[0, "#fff7ed"], [0.5, "#f97316"], [1, "#0f3d5e"]],
                text=cm,
                texttemplate="%{text}",
            )
        )
        fig_cm.update_layout(height=360, margin=dict(t=20, l=0, r=0, b=0))
        st.plotly_chart(fig_cm, use_container_width=True)

        st.markdown("<div class='section-title'>Most Influential Features</div>", unsafe_allow_html=True)
        top_importance = importances.head(12).copy()
        fig_imp = px.bar(
            top_importance.sort_values("importance"),
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale=["#fde68a", "#f97316", "#0f766e"],
        )
        fig_imp.update_layout(height=420, yaxis_title="", xaxis_title="Model Importance", coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    with pred_right:
        st.caption(
            "This section estimates whether the bill is likely to be high-value. It does not predict category preference."
        )
        selected_age_group = st.selectbox(
            "Age Group",
            sorted(df["age_group"].unique(), key=lambda item: (len(item), item)),
            key="prediction_age_group",
        )
        min_age, max_age = age_bounds_from_group(
            selected_age_group,
            int(df["age"].min()),
            int(df["age"].max()),
        )
        with st.form("prediction_form"):
            gender = st.selectbox("Gender", sorted(df["gender"].unique()))
            age_group = selected_age_group
            default_age = min(max(25, min_age), max_age)
            age = st.slider("Age", min_value=min_age, max_value=max_age, value=default_age)
            marital_label = st.selectbox("Marital Status", sorted(df["marital_label"].unique()))
            state = st.selectbox("State", sorted(df["state"].unique()), index=sorted(df["state"].unique()).index(DEFAULT_STATE))
            zone = st.selectbox("Zone", sorted(df["zone"].unique()))
            occupation = st.selectbox("Occupation", sorted(df["occupation"].unique()))
            product_category = st.selectbox("Product Category", sorted(df["product_category"].unique()))
            orders = st.slider("Number of Orders", min_value=int(df["orders"].min()), max_value=int(df["orders"].max()), value=2)
            submitted = st.form_submit_button("Predict customer segment")

        if submitted:
            try:
                sample = pd.DataFrame(
                    [
                        {
                            "gender": gender,
                            "age_group": age_group,
                            "age": age,
                            "marital_label": marital_label,
                            "state": state,
                            "zone": zone,
                            "occupation": occupation,
                            "product_category": product_category,
                            "orders": orders,
                        }
                    ]
                )
                probability = model.predict_proba(sample)[0, 1]
                prediction = model.predict(sample)[0]
                label = "High-Value Purchase Likely" if prediction == 1 else "Normal Purchase Likely"
                color = "#0f766e" if prediction == 1 else "#0f3d5e"
                st.markdown(
                    f"""
                    <div style="background: rgba(255,255,255,0.95); border: 1px solid rgba(15,61,94,0.08);
                         border-radius: 18px; padding: 1rem; margin-top: 0.5rem;">
                        <div style="font-size: 0.95rem; color: #5f6b7a;">Prediction result</div>
                        <div style="font-size: 1.4rem; font-weight: 800; color: {color};">{label}</div>
                        <div style="margin-top: 0.35rem;">High-value probability:
                            <b>{probability * 100:.1f}%</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.info(category_benchmark_text(df, product_category, df["amount"].quantile(0.75)))
            except Exception as exc:
                st.error("Prediction could not be completed for the selected values.")
                st.code(str(exc))

if "Dataset" in selected_view_set:
    st.markdown("<div class='section-title'>Dataset</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Dataset and Download</div>", unsafe_allow_html=True)
    meta_a, meta_b, meta_c, meta_d = st.columns(4)
    meta_a.metric("Rows", f"{len(df):,}")
    meta_b.metric("States", f"{df['state'].nunique()}")
    meta_c.metric("Occupations", f"{df['occupation'].nunique()}")
    meta_d.metric("Categories", f"{df['product_category'].nunique()}")

    st.caption(
        "This dataset supports India-level analysis with state and zone granularity. The dashboard stays at state level, "
        "so the explanations remain realistic and easy to understand."
    )

    with st.expander("Teacher Notes: What the app is doing"):
        st.write(
            "1. It cleans the original dataset by removing empty columns and fixing missing values.\n"
            "2. It creates business features such as amount segment and high-value flag.\n"
            "3. It compares Indian states using a retail strength score.\n"
            "4. It groups customers using K-Means clustering.\n"
            "5. It predicts whether a transaction is likely to be high-value."
        )

    st.dataframe(
        filtered[
            [
                "user_id",
                "cust_name",
                "gender",
                "age_group",
                "state",
                "zone",
                "occupation",
                "product_category",
                "orders",
                "amount",
                "amount_segment",
            ]
        ].head(200),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download filtered CSV",
        data=make_download_bytes(filtered),
        file_name="filtered_indian_retail_lab_data.csv",
        mime="text/csv",
    )

st.markdown(
    """
    <div class="glass-card small-note">
        <b>Dashboard summary:</b> This app cleans a real Indian retail dataset, compares states using transparent retail metrics,
        segments customers, and predicts high-value purchases. It is designed to be understandable for both users and teachers,
        with every section showing a clear purpose.
    </div>
    """,
    unsafe_allow_html=True,
)

