import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image

st.set_page_config(
    page_title="Airline Satisfaction Prediction",
    page_icon="✈️",
    layout="wide"
)


# ---------- PREMIUM UI THEME ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --ink: #eaf1ff;
  --muted: #9fb0ca;
  --panel: rgba(18, 34, 61, .78);
  --line: rgba(148, 178, 220, .17);
  --blue: #5aa7ff;
  --cyan: #55d6e8;
}
.stApp {
  background:
    radial-gradient(ellipse at 12% 0%, rgba(34, 91, 165, .28), transparent 38%),
    radial-gradient(ellipse at 92% 8%, rgba(31, 177, 198, .13), transparent 30%),
    linear-gradient(145deg, #071426 0%, #0a1930 52%, #0b2039 100%);
  color: var(--ink);
  font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: rgba(5, 16, 31, .72); }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { max-width: 1480px; padding-top: 2rem; padding-bottom: 3rem; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.025em; }
h1 { color: #f3f7ff; font-weight: 700 !important; }
h2, h3 { color: #e5efff; }
p, li, label, .stMarkdown { color: #d1def1; }
small, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
[data-testid="stMetric"] {
  background: linear-gradient(145deg, rgba(25, 48, 82, .9), rgba(13, 29, 53, .9));
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 18px 20px;
  box-shadow: 0 12px 32px rgba(0,0,0,.16);
}
[data-testid="stMetricLabel"] { color: #a9bddb !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #f4f8ff !important; font-family: 'Space Grotesk', sans-serif; }
[data-testid="stMetricDelta"] { color: #65dfc0 !important; }
.stTabs [data-baseweb="tab-list"] {
  gap: 8px; background: rgba(11, 26, 47, .86); padding: 8px;
  border: 1px solid var(--line); border-radius: 16px;
}
.stTabs [data-baseweb="tab"] {
  height: 44px; padding: 0 18px; border-radius: 11px;
  color: #a9bddb; font-weight: 650; background: transparent;
}
.stTabs [aria-selected="true"] {
  color: #071426 !important;
  background: linear-gradient(100deg, #65b5ff, #64e0e2) !important;
}
.stTabs [data-baseweb="tab-highlight"] { background: transparent; }
div[data-testid="stForm"], div[data-testid="stExpander"], div[data-testid="stDataFrame"],
div[data-testid="stPlotlyChart"], div[data-testid="stImage"] {
  border: 1px solid var(--line);
  border-radius: 16px;
  overflow: hidden;
}
div[data-testid="stForm"] {
  background: rgba(14, 31, 55, .72);
  padding: 18px;
}
div[data-testid="stExpander"] { background: rgba(15, 32, 56, .62); }
.stButton button, .stFormSubmitButton button {
  border: 0 !important; border-radius: 12px !important;
  color: #06182c !important; font-weight: 800 !important;
  background: linear-gradient(100deg, #67b8ff, #61e0df) !important;
  min-height: 44px; box-shadow: 0 8px 24px rgba(62, 166, 220, .18);
}
.stButton button:hover, .stFormSubmitButton button:hover {
  filter: brightness(1.08); transform: translateY(-1px);
}
.stSelectbox [data-baseweb="select"] > div,
.stNumberInput input, .stTextInput input {
  background: #102642 !important; border-color: rgba(145,180,225,.25) !important;
  color: #eff6ff !important; border-radius: 10px !important;
}
.stSlider [data-baseweb="slider"] { padding-top: 8px; }
hr { border-color: rgba(148,178,220,.16) !important; }
div[data-testid="stAlert"] { border-radius: 14px; }
.airline-hero {
  position: relative; overflow: hidden; padding: 28px 32px; margin: 8px 0 24px;
  border: 1px solid rgba(129,185,239,.23); border-radius: 24px;
  background: linear-gradient(115deg, rgba(25,64,110,.92), rgba(13,45,75,.88) 58%, rgba(13,76,91,.78));
  box-shadow: 0 18px 50px rgba(0,0,0,.2);
}
.airline-hero:after {
  content: "✈"; position: absolute; right: 38px; top: -28px;
  font-size: 150px; color: rgba(215,240,255,.08); transform: rotate(-12deg);
}
.airline-eyebrow { color: #7fe1e7; font-size: 12px; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
.airline-hero h1 { margin: 7px 0 5px; font-size: clamp(28px, 4vw, 42px); }
.airline-hero p { margin: 0; color: #c2d8f2; font-size: 15px; }
.section-kicker {
  color: #69d7e4; font-size: 11px; font-weight: 800; letter-spacing: .14em;
  text-transform: uppercase; margin-bottom: -8px;
}
div[data-testid="stVerticalBlock"] > div:has(> .section-kicker) { gap: .35rem; }
footer { visibility: hidden; }
/* Responsive layouts for phones, tablets and desktops */
@media (max-width: 800px) {
  .block-container { padding: .85rem .75rem 1.5rem !important; }
  .airline-hero { padding: 20px 18px; margin: 4px 0 16px; border-radius: 18px; }
  .airline-hero:after { right: 5px; top: -8px; font-size: 76px; }
  .airline-hero p { max-width: 88%; font-size: 13px; line-height: 1.5; }
  h1 { font-size: 1.75rem !important; }
  h2 { font-size: 1.35rem !important; }
  h3 { font-size: 1.12rem !important; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: .65rem !important; }
  [data-testid="column"] { min-width: min(100%, 145px) !important; flex: 1 1 145px !important; }
  .stTabs [data-baseweb="tab-list"] { overflow-x: auto; flex-wrap: nowrap; gap: 5px; padding: 5px; }
  .stTabs [data-baseweb="tab"] { flex: 0 0 auto; height: 40px; padding: 0 12px; font-size: 12px; }
  [data-testid="stDataFrame"] { overflow-x: auto; }
  .stButton button, .stFormSubmitButton button { width: 100%; min-height: 46px; }
  div[data-testid="stForm"] { padding: 12px; }
}
@media (max-width: 420px) {
  .block-container { padding-left: .55rem !important; padding-right: .55rem !important; }
  .airline-hero h1 { font-size: 1.5rem !important; }
  [data-testid="stMetric"] { padding: 12px; }
  [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
}
</style>
""", unsafe_allow_html=True)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_FILES = {
    "Gaussian Naive Bayes": MODEL_DIR / "gaussian_nb_pipeline.pkl",
    "Decision Tree": MODEL_DIR / "decision_tree_pipeline.pkl",
    "Logistic Regression": MODEL_DIR / "logistic_regression_pipeline.pkl",
    "Random Forest": MODEL_DIR / "random_forest_pipeline.pkl",
    "XGBoost": MODEL_DIR / "xgboost_pipeline.pkl",
}

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


DATA_PATHS = [
    BASE_DIR / "data" / "raw" / "train.csv",
    BASE_DIR / "data" / "train.csv",
    BASE_DIR / "train.csv",
    BASE_DIR / "train(1).csv"
]

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

data_path = next((p for p in DATA_PATHS if p.exists()), None)

st.markdown("""
<div class="airline-hero">
  <div class="airline-eyebrow">Intelligent passenger experience analytics</div>
  <h1>Airline Passenger Satisfaction</h1>
  <p>Machine learning insights • Model evaluation • Interactive satisfaction prediction</p>
</div>
""", unsafe_allow_html=True)

overview, analysis, performance, prediction_tab, upload_tab, about = st.tabs([
    "Overview",
    "Dataset Analysis",
    "Model Performance",
    "Prediction",
    "Upload New Data",
    "About Model"
])

# ---------------- OVERVIEW ----------------

with overview:

    st.header("Project Overview")

    st.write(
        "This project predicts airline passenger satisfaction "
        "using Machine Learning algorithms."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Best Model", "XGBoost")

    with col2:
        st.metric("Testing Accuracy", "96.01%")

    with col3:
        st.metric("ROC-AUC", "97.86%")

    with col4:
        st.metric("Algorithms Compared", "5")

    st.divider()

    st.subheader("Final Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Precision", "96.02%")

    with col2:
        st.metric("Recall", "94.84%")

    with col3:
        st.metric("F1-Score", "95.43%")

    st.divider()

    st.subheader("Project Highlights")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        - Dataset-based passenger analysis
        - Five Machine Learning algorithms
        - Data preprocessing and feature encoding
        """)

    with col2:
        st.markdown("""
        - Model comparison and evaluation
        - XGBoost as the selected final model
        - Interactive passenger prediction
        """)




# ---------------- DATASET ANALYSIS ----------------

with analysis:

    st.header("Dataset Analysis")
    st.write(
        "Exploratory Data Analysis (EDA) is performed to understand "
        "the dataset, feature distributions, outliers, and relationships "
        "between passenger satisfaction and different features."
    )

    if data_path is not None:

        df = load_data(str(data_path))

        if "satisfaction" in df.columns:

            target_values = (
                df["satisfaction"]
                .astype(str)
                .str.lower()
                .map({
                    "true": True,
                    "false": False,
                    "1": True,
                    "0": False
                })
            )

            total = len(df)
            total_columns = len(df.columns)

            numerical_features = df.select_dtypes(
                include=["number"]
            ).columns.tolist()

            categorical_features = df.select_dtypes(
                include=["object", "category", "string"]
            ).columns.tolist()

            numerical_features = [
                col for col in numerical_features
                if col != "satisfaction"
            ]

            categorical_features = [
                col for col in categorical_features
                if col != "satisfaction"
            ]

            # 1. DATASET OVERVIEW

            st.subheader("1. Dataset Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Records", f"{total:,}")
            col2.metric("Total Columns", total_columns)
            col3.metric("Numerical Features", len(numerical_features))
            col4.metric("Categorical Features", len(categorical_features))

            st.write("**Dataset Dimensions:**", df.shape)

            with st.expander("View Dataset Information"):

                info_table = pd.DataFrame({
                    "Column Name": df.columns,
                    "Data Type": df.dtypes.astype(str).values,
                    "Non-Null Values": df.notnull().sum().values
                })

                st.dataframe(
                    info_table,
                    use_container_width=True,
                    hide_index=True
                )

                st.write("**Column Names:**")
                st.write(df.columns.tolist())

                st.subheader("Statistical Summary")

                st.dataframe(
                    df.describe(include="all").T,
                    use_container_width=True
                )

            st.divider()

            # 2. DATA QUALITY ANALYSIS

            st.subheader("2. Data Quality Analysis")

            missing_values = df.isnull().sum()

            missing_table = pd.DataFrame({
                "Missing Values": missing_values,
                "Missing Percentage": (
                    missing_values / total
                ) * 100
            })

            duplicate_count = int(df.duplicated().sum())
            total_missing = int(missing_values.sum())

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Missing Values", f"{total_missing:,}")
            col2.metric("Duplicate Records", f"{duplicate_count:,}")
            col3.metric(
                "Data Quality",
                "No Missing Data" if total_missing == 0 else "Missing Data Found"
            )

            st.write("**Missing Values Analysis:**")

            st.dataframe(
                missing_table.style.format({
                    "Missing Percentage": "{:.2f}%"
                }),
                use_container_width=True
            )

            st.write("**Total Duplicate Rows:**", f"{duplicate_count:,}")

            st.divider()

            # 3. FEATURE IDENTIFICATION

            st.subheader("3. Numerical and Categorical Features")

            col1, col2 = st.columns(2)

            with col1:
                st.write(
                    f"**Numerical Features ({len(numerical_features)})**"
                )
                st.write(numerical_features)

            with col2:
                st.write(
                    f"**Categorical Features ({len(categorical_features)})**"
                )
                st.write(categorical_features)

            st.divider()

            # 4. TARGET VARIABLE ANALYSIS

            st.subheader("4. Target Variable Analysis")

            target_counts = target_values.value_counts().reindex(
                [False, True],
                fill_value=0
            )

            target_analysis = pd.DataFrame({
                "Passenger Category": [
                    "Neutral or Dissatisfied",
                    "Satisfied"
                ],
                "Count": [
                    int(target_counts.loc[False]),
                    int(target_counts.loc[True])
                ],
                "Percentage": [
                    target_counts.loc[False] / total * 100,
                    target_counts.loc[True] / total * 100
                ]
            })

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Neutral / Dissatisfied",
                    f"{int(target_counts.loc[False]):,}"
                )

            with col2:
                st.metric(
                    "Satisfied",
                    f"{int(target_counts.loc[True]):,}"
                )

            st.dataframe(
                target_analysis.style.format({
                    "Percentage": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

            fig, ax = plt.subplots(figsize=(9, 5))

            bars = ax.bar(
                ["Neutral / Dissatisfied", "Satisfied"],
                target_analysis["Count"],
                color=["#E76F51", "#2A9D8F"]
            )

            ax.set_title("Distribution of Passenger Satisfaction")
            ax.set_xlabel("Passenger Category")
            ax.set_ylabel("Number of Passengers")

            for bar, percentage in zip(
                bars,
                target_analysis["Percentage"]
            ):
                height = bar.get_height()

                ax.annotate(
                    f"{int(height):,}\n({percentage:.2f}%)",
                    (bar.get_x() + bar.get_width() / 2, height),
                    ha="center",
                    va="bottom"
                )

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.divider()

            # Sample for distribution and boxplot visualizations only

            plot_data = df[numerical_features].sample(
                n=min(50000, total),
                random_state=42
            )

            # 5. NUMERICAL FEATURES DISTRIBUTION

            st.subheader("5. Numerical Features Distribution")

            st.caption(
                "Histograms are displayed for all numerical features. "
                "A fixed sample of up to 50,000 records is used for plotting."
            )

            number_of_features = len(numerical_features)
            number_of_columns = 4
            number_of_rows = (
                number_of_features + number_of_columns - 1
            ) // number_of_columns

            fig, axes = plt.subplots(
                number_of_rows,
                number_of_columns,
                figsize=(18, number_of_rows * 3.5)
            )

            axes = axes.flatten()

            for i, feature in enumerate(numerical_features):

                sns.histplot(
                    data=plot_data,
                    x=feature,
                    bins=30,
                    color="steelblue",
                    ax=axes[i]
                )

                axes[i].set_title(feature, fontsize=10)
                axes[i].set_xlabel("")
                axes[i].set_ylabel("Frequency")

            for i in range(number_of_features, len(axes)):
                axes[i].set_visible(False)

            fig.suptitle(
                "Distribution of Numerical Features",
                fontsize=16
            )

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.divider()

            # 6. OUTLIER ANALYSIS

            st.subheader("6. Outlier Analysis Using Boxplots")

            outlier_features = [
                "Age",
                "Flight Distance",
                "Departure Delay in Minutes",
                "Arrival Delay in Minutes"
            ]

            available_outlier_features = [
                feature for feature in outlier_features
                if feature in df.columns
            ]

            fig, axes = plt.subplots(
                2, 2,
                figsize=(14, 9)
            )

            axes = axes.flatten()

            for i, feature in enumerate(available_outlier_features):

                sns.boxplot(
                    data=plot_data,
                    y=feature,
                    color="lightblue",
                    ax=axes[i]
                )

                axes[i].set_title(feature)
                axes[i].set_ylabel("Value")

            for i in range(
                len(available_outlier_features),
                len(axes)
            ):
                axes[i].set_visible(False)

            fig.suptitle(
                "Outlier Analysis of Numerical Features",
                fontsize=16
            )

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "Boxplots help identify potential outliers. "
                "These observations are retained in the dataset."
            )

            st.divider()

            # 7. CATEGORICAL FEATURES DISTRIBUTION

            st.subheader("7. Categorical Features Distribution")

            st.caption(
                "Count plots show the frequency of categories "
                "for each categorical feature."
            )

            number_of_categories = len(categorical_features)
            category_columns = 2
            category_rows = (
                number_of_categories + category_columns - 1
            ) // category_columns

            if number_of_categories > 0:

                fig, axes = plt.subplots(
                    category_rows,
                    category_columns,
                    figsize=(14, category_rows * 4)
                )

                axes = axes.flatten()

                for i, feature in enumerate(categorical_features):

                    counts = df[feature].value_counts()

                    axes[i].bar(
                        counts.index.astype(str),
                        counts.values,
                        color="steelblue"
                    )

                    axes[i].set_title(feature)
                    axes[i].set_xlabel(feature)
                    axes[i].set_ylabel("Number of Passengers")
                    axes[i].tick_params(
                        axis="x",
                        rotation=15
                    )

                    for bar in axes[i].patches:
                        height = bar.get_height()

                        axes[i].annotate(
                            f"{int(height):,}",
                            (
                                bar.get_x() + bar.get_width() / 2,
                                height
                            ),
                            ha="center",
                            va="bottom",
                            fontsize=9
                        )

                for i in range(
                    number_of_categories,
                    len(axes)
                ):
                    axes[i].set_visible(False)

                fig.suptitle(
                    "Distribution of Categorical Features",
                    fontsize=16
                )

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            st.divider()

            # 8. CORRELATION ANALYSIS

            st.subheader("8. Correlation Analysis")

            correlation_data = df[numerical_features].copy()

            correlation_data["satisfaction"] = (
                target_values.astype(int)
            )

            correlation_matrix = correlation_data.corr()

            fig, ax = plt.subplots(figsize=(16, 13))

            sns.heatmap(
                correlation_matrix,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                linewidths=0.5,
                ax=ax
            )

            ax.set_title(
                "Correlation Heatmap of Numerical Features"
            )

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            satisfaction_correlation = (
                correlation_matrix["satisfaction"]
                .drop("satisfaction")
                .sort_values(ascending=False)
            )

            st.write(
                "**Correlation of Numerical Features with Satisfaction:**"
            )

            st.dataframe(
                satisfaction_correlation.to_frame(
                    name="Correlation"
                ).style.format("{:.2f}"),
                use_container_width=True
            )

            st.divider()

            # 9. SERVICE RATINGS ANALYSIS

            st.subheader(
                "9. Service Ratings Based on Passenger Satisfaction"
            )

            rating_features = [
                "Inflight wifi service",
                "Departure/Arrival time convenient",
                "Ease of Online booking",
                "Gate location",
                "Food and drink",
                "Online boarding",
                "Seat comfort",
                "Inflight entertainment",
                "On-board service",
                "Leg room service",
                "Baggage handling",
                "Checkin service",
                "Cleanliness"
            ]

            available_rating_features = [
                feature for feature in rating_features
                if feature in df.columns
            ]

            rating_data = df[available_rating_features].copy()

            rating_data["Passenger Category"] = target_values.map({
                False: "Neutral or Dissatisfied",
                True: "Satisfied"
            })

            rating_analysis = (
                rating_data
                .groupby("Passenger Category")[available_rating_features]
                .mean()
                .T
            )

            rating_analysis = rating_analysis.reindex(
                columns=[
                    "Neutral or Dissatisfied",
                    "Satisfied"
                ]
            )

            rating_analysis["Difference"] = (
                rating_analysis["Satisfied"]
                - rating_analysis["Neutral or Dissatisfied"]
            )

            st.write("**Average Service Ratings Comparison:**")

            st.dataframe(
                rating_analysis.style.format("{:.2f}"),
                use_container_width=True
            )

            fig, ax = plt.subplots(figsize=(15, 6))

            rating_analysis[
                [
                    "Neutral or Dissatisfied",
                    "Satisfied"
                ]
            ].plot(
                kind="bar",
                width=0.8,
                ax=ax
            )

            ax.set_title(
                "Average Service Ratings by Passenger Satisfaction"
            )

            ax.set_xlabel("Service Features")
            ax.set_ylabel("Average Rating")
            ax.tick_params(
                axis="x",
                rotation=45
            )

            ax.legend(title="Passenger Category")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.divider()

            # EDA SUMMARY

            st.subheader("10. EDA Summary and Key Findings")

            st.write(
                f"1. The dataset contains {total:,} passenger records "
                f"and {total_columns} columns."
            )

            st.write(
                f"2. A total of {total_missing:,} missing values "
                f"were found in the dataset."
            )

            st.write(
                f"3. A total of {duplicate_count:,} duplicate records "
                f"were found."
            )

            st.write(
                f"4. {target_counts.loc[False] / total * 100:.2f}% "
                "of passengers are Neutral or Dissatisfied, while "
                f"{target_counts.loc[True] / total * 100:.2f}% "
                "are Satisfied."
            )

            if "Online boarding" in satisfaction_correlation.index:

                online_corr = satisfaction_correlation[
                    "Online boarding"
                ]

                st.write(
                    "5. Online boarding correlation with satisfaction: "
                    f"{online_corr:.2f}."
                )

            if len(categorical_features) > 0:

                st.write(
                    "6. Categorical features help understand passenger "
                    "groups, customer types, travel types, and travel classes."
                )

            st.write(
                "7. Histograms help understand numerical feature "
                "distributions and possible skewness."
            )

            st.write(
                "8. Boxplots help identify potential outliers "
                "in numerical features."
            )

            st.write(
                "9. Correlation analysis helps understand relationships "
                "between numerical features and passenger satisfaction."
            )

            st.write(
                "10. Service rating comparison shows differences in "
                "average ratings between satisfied and neutral/dissatisfied "
                "passengers."
            )

            st.subheader("EDA Conclusion")

            st.write(
                "The exploratory data analysis helped us understand "
                "the dataset structure, data quality, numerical and "
                "categorical feature distributions, potential outliers, "
                "correlations, and service rating patterns. "
                "These findings provide a foundation for the "
                "preprocessing and Machine Learning stages."
            )

            st.divider()

            # DATASET PREVIEW

            st.subheader("11. Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

        else:
            st.error(
                "The dataset does not contain the satisfaction column."
            )

    else:
        st.warning(
            "Dataset file not found. Place train.csv inside "
            "the data/raw folder to enable Dataset Analysis."
        )


# ---------------- MODEL PERFORMANCE ----------------

with performance:

    st.header("Model Performance Comparison")

    baseline_path = BASE_DIR / "results" / "baseline_model_comparison.csv"
    tuned_path = BASE_DIR / "results" / "tuned_model_comparison.csv"
    if baseline_path.exists() and tuned_path.exists():
        st.subheader("Baseline vs Regularized / Tuned Models")
        baseline_df = load_data(str(baseline_path))
        tuned_df = load_data(str(tuned_path))
        compare_metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
        merged = baseline_df.merge(tuned_df, on="Model", suffixes=(" (Baseline)", " (Tuned)"))
        display_cols = ["Model"]
        for metric in compare_metrics:
            a, b = metric + " (Baseline)", metric + " (Tuned)"
            if a in merged.columns and b in merged.columns:
                display_cols.extend([a, b])
        st.dataframe(merged[display_cols].style.format({c: "{:.2%}" for c in display_cols if c != "Model"}), use_container_width=True)
        if "Training Accuracy" in tuned_df.columns and "Validation Accuracy" in tuned_df.columns:
            st.subheader("Training vs Validation Accuracy (Tuned Models)")
            gap_view = tuned_df.set_index("Model")[["Training Accuracy", "Validation Accuracy"]]
            st.bar_chart(gap_view)
            st.caption("A larger training-validation gap can indicate overfitting. A small gap alone does not prove absence of underfitting.")
        st.divider()

    results_path = BASE_DIR / "results" / "model_comparison.csv"

    if results_path.exists():

        results = load_data(str(results_path))

        required_columns = [
            "Model", "Accuracy", "Precision",
            "Recall", "F1 Score", "ROC-AUC"
        ]

        if all(column in results.columns for column in required_columns):

            st.subheader("Comparison of All Five Algorithms")

            st.dataframe(
                results.set_index("Model").style.format("{:.2f}%"),
                use_container_width=True
            )

            st.divider()

            st.subheader("Accuracy Comparison")

            accuracy_chart = results.set_index("Model")[["Accuracy"]]
            st.bar_chart(accuracy_chart)

            st.divider()

            st.subheader("Precision, Recall and F1-Score")

            metric_chart = results.set_index("Model")[
                ["Precision", "Recall", "F1 Score"]
            ]

            st.bar_chart(metric_chart)

        else:
            st.error(
                "Model comparison CSV is missing one or more required columns."
            )

    else:
        st.warning("Model comparison file not found.")

    st.divider()

    st.subheader("XGBoost Feature Importance")

    importance_path = BASE_DIR / "results" / "feature_importance.csv"

    if importance_path.exists():

        importance = load_data(str(importance_path))

        if "Feature" in importance.columns and "Importance" in importance.columns:

            importance = importance.sort_values(
                by="Importance",
                ascending=False
            )

            st.write("**Feature Importance Scores:**")

            st.dataframe(
                importance.reset_index(drop=True).style.format({
                    "Importance": "{:.4f}"
                }),
                use_container_width=True,
                hide_index=True
            )

            fig, ax = plt.subplots(figsize=(12, 9))

            plot_importance = importance.sort_values(
                by="Importance",
                ascending=True
            )

            ax.barh(
                plot_importance["Feature"],
                plot_importance["Importance"]
            )

            ax.set_title("XGBoost Feature Importance")
            ax.set_xlabel("Importance Score")
            ax.set_ylabel("Features")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "Feature importance indicates the model's relative contribution "
                "from each feature. It does not establish causation."
            )

        else:
            st.error(
                "Feature importance CSV must contain Feature and Importance columns."
            )

    else:
        st.warning("Feature importance file not found.")

    st.divider()

    st.subheader("Confusion Matrix - Baseline XGBoost")

    cm_path = BASE_DIR / "results" / "confusion_matrix.png"

    if cm_path.exists():
        img = Image.open(cm_path)
        img = img.resize((550, 550))

        st.image(
            img,
            caption="XGBoost Confusion Matrix",
            use_container_width=False
        )
    else:
        st.warning("Confusion Matrix file not found.")

    st.subheader("Classification Report")

    report_path = BASE_DIR / "results" / "classification_report.txt"

    if report_path.exists():
        report = report_path.read_text(encoding="utf-8")
        st.code(report)
    else:
        st.warning("Classification Report file not found.")


# ---------------- PREDICTION ----------------

with prediction_tab:

    st.header("Passenger Satisfaction Prediction")

    st.write(
        "Enter passenger details or select a sample passenger. Choose which trained model should make the prediction."
    )
    selected_model_name = st.selectbox("Select Machine Learning Model", list(MODEL_FILES.keys()), index=4)
    selected_model_path = MODEL_FILES[selected_model_name]
    if not selected_model_path.exists():
        st.info(f"{selected_model_name} pipeline is not available yet. Run the model-training and pipeline-saving cells in your Jupyter Notebook to create this pipeline.")

    base_example = {
        "gender": "Male",
        "customer_type": "Loyal Customer",
        "age": 30,
        "travel_type": "Business travel",
        "travel_class": "Business",
        "flight_distance": 1000,
        "wifi": 4,
        "departure_convenient": 4,
        "online_booking": 4,
        "gate_location": 3,
        "food": 4,
        "online_boarding": 4,
        "seat_comfort": 4,
        "entertainment": 4,
        "onboard_service": 4,
        "legroom": 4,
        "baggage": 4,
        "checkin": 4,
        "cleanliness": 4,
        "departure_delay": 0,
        "arrival_delay": 0
    }

    def make_example(**changes):
        return {**base_example, **changes}

    examples = {
        "High Satisfaction Profile 1": make_example(),

        "High Satisfaction Profile 2": make_example(
            gender="Female", age=25, wifi=5,
            online_boarding=5, seat_comfort=5,
            entertainment=5, food=5,
            flight_distance=1500
        ),

        "High Satisfaction Profile 3": make_example(
            age=42, wifi=5, online_boarding=5,
            cleanliness=5, onboard_service=5,
            arrival_delay=5
        ),

        "High Satisfaction Profile 4": make_example(
            gender="Female", age=35,
            wifi=4, online_boarding=5,
            seat_comfort=5, entertainment=5,
            flight_distance=2000
        ),

        "High Satisfaction Profile 5": make_example(
            age=50, wifi=5, online_booking=5,
            online_boarding=5, food=5,
            cleanliness=5
        ),

        "Low Satisfaction Profile 1": make_example(
            customer_type="disloyal Customer",
            travel_type="Personal Travel",
            travel_class="Eco",
            wifi=1, online_boarding=1,
            seat_comfort=1, entertainment=1,
            food=1, cleanliness=1
        ),

        "Low Satisfaction Profile 2": make_example(
            gender="Female", age=22,
            customer_type="disloyal Customer",
            travel_class="Eco Plus",
            wifi=0, online_boarding=1,
            seat_comfort=1, entertainment=1,
            departure_delay=120, arrival_delay=150
        ),

        "Low Satisfaction Profile 3": make_example(
            age=45, travel_type="Personal Travel",
            travel_class="Eco",
            wifi=1, online_booking=1,
            online_boarding=1, food=2,
            seat_comfort=1, entertainment=1,
            departure_delay=60
        ),

        "Low Satisfaction Profile 4": make_example(
            customer_type="disloyal Customer",
            travel_class="Eco",
            wifi=0, online_boarding=0,
            seat_comfort=1, entertainment=1,
            onboard_service=1, cleanliness=1
        ),

        "Low Satisfaction Profile 5": make_example(
            age=28, travel_type="Personal Travel",
            customer_type="disloyal Customer",
            wifi=1, online_booking=1,
            online_boarding=1, food=1,
            seat_comfort=2, entertainment=1,
            departure_delay=90, arrival_delay=100
        )
    }

    for key, value in base_example.items():
        st.session_state.setdefault(key, value)

    def load_example():
        selected = st.session_state["sample_choice"]

        if selected != "Custom Input":
            for key, value in examples[selected].items():
                st.session_state[key] = value

    st.selectbox(
        "Choose a Sample Passenger",
        ["Custom Input"] + list(examples.keys()),
        key="sample_choice",
        on_change=load_example
    )

    with st.form("passenger_form"):

        st.subheader("1. Passenger Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender", ["Male", "Female"], key="gender"
            )

        with col2:
            customer_type = st.selectbox(
                "Customer Type",
                ["Loyal Customer", "disloyal Customer"],
                key="customer_type"
            )

        with col3:
            age = st.number_input(
                "Age", 1, 100, key="age"
            )

        st.subheader("2. Travel Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            travel_type = st.selectbox(
                "Type of Travel",
                ["Business travel", "Personal Travel"],
                key="travel_type"
            )

        with col2:
            travel_class = st.selectbox(
                "Class",
                ["Business", "Eco", "Eco Plus"],
                key="travel_class"
            )

        with col3:
            flight_distance = st.number_input(
                "Flight Distance", min_value=0,
                key="flight_distance"
            )

        st.subheader("3. Service Ratings")

        col1, col2 = st.columns(2)

        with col1:
            wifi = st.slider("Inflight wifi service", 0, 5, key="wifi")
            departure_convenient = st.slider(
                "Departure/Arrival time convenient", 0, 5,
                key="departure_convenient"
            )
            online_booking = st.slider(
                "Ease of Online booking", 0, 5, key="online_booking"
            )
            gate_location = st.slider(
                "Gate location", 0, 5, key="gate_location"
            )
            food = st.slider("Food and drink", 0, 5, key="food")
            online_boarding = st.slider(
                "Online boarding", 0, 5, key="online_boarding"
            )
            seat_comfort = st.slider(
                "Seat comfort", 0, 5, key="seat_comfort"
            )
            entertainment = st.slider(
                "Inflight entertainment", 0, 5, key="entertainment"
            )

        with col2:
            onboard_service = st.slider(
                "On-board service", 0, 5, key="onboard_service"
            )
            legroom = st.slider(
                "Leg room service", 0, 5, key="legroom"
            )
            baggage = st.slider(
                "Baggage handling", 0, 5, key="baggage"
            )
            checkin = st.slider(
                "Checkin service", 0, 5, key="checkin"
            )
            cleanliness = st.slider(
                "Cleanliness", 0, 5, key="cleanliness"
            )

        st.subheader("4. Flight Delay Information")

        col1, col2 = st.columns(2)

        with col1:
            departure_delay = st.number_input(
                "Departure Delay (Minutes)",
                min_value=0, key="departure_delay"
            )

        with col2:
            arrival_delay = st.number_input(
                "Arrival Delay (Minutes)",
                min_value=0, key="arrival_delay"
            )

        submit = st.form_submit_button(
            "Predict Satisfaction",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame([{
            "Age": age,
            "Flight Distance": flight_distance,
            "Inflight wifi service": wifi,
            "Departure/Arrival time convenient": departure_convenient,
            "Ease of Online booking": online_booking,
            "Gate location": gate_location,
            "Food and drink": food,
            "Online boarding": online_boarding,
            "Seat comfort": seat_comfort,
            "Inflight entertainment": entertainment,
            "On-board service": onboard_service,
            "Leg room service": legroom,
            "Baggage handling": baggage,
            "Checkin service": checkin,
            "Cleanliness": cleanliness,
            "Departure Delay in Minutes": departure_delay,
            "Arrival Delay in Minutes": arrival_delay,
            "Gender": gender,
            "Customer Type": customer_type,
            "Type of Travel": travel_type,
            "Class": travel_class
        }])

        if not selected_model_path.exists():
            st.error("Selected model file is missing. Run the model-training and pipeline-saving cells in your Jupyter Notebook, or choose an available model.")
            st.stop()
        selected_model = load_model(str(selected_model_path))
        prediction = selected_model.predict(input_data)

        st.divider()
        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.success("Passenger is Satisfied!")
        else:
            st.warning("Passenger is Neutral or Dissatisfied.")

        if hasattr(selected_model, "predict_proba"):
            probabilities = selected_model.predict_proba(input_data)[0]
            classes = list(selected_model.classes_)

            satisfied_probability = probabilities[classes.index(1)]
            other_probability = probabilities[classes.index(0)]

            col1, col2 = st.columns(2)

            col1.metric(
                "Satisfied Probability",
                f"{satisfied_probability * 100:.2f}%"
            )

            col2.metric(
                "Neutral / Dissatisfied Probability",
                f"{other_probability * 100:.2f}%"
            )




# ---------------- UPLOAD NEW DATA / BULK PREDICTION ----------------

with upload_tab:
    st.header("Upload New Passenger Data")
    st.write(
        "Upload a CSV file containing passenger details. The selected trained model "
        "will predict satisfaction for every row and let you download the results."
    )
    st.info(
        "Required: the same 21 input columns used while training the model. "
        "The target column 'satisfaction' is optional and is not used as an input."
    )

    required_features = [
        "Age", "Flight Distance", "Inflight wifi service",
        "Departure/Arrival time convenient", "Ease of Online booking",
        "Gate location", "Food and drink", "Online boarding", "Seat comfort",
        "Inflight entertainment", "On-board service", "Leg room service",
        "Baggage handling", "Checkin service", "Cleanliness",
        "Departure Delay in Minutes", "Arrival Delay in Minutes", "Gender",
        "Customer Type", "Type of Travel", "Class"
    ]

    template = pd.DataFrame(columns=required_features)
    st.download_button(
        "Download CSV Template", template.to_csv(index=False).encode("utf-8"),
        file_name="airline_passenger_upload_template.csv", mime="text/csv",
        use_container_width=True
    )

    uploaded_file = st.file_uploader(
        "Choose passenger data (CSV)", type=["csv"], key="bulk_passenger_csv"
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            st.success(f"File loaded: {len(uploaded_df):,} rows and {len(uploaded_df.columns)} columns.")
            st.subheader("Uploaded data preview")
            st.dataframe(uploaded_df.head(10), use_container_width=True)

            missing_columns = [c for c in required_features if c not in uploaded_df.columns]
            if missing_columns:
                st.error("Required columns are missing: " + ", ".join(missing_columns))
                st.caption("Please use the template above and keep the column names unchanged.")
            elif uploaded_df.empty:
                st.warning("Uploaded CSV is empty. Please upload a file containing passenger rows.")
            else:
                upload_model_name = st.selectbox(
                    "Select model for bulk prediction", list(MODEL_FILES.keys()),
                    index=4, key="upload_model_choice"
                )
                upload_model_path = MODEL_FILES[upload_model_name]
                if st.button("Predict Uploaded Passengers", type="primary", use_container_width=True):
                    if not upload_model_path.exists():
                        st.error(
                            f"{upload_model_name} pipeline file was not found. "
                            "Save the trained pipeline from your Jupyter Notebook into the models folder."
                        )
                    else:
                        try:
                            bulk_model = load_model(str(upload_model_path))
                            prediction_input = uploaded_df[required_features].copy()
                            predictions = bulk_model.predict(prediction_input)
                            result_df = uploaded_df.copy()
                            result_df["Predicted Satisfaction"] = [
                                "Satisfied" if str(v).strip().lower() in {"1", "true", "satisfied", "yes"}
                                else "Neutral / Dissatisfied" for v in predictions
                            ]
                            if hasattr(bulk_model, "predict_proba"):
                                probabilities = bulk_model.predict_proba(prediction_input)
                                class_values = [str(v).strip().lower() for v in bulk_model.classes_]
                                positive_index = next(
                                    (i for i, v in enumerate(class_values) if v in {"1", "true", "satisfied", "yes"}),
                                    None
                                )
                                if positive_index is not None:
                                    result_df["Satisfied Probability (%)"] = (probabilities[:, positive_index] * 100).round(2)

                            st.success("Bulk prediction completed successfully.")
                            satisfied_count = int((result_df["Predicted Satisfaction"] == "Satisfied").sum())
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Rows processed", f"{len(result_df):,}")
                            m2.metric("Predicted satisfied", f"{satisfied_count:,}")
                            m3.metric("Other predictions", f"{len(result_df)-satisfied_count:,}")
                            st.subheader("Prediction results")
                            st.dataframe(result_df.head(100), use_container_width=True)
                            st.download_button(
                                "Download Prediction Results (CSV)",
                                result_df.to_csv(index=False).encode("utf-8"),
                                file_name="airline_satisfaction_predictions.csv",
                                mime="text/csv", use_container_width=True
                            )
                        except Exception as exc:
                            st.error(f"Prediction could not be completed: {exc}")
        except Exception as exc:
            st.error(f"Could not read this CSV file: {exc}")


# ---------------- ABOUT MODEL ----------------

with about:

    st.header("About This Project")

    st.write(
        "The objective of this project is to predict airline "
        "passenger satisfaction using Machine Learning."
    )

    st.subheader("Machine Learning Algorithms")

    st.write("""
    1. Gaussian Naive Bayes
    2. Decision Tree
    3. Logistic Regression
    4. Random Forest
    5. XGBoost
    """)

    st.subheader("Final Selected Model")
    st.success("XGBoost Classifier")

    st.subheader("Preprocessing Techniques")

    st.write("""
    - StandardScaler for numerical features
    - OneHotEncoder for categorical features
    - ColumnTransformer for combining preprocessing steps
    - Machine Learning Pipeline for prediction
    """)

    st.subheader("Project Information")

    st.write("Project: M.Tech Airline Passenger Satisfaction Prediction")
    st.write("Final Model: XGBoost")
    st.write("Number of Input Features: 21")
