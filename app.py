import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score, silhouette_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="𝓒𝓵𝓾𝓼𝓽𝓮𝓻𝓪", layout="wide")
sns.set_theme(style="whitegrid")

# ---------- LOAD + PREPROCESS DATA ----------
NUMERIC_COLS = [
    "customer_age", "quantity", "gross_sales", "discount_amount", "tax_amount",
    "shipping_cost", "net_sales", "product_cost", "profit",
    "profit_margin_percentage", "customer_lifetime_value",
    "customer_order_count", "customer_rating", "delivery_days",
    "estimated_delivery_days", "customer_acquisition_cost",
    "loyalty_points_earned", "loyalty_points_redeemed",
]

CATEGORY_COLS = [
    "customer_segment", "customer_type", "region", "sales_channel",
    "payment_method", "shipping_method", "warehouse", "marketing_channel",
    "delivery_status", "order_status", "gender", "review_sentiment"
]


@st.cache_data
def load_data():
    df = pd.read_csv("ecommerce_sales_customer_analytics_150k.csv")
    customers = pd.read_csv("customer_master.csv")[
        ["customer_id", "customer_acquisition_cost"]
    ]

    # Avoid duplicate acquisition-cost column if it already exists
    if "customer_acquisition_cost" in df.columns:
        df = df.drop(columns=["customer_acquisition_cost"])

    df = df.merge(customers, on="customer_id", how="left")

    df["order_date"] = pd.to_datetime(df["order_date"])
    df["order_month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()
    df["order_hour"] = pd.to_datetime(
        df["order_time"], format="%H:%M:%S"
    ).dt.hour

    df["return_reason"] = df["return_reason"].fillna("Not Returned")
    df["coupon_code"] = df["coupon_code"].fillna("No Coupon")
    df["campaign_name"] = df["campaign_name"].fillna("No Campaign")

    df["is_returned"] = (df["order_status"] == "Returned").astype(int)
    df["is_cancelled"] = (df["order_status"] == "Cancelled").astype(int)
    df["is_delayed"] = (df["delivery_status"] == "Delayed").astype(int)

    return df


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ---------- PAGE 1: DASHBOARD + EDA ----------
def page_dashboard(df):
    st.title("Sales & Customer Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", f"{len(df):,}")
    c2.metric("Total Revenue", f"${df['net_sales'].sum():,.0f}")
    c3.metric("Total Profit", f"${df['profit'].sum():,.0f}")
    c4.metric("Avg Rating", f"{df['customer_rating'].mean():.2f}")

    st.subheader("Monthly Trend")
    metric = st.radio(
        "Metric", ["net_sales", "profit"], horizontal=True
    )

    monthly = df.groupby("order_month")[metric].sum()

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(monthly.index, monthly.values, marker="o")
    ax.set_ylabel(metric)
    show_fig(fig)

    st.subheader("Net Sales / Profit by Category")

    left, right = st.columns(2)

    group_col = left.selectbox(
        "Group by", CATEGORY_COLS[:8]
    )

    value_col = right.selectbox(
        "Value",
        ["net_sales", "profit", "delivery_days", "customer_rating"]
    )

    summary = (
        df.groupby(group_col)[value_col]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))
    sns.barplot(x=summary.index, y=summary.values, ax=ax)
    ax.set_ylabel(f"mean {value_col}")
    plt.xticks(rotation=30, ha="right")
    show_fig(fig)

    st.subheader("Distributions")

    dist_col = st.selectbox(
        "Column",
        [
            "customer_rating",
            "delivery_days",
            "delivery_status",
            "return_reason",
            "review_sentiment"
        ]
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))

    if df[dist_col].dtype == object:
        sns.countplot(data=df, x=dist_col, ax=ax)
        plt.xticks(rotation=30, ha="right")
    else:
        sns.histplot(df[dist_col].dropna(), bins=30, ax=ax)

    show_fig(fig)

    with st.expander("Preview Raw Data"):
        st.dataframe(df.head(100))


# ---------- PAGE 2: STATISTICAL ANALYSIS ----------
def page_statistics(df):
    st.title("Sales & Profit Analysis")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Mean / Median / Mode",
        "Variance & Std Dev",
        "Covariance & Correlation",
        "Z-Test"
    ])

    with tab1:
        desc = pd.DataFrame({
            "mean": df[NUMERIC_COLS].mean(),
            "median": df[NUMERIC_COLS].median(),
            "mode": df[NUMERIC_COLS].mode().iloc[0],
        })

        st.dataframe(desc.round(2))

        st.subheader("Mode of Categorical Columns")

        modes = {
            c: df[c].mode().iloc[0]
            for c in CATEGORY_COLS
        }

        st.table(
            pd.DataFrame(
                modes.items(),
                columns=["column", "most frequent value"]
            )
        )

    with tab2:
        var_df = pd.DataFrame({
            "variance": df[NUMERIC_COLS].var(),
            "std_dev": df[NUMERIC_COLS].std()
        })

        st.dataframe(var_df.round(2))

        st.subheader("Std Dev Across Groups")

        g = st.selectbox(
            "Group by",
            [
                "customer_segment",
                "customer_type",
                "region",
                "sales_channel",
                "marketing_channel",
                "shipping_method"
            ]
        )

        v = st.selectbox(
            "Variable",
            [
                "net_sales",
                "profit",
                "delivery_days",
                "customer_rating"
            ]
        )

        st.dataframe(
            df.groupby(g)[v]
            .agg(["mean", "var", "std"])
            .round(2)
        )

    with tab3:
        cols = st.multiselect(
            "Columns",
            NUMERIC_COLS,
            default=[
                "net_sales",
                "profit",
                "discount_amount",
                "quantity",
                "customer_lifetime_value",
                "customer_order_count",
                "delivery_days",
                "customer_rating"
            ]
        )

        if len(cols) >= 2:
            st.write("**Covariance Matrix**")
            st.dataframe(df[cols].cov().round(2))

            st.write("**Correlation Heatmap**")

            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                df[cols].corr(),
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                ax=ax
            )
            show_fig(fig)

    with tab4:
        st.write(
            "Compare the mean of a numeric column between two groups."
        )

        c1, c2, c3 = st.columns(3)

        group_col = c1.selectbox(
            "Group column",
            [
                "order_status",
                "sales_channel",
                "customer_type",
                "customer_segment",
                "shipping_method"
            ]
        )

        value_col = c2.selectbox(
            "Value column",
            [
                "net_sales",
                "profit",
                "customer_rating",
                "delivery_days",
                "customer_lifetime_value"
            ]
        )

        options = sorted(
            df[group_col].dropna().unique()
        )

        a = c3.selectbox(
            "Group A",
            options,
            index=0
        )

        b = c3.selectbox(
            "Group B",
            options,
            index=min(1, len(options) - 1)
        )

        x = df.loc[
            df[group_col] == a, value_col
        ].dropna()

        y = df.loc[
            df[group_col] == b, value_col
        ].dropna()

        z = (
            (x.mean() - y.mean()) /
            np.sqrt(
                x.var() / len(x) +
                y.var() / len(y)
            )
        )

        p = 2 * (1 - stats.norm.cdf(abs(z)))

        st.write(
            f"H0: mean {value_col} of **{a}** = "
            f"mean of **{b}**"
        )

        st.write(
            f"Mean A = {x.mean():.2f} | "
            f"Mean B = {y.mean():.2f}"
        )

        st.write(
            f"Z = {z:.3f} | p-value = {p:.4f}"
        )

        if p < 0.05:
            st.success(
                "Reject H0: the means are significantly different "
                "(α = 0.05)."
            )
        else:
            st.info(
                "Fail to reject H0: no significant difference "
                "(α = 0.05)."
            )


# ---------- PAGE 3: REGRESSION + PREDICTION ----------
def page_regression(df):
    st.title("Revenue Forecasting")

    tab1, tab2 = st.tabs([
        "Linear Regression",
        "Logistic Regression"
    ])

    # ---------- LINEAR REGRESSION ----------
    with tab1:
        st.subheader("Linear Regression")

        target = st.selectbox(
            "Target (Y)",
            [
                "net_sales",
                "profit",
                "customer_lifetime_value"
            ]
        )

        default_x = {
            "net_sales": [
                "quantity",
                "gross_sales",
                "discount_amount"
            ],
            "profit": [
                "net_sales",
                "product_cost",
                "shipping_cost"
            ],
            "customer_lifetime_value": [
                "customer_order_count",
                "net_sales",
                "customer_age"
            ]
        }[target]

        feature_text = st.text_area(
            "Enter Linear Regression Features (X)",
            value=", ".join(default_x),
            height=100,
            key="linear_feature_text",
            help="Enter numeric column names separated by commas."
        )

        features = [
            f.strip()
            for f in feature_text.split(",")
            if f.strip()
        ]

        invalid_features = [
            f for f in features
            if f not in NUMERIC_COLS or f == target
        ]

        if invalid_features:
            st.warning(
                "Invalid feature(s): " +
                ", ".join(invalid_features)
            )

        if st.button(
            "▶ Run Linear Regression",
            type="primary",
            key="run_linear"
        ):

            if not features:
                st.error("Please enter at least one feature.")
            elif invalid_features:
                st.error("Remove the invalid features first.")
            else:
                data = df[
                    features + [target]
                ].dropna()

                X_train, X_test, y_train, y_test = train_test_split(
                    data[features],
                    data[target],
                    test_size=0.2,
                    random_state=42
                )

                model = LinearRegression().fit(
                    X_train,
                    y_train
                )

                pred = model.predict(X_test)

                r2 = r2_score(y_test, pred)
                n = len(y_test)
                k = len(features)

                adj_r2 = (
                    1 - (1 - r2) *
                    (n - 1) /
                    (n - k - 1)
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("R²", f"{r2:.3f}")
                c2.metric("Adjusted R²", f"{adj_r2:.3f}")
                c3.metric(
                    "MAE",
                    f"{mean_absolute_error(y_test, pred):.2f}"
                )
                c4.metric(
                    "RMSE",
                    f"{np.sqrt(mean_squared_error(y_test, pred)):.2f}"
                )

                st.subheader("Coefficients")

                st.dataframe(
                    pd.DataFrame({
                        "feature": features,
                        "coefficient": model.coef_
                    }).round(4)
                )

                fig, ax = plt.subplots(figsize=(6, 5))
                ax.scatter(
                    y_test,
                    pred,
                    alpha=0.3,
                    s=8
                )

                lims = [
                    y_test.min(),
                    y_test.max()
                ]

                ax.plot(
                    lims,
                    lims,
                    color="red"
                )

                ax.set_xlabel("Actual")
                ax.set_ylabel("Predicted")
                ax.set_title("Actual vs Predicted")

                show_fig(fig)

    # ---------- LOGISTIC REGRESSION ----------
    with tab2:
        st.subheader("🔐 Logistic Regression")

        st.write(
            "Use the text area below to enter the features "
            "for predicting returns, cancellations or delays."
        )

        target_name = st.selectbox(
            "Prediction Target",
            [
                "is_returned",
                "is_cancelled",
                "is_delayed"
            ],
            key="log_target"
        )

        default_features = [
            "customer_age",
            "quantity",
            "discount_amount",
            "net_sales"
        ]

        feature_text = st.text_area(
            "Enter Logistic Regression Features (X)",
            value=", ".join(default_features),
            height=110,
            key="logistic_feature_text",
            help="Example: customer_age, quantity, net_sales"
        )

        feats = [
            f.strip()
            for f in feature_text.split(",")
            if f.strip()
        ]

        allowed_logistic_features = [
            "customer_age",
            "quantity",
            "discount_amount",
            "shipping_cost",
            "net_sales",
            "customer_order_count",
            "customer_lifetime_value",
            "loyalty_points_earned"
        ]

        invalid_features = [
            f for f in feats
            if f not in allowed_logistic_features
        ]

        if invalid_features:
            st.warning(
                "Invalid Logistic Regression feature(s): " +
                ", ".join(invalid_features)
            )

        if st.button(
            "▶ Run Logistic Regression",
            type="primary",
            key="run_logistic"
        ):

            if not feats:
                st.error("Please enter at least one feature.")

            elif invalid_features:
                st.error(
                    "Please remove the invalid features."
                )

            else:
                data = df[
                    feats + [target_name]
                ].dropna()

                if target_name == "is_delayed":
                    data = df.loc[
                        df["delivery_status"] != "Cancelled",
                        feats + [target_name]
                    ].dropna()

                if data[target_name].nunique() < 2:
                    st.error(
                        "The target must contain both 0 and 1 classes."
                    )
                else:
                    X_train, X_test, y_train, y_test = train_test_split(
                        data[feats],
                        data[target_name],
                        test_size=0.2,
                        random_state=42,
                        stratify=data[target_name]
                    )

                    scaler = StandardScaler().fit(X_train)

                    clf = LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced"
                    )

                    clf.fit(
                        scaler.transform(X_train),
                        y_train
                    )

                    pred = clf.predict(
                        scaler.transform(X_test)
                    )

                    accuracy = accuracy_score(
                        y_test,
                        pred
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Accuracy",
                        f"{accuracy:.3f}"
                    )

                    c2.metric(
                        "Test Samples",
                        f"{len(y_test):,}"
                    )

                    c3.metric(
                        "Features",
                        str(len(feats))
                    )

                    st.subheader("Confusion Matrix")

                    cm = pd.DataFrame(
                        confusion_matrix(
                            y_test,
                            pred
                        ),
                        index=[
                            "Actual 0",
                            "Actual 1"
                        ],
                        columns=[
                            "Pred 0",
                            "Pred 1"
                        ]
                    )

                    st.table(cm)

                    st.subheader("Feature Coefficients")

                    coef_df = pd.DataFrame({
                        "feature": feats,
                        "coefficient": clf.coef_[0]
                    })

                    st.dataframe(
                        coef_df.round(4)
                    )

                    st.subheader(
                        "Enter Values for Prediction"
                    )

                    inputs = {}

                    input_cols = st.columns(
                        min(len(feats), 4)
                    )

                    for i, f in enumerate(feats):
                        col = input_cols[
                            i % len(input_cols)
                        ]

                        inputs[f] = col.number_input(
                            f,
                            value=float(
                                round(
                                    data[f].median(),
                                    2
                                )
                            ),
                            key="input_" + f
                        )

                    if st.button(
                        "🔮 Predict Probability",
                        key="predict_probability"
                    ):

                        row = scaler.transform(
                            pd.DataFrame([inputs])
                        )

                        prob = clf.predict_proba(
                            row
                        )[0, 1]

                        st.success(
                            f"Probability of {target_name}: "
                            f"{prob:.1%}"
                        )


# ---------- PAGE 4: CLUSTERING + PCA ----------
def page_clustering(df):
    st.title("Customer Segmentation")

    customers = df.groupby("customer_id").agg(
        customer_age=("customer_age", "first"),
        customer_order_count=("customer_order_count", "max"),
        customer_lifetime_value=("customer_lifetime_value", "max"),
        net_sales=("net_sales", "sum"),
        profit=("profit", "sum"),
        customer_rating=("customer_rating", "mean"),
        loyalty_points_earned=("loyalty_points_earned", "sum"),
        loyalty_points_redeemed=("loyalty_points_redeemed", "sum"),
        customer_acquisition_cost=("customer_acquisition_cost", "first"),
    ).dropna()

    available_features = list(customers.columns)

    st.subheader("Customer Clustering Features")

    cluster_feature_text = st.text_area(
        "Enter features for K-Means",
        value=", ".join(available_features),
        height=120,
        help="Enter customer-level numeric features separated by commas."
    )

    features = [
        f.strip()
        for f in cluster_feature_text.split(",")
        if f.strip()
    ]

    invalid_features = [
        f for f in features
        if f not in available_features
    ]

    if invalid_features:
        st.warning(
            "Invalid clustering feature(s): " +
            ", ".join(invalid_features)
        )

    k = st.slider(
        "Number of Clusters (K)",
        2,
        8,
        4
    )

    if st.button(
        "▶ Run K-Means Clustering",
        type="primary",
        key="run_clustering"
    ):

        if not features:
            st.error(
                "Please enter at least one clustering feature."
            )
            return

        if invalid_features:
            st.error(
                "Please remove the invalid clustering features."
            )
            return

        X = StandardScaler().fit_transform(
            customers[features]
        )

        km = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )

        labels = km.fit_predict(X)

        customers_result = customers.copy()
        customers_result["cluster"] = labels

        # Silhouette score
        sample_size = min(5000, len(X))

        sample_indices = np.random.RandomState(0).choice(
            len(X),
            sample_size,
            replace=False
        )

        sil = silhouette_score(
            X[sample_indices],
            labels[sample_indices]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Number of Clusters",
            str(k)
        )

        c2.metric(
            "Silhouette Score",
            f"{sil:.4f}"
        )

        c3.metric(
            "Customers",
            f"{len(customers_result):,}"
        )

        st.subheader("Cluster Profile")

        profile = (
            customers_result
            .groupby("cluster")[features]
            .mean()
            .round(2)
        )

        profile["customers"] = (
            customers_result
            .groupby("cluster")
            .size()
        )

        st.dataframe(profile)

        # PCA
        st.subheader("PCA Visualization")

        pca = PCA(n_components=2)

        pcs = pca.fit_transform(X)

        explained = pca.explained_variance_ratio_

        st.write(
            f"PC1 explains {explained[0]:.1%} of variance | "
            f"PC2 explains {explained[1]:.1%} of variance"
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        scatter = ax.scatter(
            pcs[:, 0],
            pcs[:, 1],
            c=labels,
            cmap="tab10",
            s=8,
            alpha=0.6
        )

        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("Customer Clusters using PCA")

        ax.legend(
            *scatter.legend_elements(),
            title="Cluster"
        )

        show_fig(fig)


# ---------- MAIN ----------
def main():

    try:
        df = load_data()

    except FileNotFoundError:
        st.error(
            "CSV files not found. Put the dataset files "
            "in the same folder as app.py."
        )
        return

    st.sidebar.title("🛒 𝓒𝓵𝓾𝓼𝓽𝓮𝓻𝓪")

    page = st.sidebar.radio(
        "Go to",
        [
            "Sales & Customer Overview",
            "Sales & Profit Analysis",
            "Revenue Forecasting",
            "Customer Segmentation"
        ]
    )

    st.sidebar.caption(
        f"{len(df):,} orders loaded"
    )

    if page == "Sales & Customer Overview":
        page_dashboard(df)

    elif page == "Sales & Profit Analysis":
        page_statistics(df)

    elif page == "Revenue Forecasting":
        page_regression(df)

    else:
        page_clustering(df)

main()