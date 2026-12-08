"""Streamlit app: Customer Segmentation with K-Means on the Online Retail dataset.

Run with:
    pip install streamlit
    streamlit run classification.py
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

RANDOM_STATE = 42
DATA_PATH = "Online Retail.csv"

NON_PRODUCT = [
    "POST", "D", "C2", "DOT", "M", "BANK CHARGES", "S", "AMAZONFEE",
    "PADS", "B", "CRUK",
    "gift_0001_40", "gift_0001_50", "gift_0001_30",
    "gift_0001_20", "gift_0001_10",
]

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"
COLORS = ["#e76f51", "#2a9d8f", "#264653"]


# ---------------------------------------------------------------------------
# Cached pipeline
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_default_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


@st.cache_data(show_spinner=False)
def clean_data(df: pd.DataFrame):
    data = df.copy()
    start_rows = len(data)

    data = data.dropna(subset=["CustomerID"])
    data = data[~data["InvoiceNo"].astype(str).str.startswith("C")]
    data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)]
    data = data.drop_duplicates()
    data = data[~data["StockCode"].astype(str).isin(NON_PRODUCT)].copy()

    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], dayfirst=True)
    data["CustomerID"] = data["CustomerID"].astype(int)
    data["TotalPrice"] = data["Quantity"] * data["UnitPrice"]
    return data, start_rows


@st.cache_data(show_spinner=False)
def build_rfm(data: pd.DataFrame) -> pd.DataFrame:
    snapshot = data["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = data.groupby("CustomerID").agg({
        "InvoiceDate": lambda s: (snapshot - s.max()).days,
        "InvoiceNo": "nunique",
        "TotalPrice": "sum",
    })
    rfm.columns = ["Recency", "Frequency", "Monetary"]
    return rfm


@st.cache_data(show_spinner=False)
def scale_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    capped = rfm.copy()
    for col in capped.columns:
        lo = capped[col].quantile(0.01)
        hi = capped[col].quantile(0.99)
        capped[col] = capped[col].clip(lo, hi)
    logd = np.log1p(capped)
    scaler = StandardScaler()
    return pd.DataFrame(
        scaler.fit_transform(logd),
        index=logd.index,
        columns=logd.columns,
    )


@st.cache_data(show_spinner=False)
def elbow_data(rfm_scaled: pd.DataFrame):
    inertia, silhouette = [], []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(rfm_scaled)
        inertia.append(km.inertia_)
        if k >= 2:
            silhouette.append(silhouette_score(rfm_scaled, km.labels_))
    return inertia, silhouette


@st.cache_data(show_spinner=False)
def fit_clusters(rfm_scaled: pd.DataFrame, k: int):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(rfm_scaled)
    return km.labels_, km.cluster_centers_


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def label_segments(profile: pd.DataFrame) -> pd.Series:
    """Turn cluster numbers into readable business segment names."""
    cols = ["Recency", "Frequency", "Monetary"]
    z = profile[cols].copy()
    std = z.std().replace(0, 1)
    z = (z - z.mean()) / std

    names, used = [], {}
    for idx in profile.index:
        recent = -z.loc[idx, "Recency"]   # higher = more recent = better
        freq = z.loc[idx, "Frequency"]
        money = z.loc[idx, "Monetary"]

        if recent > 0 and freq > 0 and money > 0:
            base = "Champions"
        elif recent > 0 and money > 0:
            base = "Recent High Spenders"
        elif recent > 0:
            base = "New / Promising"
        elif money > 0:
            base = "At Risk (High Value)"
        else:
            base = "Hibernating (Lost)"

        if base in used:
            used[base] += 1
            name = f"{base} {used[base]}"
        else:
            used[base] = 1
            name = base
        names.append(name)
    return pd.Series(names, index=profile.index)


def chart_boxplots(rfm):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, color in zip(axes, rfm.columns, COLORS):
        sns.boxplot(y=rfm[col], color=color, ax=ax)
        ax.set_title(f"{col} Boxplot")
    fig.suptitle("RFM Outliers (before treatment)", fontsize=15, fontweight="bold", y=1.03)
    fig.tight_layout()
    return fig


def chart_elbow(inertia, silhouette, k):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    axes[0].plot(range(1, 11), inertia, marker="o", linewidth=2.5, color=COLORS[0])
    axes[0].axvline(k, linestyle="--", color="grey", alpha=0.7)
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(alpha=0.4)

    axes[1].plot(range(2, 11), silhouette, marker="s", linewidth=2.5, color=COLORS[1])
    axes[1].axvline(k, linestyle="--", color="grey", alpha=0.7)
    axes[1].set_title("Silhouette Score by k")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette score")
    axes[1].grid(alpha=0.4)

    fig.tight_layout()
    return fig


def chart_pca(rfm_scaled, labels, centers, k):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(rfm_scaled.to_numpy())
    centroid_pcs = pca.transform(centers)
    ev = pca.explained_variance_ratio_ * 100

    plot_df = pd.DataFrame(pcs, columns=["PC1", "PC2"], index=rfm_scaled.index)
    plot_df["Cluster"] = pd.Series(labels, index=rfm_scaled.index).astype(str)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="Cluster",
                    palette="Set2", alpha=0.6, s=35, ax=ax)
    ax.scatter(centroid_pcs[:, 0], centroid_pcs[:, 1], c="black", marker="X",
               s=250, edgecolor="white", linewidth=1.5, label="Centroids")
    ax.set_title("Customer Clusters in PCA Space")
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)")
    ax.legend(title="Cluster")
    fig.tight_layout()
    return fig


def chart_snake(rfm_scaled, labels):
    profile_scaled = rfm_scaled.copy()
    profile_scaled["Cluster"] = labels
    snake = profile_scaled.groupby("Cluster").mean()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cl in snake.index:
        ax.plot(snake.columns, snake.loc[cl], marker="o", linewidth=2.5,
                markersize=8, label=f"Cluster {cl}")
    ax.axhline(0, color="grey", linestyle="--", alpha=0.7)
    ax.set_title("Snake Plot - Standardised RFM Profile per Cluster")
    ax.set_xlabel("RFM Feature")
    ax.set_ylabel("Mean (standardised)")
    ax.legend(title="Cluster")
    fig.tight_layout()
    return fig


def chart_customer_count(profile):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=profile, x="Segment", y="Customers", palette="Set2",
                hue="Segment", legend=False, ax=ax)
    ax.set_title("Customers per Segment")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    ax.bar_label(ax.containers[0], fmt="%d", padding=3, fontsize=9)
    fig.tight_layout()
    return fig


def chart_revenue_share(profile):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pie(profile["Revenue_Share_%"], labels=profile["Segment"],
           autopct="%1.1f%%", startangle=140,
           colors=sns.color_palette("Set2", len(profile)),
           wedgeprops={"edgecolor": "white"})
    ax.set_title("Revenue Share per Segment")
    fig.tight_layout()
    return fig


def chart_radar(profile):
    radar = profile[["Recency", "Frequency", "Monetary"]].copy()
    radar["Recentness"] = radar["Recency"].max() - radar["Recency"]
    radar = radar[["Recentness", "Frequency", "Monetary"]]
    radar_norm = (radar - radar.min()) / (radar.max() - radar.min()).replace(0, 1)

    labels = list(radar_norm.columns)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    palette = sns.color_palette("Set2", len(radar_norm))
    for (idx, row), color in zip(radar_norm.iterrows(), palette):
        values = row.tolist() + [row.iloc[0]]
        ax.plot(angles, values, linewidth=2,
                label=profile.loc[idx, "Segment"], color=color)
        ax.fill(angles, values, alpha=0.12, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels([])
    ax.set_title("Radar Chart of Customer Segments", pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.1))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# App layout
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("Customer Segmentation with K-Means")
st.caption(
    "Online Retail dataset - RFM analysis and K-Means clustering. "
    "Upload a CSV or use the bundled Online Retail.csv."
)

st.sidebar.header("Settings")
uploaded = st.sidebar.file_uploader("Upload a transaction CSV", type=["csv"])
k = st.sidebar.slider("Number of clusters (k)", min_value=2, max_value=8, value=4)
st.sidebar.markdown(
    "**Pipeline:** clean data -> build RFM -> winsorise + log + scale -> "
    "K-Means -> name segments."
)

# --- Load data -------------------------------------------------------------
if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = pd.read_csv(uploaded, encoding="latin1")
    raw.columns = [c.strip() for c in raw.columns]
    source = uploaded.name
else:
    try:
        with st.spinner("Loading Online Retail.csv ..."):
            raw = load_default_data(DATA_PATH)
        source = DATA_PATH
    except FileNotFoundError:
        st.error(
            f"Could not find '{DATA_PATH}'. Place it next to this file or upload a CSV "
            "from the sidebar."
        )
        st.stop()

with st.spinner("Cleaning data and building RFM features ..."):
    data, start_rows = clean_data(raw)
    rfm = build_rfm(data)
    rfm_scaled = scale_rfm(rfm)

if len(rfm) < k:
    st.error("Not enough customers for the chosen number of clusters.")
    st.stop()

with st.spinner(f"Running K-Means with k={k} ..."):
    labels, centers = fit_clusters(rfm_scaled, k)

rfm = rfm.copy()
rfm["Cluster"] = labels
profile = rfm.groupby("Cluster").agg(
    Recency=("Recency", "mean"),
    Frequency=("Frequency", "mean"),
    Monetary=("Monetary", "mean"),
    Customers=("Recency", "size"),
    Revenue=("Monetary", "sum"),
)
profile["Revenue_Share_%"] = 100 * profile["Revenue"] / profile["Revenue"].sum()
profile["Segment"] = label_segments(profile)
rfm["Segment"] = rfm["Cluster"].map(profile["Segment"])
profile = profile.sort_values("Revenue", ascending=False)

# --- Metrics ---------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(rfm):,}")
c2.metric("Invoices", f"{data['InvoiceNo'].nunique():,}")
c3.metric("Total revenue", f"GBP {data['TotalPrice'].sum():,.0f}")
c4.metric("Date range", f"{data['InvoiceDate'].min():%b %Y} - {data['InvoiceDate'].max():%b %Y}")

st.caption(
    f"Loaded **{source}**: {start_rows:,} raw rows -> {len(data):,} clean rows "
    f"({start_rows - len(data):,} removed)."
)

tabs = st.tabs(["Overview", "Clusters", "Segments", "Data"])

# --- Overview --------------------------------------------------------------
with tabs[0]:
    st.subheader("How the customers are distributed")
    left, right = st.columns(2)
    with left:
        st.pyplot(chart_customer_count(profile))
    with right:
        st.pyplot(chart_revenue_share(profile))

    st.subheader("Segment profile (radar)")
    st.pyplot(chart_radar(profile))

    st.subheader("Segment summary")
    summary = rfm.groupby("Segment").agg(
        Customers=("Recency", "size"),
        Avg_Recency_Days=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum"),
    )
    summary["Revenue_Share_%"] = 100 * summary["Total_Revenue"] / summary["Total_Revenue"].sum()
    summary = summary.sort_values("Total_Revenue", ascending=False).round(2)
    st.dataframe(summary, width="stretch")

# --- Clusters --------------------------------------------------------------
with tabs[1]:
    st.subheader("Choosing the number of clusters")
    with st.spinner("Computing elbow and silhouette scores ..."):
        inertia, silhouette = elbow_data(rfm_scaled)
    st.pyplot(chart_elbow(inertia, silhouette, k))

    st.subheader(f"K-Means result (k = {k})")
    left, right = st.columns(2)
    with left:
        st.pyplot(chart_pca(rfm_scaled, labels, centers, k))
    with right:
        st.pyplot(chart_snake(rfm_scaled, labels))

# --- Segments --------------------------------------------------------------
with tabs[2]:
    st.subheader("What each segment looks like")
    display = profile[["Segment", "Customers", "Recency", "Frequency",
                       "Monetary", "Revenue_Share_%"]].copy()
    display.columns = ["Segment", "Customers", "Avg Recency (days)",
                       "Avg Frequency", "Avg Monetary (GBP)", "Revenue Share (%)"]
    st.dataframe(display.round(2), width="stretch")

    st.subheader("Business reading")
    for seg in profile["Segment"]:
        row = profile[profile["Segment"] == seg].iloc[0]
        st.markdown(
            f"- **{seg}** - {int(row['Customers'])} customers, "
            f"avg {row['Recency']:.0f} days since last purchase, "
            f"avg {row['Frequency']:.1f} orders, "
            f"avg GBP {row['Monetary']:,.0f} spend, "
            f"{row['Revenue_Share_%']:.1f}% of revenue."
        )

    csv_bytes = rfm[["Recency", "Frequency", "Monetary", "Cluster", "Segment"]] \
        .sort_values("Monetary", ascending=False).to_csv().encode("utf-8")
    st.download_button("Download segmented customers (CSV)", csv_bytes,
                       file_name="customer_segments.csv", mime="text/csv")

# --- Data ------------------------------------------------------------------
with tabs[3]:
    st.subheader("RFM features")
    st.pyplot(chart_boxplots(rfm[["Recency", "Frequency", "Monetary"]]))

    st.subheader("Cleaned transactions (first 100 rows)")
    st.dataframe(data.head(100), width="stretch")

    st.subheader("RFM table (first 100 customers)")
    st.dataframe(rfm.head(100), width="stretch")
