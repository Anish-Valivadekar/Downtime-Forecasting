# ============================================================
# TRACKSYS DOWNTIME FORECASTING DASHBOARD
# Filters: SiteId = VDR AND Category = BREAKDOWN
# Models: Prophet, Ridge, Equal-weight Ensemble
# ============================================================

import io
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from prophet import Prophet
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TrackSys | Downtime Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #F5F8FC 0%, #EEF3F9 100%);
    }

    [data-testid="stHeader"] {
        background: rgba(245,248,252,0.88);
    }

    /* SIDEBAR BACKGROUND */

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10243A 0%, #173B5E 100%);
    }

    [data-testid="stSidebar"] {
        color: #F4F7FB;
    }

    /* GENERAL SIDEBAR TEXT */

    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #F4F7FB !important;
    }

    /* --------------------------------------------------------
       UPLOAD DATA SECTION
       BLACK TEXT ON LIGHT BACKGROUND
    -------------------------------------------------------- */

    .sidebar-light-title {
        background: #FFFFFF;
        color: #000000 !important;
        padding: 9px 12px;
        border-radius: 8px;
        font-size: 1rem;
        font-weight: 750;
        margin: 8px 0 12px 0;
    }

    /* Upload instructions and uploader text */

    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: #FFFFFF;
        border-radius: 10px;
        padding: 8px;
        color: #000000 !important;
    }

    [data-testid="stSidebar"] [data-testid="stFileUploader"] * {
        color: #000000 !important;
    }

    [data-testid="stSidebar"] [data-testid="stFileUploader"] button {
        color: #FFFFFF !important;
    }

    /* --------------------------------------------------------
       APPLIED DATA FILTERS
       BLACK TEXT ON LIGHT BACKGROUND
    -------------------------------------------------------- */

    .sidebar-filter-title {
        background: #FFFFFF;
        color: #000000 !important;
        padding: 9px 12px;
        border-radius: 8px;
        font-size: 1rem;
        font-weight: 750;
        margin: 8px 0 12px 0;
    }

    .filter-pill {
        display: inline-block;
        background: #DDF4EF;
        color: #000000 !important;
        border: 1px solid #B9E6DB;
        padding: .32rem .7rem;
        border-radius: 999px;
        font-size: .82rem;
        font-weight: 700;
        margin-right: .35rem;
        margin-bottom: .3rem;
    }

    .sidebar-filter-caption {
        color: #FFFFFF !important;
        font-size: .82rem;
    }

    /* SELECT BOX */

    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #172B4D !important;
    }

    [data-testid="stSidebar"] input {
        color: #172B4D !important;
    }

    /* HERO SECTION */

    .hero {
        padding: 1.45rem 1.7rem;
        border-radius: 18px;
        color: white;
        background: linear-gradient(
            115deg,
            #102A43 0%,
            #176B87 55%,
            #258C9B 100%
        );
        box-shadow: 0 10px 28px rgba(16,42,67,0.16);
        margin-bottom: 1.2rem;
    }

    .hero h1 {
        color: white !important;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }

    .hero p {
        color: #DCEAF2 !important;
        margin: .35rem 0 0 0;
        font-size: .96rem;
    }

    /* SECTION TITLE */

    .section-title {
        color: #173B5E;
        font-weight: 750;
        font-size: 1.22rem;
        margin: .4rem 0 .8rem 0;
    }

    /* FILTER BADGES */

    .filter-pill {
        display: inline-block;
        background: #DDF4EF;
        color: #000000 !important;
        border: 1px solid #B9E6DB;
        padding: .32rem .7rem;
        border-radius: 999px;
        font-size: .82rem;
        font-weight: 700;
        margin-right: .35rem;
    }

    /* METRIC CARDS */

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E2EAF2;
        padding: 14px 16px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(20,50,80,.05);
    }

    div[data-testid="stMetricLabel"] {
        color: #587087;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #153B59;
        font-weight: 800;
    }

    /* DATAFRAME */

    div[data-testid="stDataFrame"] {
        border: 1px solid #E2EAF2;
        border-radius: 12px;
        overflow: hidden;
    }

    /* INFORMATION NOTE */

    .note {
        background: #EAF3FA;
        border-left: 4px solid #2786A5;
        padding: .8rem 1rem;
        border-radius: 8px;
        color: #23445F;
        font-size: .9rem;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DASHBOARD HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>TrackSys Downtime Intelligence</h1>
        <p>
            Breakdown analytics · Equipment location ·
            Weekly downtime forecasting
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. CONFIGURATION
# ============================================================

DATE_COL = "HTPStartDate"
DURATION_COL = "HTPDurationMin"
SITE_COL = "SiteId"
CATEGORY_COL = "Category"
SUBCATEGORY_COL = "Sub_Category"

TARGET_SITE = "VDR"
TARGET_CATEGORY = "BREAKDOWN"

DEFAULT_TEST_WEEKS = 8
DEFAULT_FUTURE_WEEKS = 8
MINIMUM_TRAINING_WEEKS = 12

MODEL_NAMES = ["Prophet", "Ridge", "Ensemble"]

CHART_COLORS = {
    "actual": "#173B5E",
    "prophet": "#168AAD",
    "ridge": "#E09F3E",
    "ensemble": "#6C63A8",
    "test": "#2A9D8F",
}


# ============================================================
# 5. TEXT PROCESSING
# ============================================================

def clean_text(value):

    if pd.isna(value):
        return "UNKNOWN"

    value = str(value).upper().strip()
    value = re.sub(r"[–—−]", "-", value)
    value = re.sub(r"\s+", " ", value)

    return value if value else "UNKNOWN"


def extract_location(subcategory):

    text = clean_text(subcategory)

    if text == "UNKNOWN":
        return "UNKNOWN"

    parts = re.split(r"\s+-\s+", text, maxsplit=1)

    return parts[0].strip()


# ============================================================
# 6. LOAD EXCEL AND APPLY REQUIRED FILTERS
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(file_bytes):

    raw = pd.read_excel(io.BytesIO(file_bytes))

    raw.columns = raw.columns.astype(str).str.strip()

    required_columns = [
        DATE_COL,
        DURATION_COL,
        SITE_COL,
        CATEGORY_COL,
        SUBCATEGORY_COL,
    ]

    missing = [
        c for c in required_columns
        if c not in raw.columns
    ]

    if missing:
        raise ValueError(
            "Missing required Excel columns: "
            + ", ".join(missing)
        )

    original_records = len(raw)

    raw[DATE_COL] = pd.to_datetime(
        raw[DATE_COL],
        errors="coerce"
    )

    raw[DURATION_COL] = pd.to_numeric(
        raw[DURATION_COL],
        errors="coerce"
    )

    source_latest_date = raw[DATE_COL].max()

    if pd.isna(source_latest_date):
        raise ValueError(
            f"No valid dates were found in column '{DATE_COL}'."
        )

    raw[SITE_COL] = raw[SITE_COL].apply(clean_text)
    raw[CATEGORY_COL] = raw[CATEGORY_COL].apply(clean_text)
    raw[SUBCATEGORY_COL] = raw[SUBCATEGORY_COL].apply(clean_text)

    # FILTER 1: SITE ID = VDR

    site_data = raw[
        raw[SITE_COL] == TARGET_SITE
    ].copy()

    # FILTER 2: CATEGORY = BREAKDOWN

    filtered = site_data[
        site_data[CATEGORY_COL] == TARGET_CATEGORY
    ].copy()

    site_records = len(site_data)
    category_records = len(filtered)

    # DATA VALIDATION

    filtered = filtered[
        filtered[DATE_COL].notna()
        & filtered[DURATION_COL].notna()
        & (filtered[DURATION_COL] >= 0)
    ].copy()

    if filtered.empty:
        raise ValueError(
            "No valid records remain after filtering "
            "SiteId = VDR and Category = BREAKDOWN."
        )

    # Extract equipment location

    filtered["Location"] = (
        filtered[SUBCATEGORY_COL].apply(extract_location)
    )

    # Calculate weekly starting date

    filtered["WeekStart"] = (
        filtered[DATE_COL].dt.normalize()
        - pd.to_timedelta(
            filtered[DATE_COL].dt.weekday,
            unit="D"
        )
    )

    return (
        filtered,
        original_records,
        site_records,
        category_records,
        source_latest_date,
    )


# ============================================================
# 7. WEEKLY DOWNTIME SERIES
# ============================================================

def get_last_complete_week(source_latest_date):

    latest_day = pd.Timestamp(
        source_latest_date
    ).normalize()

    monday = (
        latest_day
        - pd.Timedelta(days=latest_day.weekday())
    )

    if latest_day.weekday() == 6:
        return monday

    return monday - pd.Timedelta(days=7)


def create_weekly_series(data, last_complete_week):

    weekly = (
        data.groupby("WeekStart")[DURATION_COL]
        .sum()
        .sort_index()
    )

    first_week = weekly.index.min()

    if pd.isna(first_week):
        raise ValueError(
            "Could not determine the first breakdown week."
        )

    all_weeks = pd.date_range(
        start=first_week,
        end=last_complete_week,
        freq="W-MON",
    )

    if len(all_weeks) == 0:
        raise ValueError(
            "No completed weeks are available."
        )

    weekly = weekly.reindex(
        all_weeks,
        fill_value=0.0
    )

    weekly.index.name = "WeekStart"

    return weekly.astype(float)


# ============================================================
# 8. RIDGE REGRESSION
# ============================================================

def create_ridge_features(values):

    return [
        values[-1],
        values[-2],
        values[-3],
        values[-4],
        float(np.mean(values[-4:])),
        float(np.mean(values[-8:])),
        float(np.std(values[-4:])),
    ]


def ridge_forecast(history, future_dates):

    values = history.astype(float).tolist()

    if len(values) < MINIMUM_TRAINING_WEEKS:
        raise ValueError(
            "Ridge requires at least 12 training weeks."
        )

    X, y = [], []

    for i in range(8, len(values)):

        previous = values[:i]

        X.append(
            create_ridge_features(previous)
        )

        y.append(values[i])

    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0),
    )

    model.fit(X, y)

    predictions = []

    # Recursive forecasting

    for _ in future_dates:

        features = create_ridge_features(values)

        prediction = float(
            model.predict([features])[0]
        )

        prediction = max(0.0, prediction)

        predictions.append(prediction)

        values.append(prediction)

    return np.asarray(
        predictions,
        dtype=float
    )


# ============================================================
# 9. PROPHET
# ============================================================

def prophet_forecast(history, future_dates):

    prophet_data = pd.DataFrame(
        {
            "ds": pd.to_datetime(history.index),
            "y": history.values.astype(float),
        }
    )

    n_points = len(prophet_data)

    if n_points < MINIMUM_TRAINING_WEEKS:
        raise ValueError(
            "Prophet requires at least 12 training weeks."
        )

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        n_changepoints=min(
            10,
            max(0, n_points - 2)
        ),
        changepoint_prior_scale=0.05,
        seasonality_mode="additive",
        uncertainty_samples=0,
    )

    model.fit(prophet_data)

    future = pd.DataFrame(
        {
            "ds": pd.to_datetime(future_dates)
        }
    )

    result = model.predict(future)

    return np.maximum(
        result["yhat"].to_numpy(dtype=float),
        0.0
    )


# ============================================================
# 10. GENERATE ALL MODEL FORECASTS
# ============================================================

def generate_all_forecasts(history, future_dates):

    prophet_values = prophet_forecast(
        history,
        future_dates
    )

    ridge_values = ridge_forecast(
        history,
        future_dates
    )

    # Equal-weight ensemble

    ensemble_values = (
        prophet_values + ridge_values
    ) / 2.0

    return pd.DataFrame(
        {
            "Prophet": prophet_values,
            "Ridge": ridge_values,
            "Ensemble": ensemble_values,
        },
        index=pd.DatetimeIndex(
            future_dates,
            name="WeekStart"
        ),
    )


# ============================================================
# 11. MODEL METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    errors = predicted - actual

    mae = float(
        np.mean(np.abs(errors))
    )

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    actual_total = float(
        np.sum(np.abs(actual))
    )

    wape = (
        100.0 * float(np.sum(np.abs(errors)))
        / actual_total
        if actual_total > 0
        else np.nan
    )

    forecast_total = float(
        np.sum(predicted)
    )

    signed_total_error = float(
        np.sum(errors)
    )

    return {
        "MAE_Min": mae,
        "RMSE_Min": rmse,
        "WAPE_Percent": wape,
        "Forecast_Total_Min": forecast_total,
        "Actual_Total_Min": float(np.sum(actual)),
        "Total_Error_Min": signed_total_error,
    }


# ============================================================
# 12. SIDEBAR - FILE UPLOAD
# ============================================================

st.sidebar.markdown(
    "## ⚙️ Dashboard Controls"
)

# UPDATED: BLACK TEXT ON WHITE BACKGROUND

st.sidebar.markdown(
    '<div class="sidebar-light-title">1. Upload data</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.sidebar.file_uploader(
    "Upload TrackSys Excel workbook",
    type=["xlsx", "xls"],
    help="The first worksheet will be read.",
)

if uploaded_file is None:

    st.info(
        "Upload your TrackSys Excel workbook "
        "in the left sidebar to begin."
    )

    st.markdown(
        '<div class="note">This dashboard automatically filters records to '
        '<b>SiteId = VDR</b> and '
        '<b>Category = BREAKDOWN</b>.</div>',
        unsafe_allow_html=True,
    )

    st.stop()


# ============================================================
# 13. LOAD AND FILTER DATA
# ============================================================

try:

    with st.spinner(
        "Reading Excel and applying VDR breakdown filters..."
    ):

        (
            df,
            original_records,
            site_records,
            category_records,
            source_latest_date,
        ) = load_data(
            uploaded_file.getvalue()
        )

except Exception as error:

    st.error(
        f"Unable to process the uploaded workbook: {error}"
    )

    st.stop()


last_complete_week = get_last_complete_week(
    source_latest_date
)

# Remove incomplete weeks

df = df[
    df["WeekStart"] <= last_complete_week
].copy()

if df.empty:

    st.error(
        "No completed VDR breakdown weeks "
        "are available in this workbook."
    )

    st.stop()


# ============================================================
# 14. SIDEBAR - APPLIED DATA FILTERS
# ============================================================

st.sidebar.markdown("---")

# UPDATED: BLACK TEXT ON WHITE BACKGROUND

st.sidebar.markdown(
    '<div class="sidebar-filter-title">2. Applied data filters</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    '<span class="filter-pill">SiteId = VDR</span>'
    '<span class="filter-pill">Category = BREAKDOWN</span>',
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    '<div class="sidebar-filter-caption">'
    'These two filters are applied automatically.'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# 15. LOCATION AND EVENT FILTERS
# ============================================================

st.sidebar.markdown("---")

st.sidebar.markdown(
    "### 3. Equipment selection"
)

location_options = [
    "ALL LOCATIONS"
] + sorted(
    df["Location"].dropna().unique().tolist()
)

selected_location = st.sidebar.selectbox(
    "Select Location",
    location_options,
)

if selected_location == "ALL LOCATIONS":

    location_data = df.copy()

else:

    location_data = df[
        df["Location"] == selected_location
    ].copy()


event_options = [
    "ALL EVENTS"
] + sorted(
    location_data[SUBCATEGORY_COL].dropna().unique().tolist()
)

selected_event = st.sidebar.selectbox(
    "Select Breakdown Event",
    event_options,
)

if selected_event == "ALL EVENTS":

    filtered_data = location_data.copy()

else:

    filtered_data = location_data[
        location_data[SUBCATEGORY_COL] == selected_event
    ].copy()


if filtered_data.empty:

    st.warning(
        "No records match the selected location "
        "and breakdown event."
    )

    st.stop()


# ============================================================
# 16. FORECAST CONTROLS
# ============================================================

st.sidebar.markdown("---")

st.sidebar.markdown(
    "### 4. Forecast settings"
)

selected_model = st.sidebar.selectbox(
    "Choose forecast model",
    MODEL_NAMES,
    index=2,
)

test_weeks = st.sidebar.slider(
    "Historical test period (weeks)",
    min_value=4,
    max_value=12,
    value=DEFAULT_TEST_WEEKS,
)

future_weeks = st.sidebar.slider(
    "Future forecast horizon (weeks)",
    min_value=1,
    max_value=12,
    value=DEFAULT_FUTURE_WEEKS,
)


# ============================================================
# 17. WEEKLY DATA AND TRAIN/TEST SPLIT
# ============================================================

try:

    weekly_data = create_weekly_series(
        filtered_data,
        last_complete_week
    )

except Exception as error:

    st.error(
        f"Unable to create weekly downtime series: {error}"
    )

    st.stop()


if len(weekly_data) < (
    MINIMUM_TRAINING_WEEKS + test_weeks
):

    st.error(
        f"Insufficient weekly history. "
        f"You have {len(weekly_data)} weeks. "
        f"For a {test_weeks}-week test, at least "
        f"{MINIMUM_TRAINING_WEEKS + test_weeks} "
        f"weeks are required."
    )

    st.stop()


train_data = weekly_data.iloc[:-test_weeks]

test_data = weekly_data.iloc[-test_weeks:]


# ============================================================
# 18. HISTORICAL VALIDATION
# ============================================================

try:

    with st.spinner(
        "Training models and evaluating historical test period..."
    ):

        test_forecasts = generate_all_forecasts(
            train_data,
            test_data.index
        )

except Exception as error:

    st.error(
        f"Historical validation failed: {error}"
    )

    st.stop()


performance_rows = []

for model_name in MODEL_NAMES:

    metric_values = calculate_metrics(
        test_data.to_numpy(),
        test_forecasts[model_name].to_numpy(),
    )

    performance_rows.append(
        {
            "Model": model_name,
            **metric_values
        }
    )


performance = (
    pd.DataFrame(performance_rows)
    .sort_values("MAE_Min")
    .reset_index(drop=True)
)

best_model = performance.loc[0, "Model"]


# ============================================================
# 19. FUTURE FORECAST
# ============================================================

future_dates = pd.date_range(
    start=weekly_data.index[-1] + pd.Timedelta(days=7),
    periods=future_weeks,
    freq="W-MON",
)

try:

    with st.spinner(
        "Generating future weekly forecasts..."
    ):

        future_forecasts = generate_all_forecasts(
            weekly_data,
            future_dates
        )

except Exception as error:

    st.error(
        f"Future forecasting failed: {error}"
    )

    st.stop()


# ============================================================
# 20. EXECUTIVE OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">Executive overview</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<span class="filter-pill">Site: VDR</span>'
    '<span class="filter-pill">Category: BREAKDOWN</span>'
    f'<span class="filter-pill">Location: {selected_location}</span>'
    f'<span class="filter-pill">Event: {selected_event}</span>',
    unsafe_allow_html=True,
)


total_downtime = float(
    filtered_data[DURATION_COL].sum()
)

total_hours = total_downtime / 60.0

breakdown_count = int(
    len(filtered_data)
)

average_duration = float(
    filtered_data[DURATION_COL].mean()
)


c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Valid VDR breakdowns",
    f"{breakdown_count:,}"
)

c2.metric(
    "Total downtime",
    f"{total_downtime:,.0f} min"
)

c3.metric(
    "Total downtime hours",
    f"{total_hours:,.1f} hrs"
)

c4.metric(
    "Average breakdown",
    f"{average_duration:,.1f} min"
)


st.caption(
    f"Original rows: {original_records:,}  |  "
    f"Rows at VDR: {site_records:,}  |  "
    f"Rows matching VDR + BREAKDOWN before validity checks: "
    f"{category_records:,}  |  "
    f"Latest source date: "
    f"{pd.Timestamp(source_latest_date).date()}  |  "
    f"Last included complete week: "
    f"{weekly_data.index[-1].date()}"
)


# ============================================================
# 21. DATA COVERAGE NOTE
# ============================================================

st.markdown(
    '<div class="note"><b>Data coverage assumption:</b> '
    'Weeks with no matching breakdown records are assigned zero downtime. '
    'This is appropriate only if the uploaded Excel export covers the '
    'entire reporting period. If the export has missing weeks or incomplete '
    'records, those weeks should be treated as unknown rather than zero.'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# 22. BREAKDOWN SUMMARY
# LOCATION FIRST, EVENT SECOND
# ============================================================

with st.expander(
    "View filtered breakdown data summary",
    expanded=False
):

    # --------------------------------------------------------
    # FIRST: DOWNTIME BY LOCATION
    # --------------------------------------------------------

    st.markdown(
        "**1. Downtime by Location**"
    )

    location_summary = (
        filtered_data.groupby("Location")
        .agg(
            Breakdown_Count=(DURATION_COL, "count"),
            Total_Downtime_Min=(DURATION_COL, "sum"),
            Average_Duration_Min=(DURATION_COL, "mean"),
            Maximum_Duration_Min=(DURATION_COL, "max"),
        )
        .sort_values(
            "Total_Downtime_Min",
            ascending=False
        )
        .reset_index()
    )

    st.dataframe(
        location_summary.round(2),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # --------------------------------------------------------
    # SECOND: DOWNTIME BY BREAKDOWN EVENT
    # --------------------------------------------------------

    st.markdown(
        "**2. Downtime by Breakdown Event**"
    )

    event_summary = (
        filtered_data.groupby(SUBCATEGORY_COL)
        .agg(
            Breakdown_Count=(DURATION_COL, "count"),
            Total_Downtime_Min=(DURATION_COL, "sum"),
            Average_Duration_Min=(DURATION_COL, "mean"),
            Maximum_Duration_Min=(DURATION_COL, "max"),
        )
        .sort_values(
            "Total_Downtime_Min",
            ascending=False
        )
        .reset_index()
    )

    st.dataframe(
        event_summary.round(2),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# 23. MODEL PERFORMANCE
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">Model performance comparison</div>',
    unsafe_allow_html=True,
)

display_performance = performance.rename(
    columns={
        "MAE_Min": "MAE (min)",
        "RMSE_Min": "RMSE (min)",
        "WAPE_Percent": "WAPE (%)",
        "Forecast_Total_Min": "Test Forecast Total (min)",
        "Actual_Total_Min": "Test Actual Total (min)",
        "Total_Error_Min": "Total Error (min)",
    }
)

st.dataframe(
    display_performance.round(2),
    use_container_width=True,
    hide_index=True,
)


best_row = performance.iloc[0]

st.success(
    f"Lowest MAE on this historical test window: "
    f"{best_model} ({best_row['MAE_Min']:.2f} minutes). "
    "This is a test-period result, not a guarantee "
    "of future superiority."
)


metric_fig = go.Figure()

metric_fig.add_trace(
    go.Bar(
        x=performance["Model"],
        y=performance["MAE_Min"],
        name="MAE",
        marker_color=[
            CHART_COLORS["prophet"],
            CHART_COLORS["ridge"],
            CHART_COLORS["ensemble"],
        ],
        text=performance["MAE_Min"].round(1),
        textposition="outside",
    )
)

metric_fig.update_layout(
    title="MAE comparison — lower is better",
    yaxis_title="Mean Absolute Error (minutes)",
    template="plotly_white",
    height=350,
    margin=dict(l=20, r=20, t=60, b=20),
)

st.plotly_chart(
    metric_fig,
    use_container_width=True
)


# ============================================================
# 24. HISTORICAL ACTUAL VS TEST FORECAST
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">Historical actual vs model forecast</div>',
    unsafe_allow_html=True,
)

history_fig = go.Figure()

history_fig.add_trace(
    go.Scatter(
        x=train_data.index,
        y=train_data.values,
        mode="lines",
        name="Training actual",
        line=dict(
            color=CHART_COLORS["actual"],
            width=2.5
        ),
    )
)

history_fig.add_trace(
    go.Scatter(
        x=test_data.index,
        y=test_data.values,
        mode="lines+markers",
        name="Test actual",
        line=dict(
            color=CHART_COLORS["test"],
            width=3
        ),
        marker=dict(size=7),
    )
)


selected_color = {
    "Prophet": CHART_COLORS["prophet"],
    "Ridge": CHART_COLORS["ridge"],
    "Ensemble": CHART_COLORS["ensemble"],
}[selected_model]


history_fig.add_trace(
    go.Scatter(
        x=test_forecasts.index,
        y=test_forecasts[selected_model],
        mode="lines+markers",
        name=f"{selected_model} test forecast",
        line=dict(
            color=selected_color,
            width=3,
            dash="dash"
        ),
        marker=dict(size=7),
    )
)


history_fig.update_layout(
    xaxis_title="Week starting",
    yaxis_title="Downtime (minutes)",
    hovermode="x unified",
    template="plotly_white",
    height=470,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0
    ),
    margin=dict(l=20, r=20, t=55, b=20),
)

st.plotly_chart(
    history_fig,
    use_container_width=True
)


# ============================================================
# 25. FUTURE FORECAST CHART
# ============================================================

st.markdown("---")

st.markdown(
    f'<div class="section-title">Next {future_weeks} weeks forecast</div>',
    unsafe_allow_html=True,
)

future_fig = go.Figure()

future_fig.add_trace(
    go.Scatter(
        x=weekly_data.index,
        y=weekly_data.values,
        mode="lines",
        name="Historical actual",
        line=dict(
            color=CHART_COLORS["actual"],
            width=2.5
        ),
    )
)


# Connect forecast line to last actual point

forecast_x = (
    [weekly_data.index[-1]]
    + list(future_forecasts.index)
)

forecast_y = (
    [float(weekly_data.iloc[-1])]
    + future_forecasts[selected_model].tolist()
)


future_fig.add_trace(
    go.Scatter(
        x=forecast_x,
        y=forecast_y,
        mode="lines+markers",
        name=f"{selected_model} future forecast",
        line=dict(
            color=selected_color,
            width=3,
            dash="dash"
        ),
        marker=dict(size=7),
    )
)


future_fig.update_layout(
    xaxis_title="Week starting",
    yaxis_title="Forecast downtime (minutes)",
    hovermode="x unified",
    template="plotly_white",
    height=470,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0
    ),
    margin=dict(l=20, r=20, t=55, b=20),
)

st.plotly_chart(
    future_fig,
    use_container_width=True
)


# ============================================================
# 26. FUTURE FORECAST TABLE
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">Future weekly forecast</div>',
    unsafe_allow_html=True,
)

future_table = future_forecasts.rename(
    columns={
        "Prophet": "Prophet_Min",
        "Ridge": "Ridge_Min",
        "Ensemble": "Ensemble_Min",
    }
).reset_index()


model_column_mapping = {
    "Prophet": "Prophet_Min",
    "Ridge": "Ridge_Min",
    "Ensemble": "Ensemble_Min",
}

selected_column = model_column_mapping[selected_model]

future_table["Selected_Model"] = selected_model

future_table["Selected_Forecast_Min"] = (
    future_table[selected_column]
)

future_table["Selected_Forecast_Hours"] = (
    future_table["Selected_Forecast_Min"] / 60.0
)


future_total_min = float(
    future_table[selected_column].sum()
)

future_total_hours = future_total_min / 60.0


fc1, fc2, fc3 = st.columns(3)

fc1.metric(
    "Selected model",
    selected_model
)

fc2.metric(
    "Future forecast total",
    f"{future_total_min:,.1f} min"
)

fc3.metric(
    "Future forecast total",
    f"{future_total_hours:,.2f} hours"
)


st.dataframe(
    future_table.round(2),
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# 27. HISTORICAL TEST DETAIL TABLE
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">Actual vs forecast — historical test</div>',
    unsafe_allow_html=True,
)


comparison = pd.DataFrame(
    {
        "Actual_Min": test_data,
        "Prophet_Min": test_forecasts["Prophet"],
        "Ridge_Min": test_forecasts["Ridge"],
        "Ensemble_Min": test_forecasts["Ensemble"],
    }
)

comparison.index.name = "WeekStart"

comparison = comparison.reset_index()


comparison["Selected_Model"] = selected_model

comparison["Selected_Forecast_Min"] = (
    comparison[model_column_mapping[selected_model]]
)

comparison["Error_Min"] = (
    comparison["Selected_Forecast_Min"]
    - comparison["Actual_Min"]
)

comparison["Absolute_Error_Min"] = (
    comparison["Error_Min"].abs()
)

comparison["Actual_Hours"] = (
    comparison["Actual_Min"] / 60.0
)

comparison["Selected_Forecast_Hours"] = (
    comparison["Selected_Forecast_Min"] / 60.0
)


st.dataframe(
    comparison.round(2),
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# 28. DOWNLOAD EXCEL REPORT
# ============================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">Download report</div>',
    unsafe_allow_html=True,
)


excel_buffer = io.BytesIO()

with pd.ExcelWriter(
    excel_buffer,
    engine="openpyxl"
) as writer:

    display_performance.to_excel(
        writer,
        sheet_name="Model_Performance",
        index=False,
    )

    comparison.to_excel(
        writer,
        sheet_name="Actual_vs_Forecast",
        index=False,
    )

    future_table.to_excel(
        writer,
        sheet_name="Future_Forecast",
        index=False,
    )

    weekly_data.rename(
        "Actual_Downtime_Min"
    ).to_frame().to_excel(
        writer,
        sheet_name="Weekly_History",
    )

    filtered_data.to_excel(
        writer,
        sheet_name="Filtered_VDR_Breakdowns",
        index=False,
    )


st.download_button(
    label="⬇️ Download complete Excel report",
    data=excel_buffer.getvalue(),
    file_name="TrackSys_VDR_Breakdown_Forecast.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True,
)


# ============================================================
# 29. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "TrackSys Downtime Intelligence | "
    "SiteId = VDR | Category = BREAKDOWN | "
    "Python · Streamlit · Prophet · Ridge · Plotly"
)

