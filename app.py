"""
YouTube Engagement Predictor - web app

    streamlit run app.py

Wraps engagement_predictor.py unchanged. Run prepare_data.py first to
create trending_slim.pkl.gz.
"""

import pandas as pd
import streamlit as st

from engagement_predictor import EngagementPredictor, CATEGORY_NAMES

COUNTRY_LABELS = {
    "BR": "Brazil", "CA": "Canada", "DE": "Germany", "FR": "France",
    "GB": "United Kingdom", "IN": "India", "JP": "Japan", "KR": "South Korea",
    "MX": "Mexico", "RU": "Russia", "US": "United States",
}

st.set_page_config(page_title="YouTube Engagement Predictor",
                   page_icon="📊", layout="wide")


@st.cache_data(show_spinner="Loading data...")
def get_data():
    return pd.read_pickle("trending_slim.pkl.gz", compression="gzip")


@st.cache_resource(show_spinner="Training model...")
def get_model(country, target):
    data = get_data()
    return EngagementPredictor(country, target=target).fit(data, verbose=False)


st.title("YouTube Engagement Predictor")
st.caption("Predicts engagement rate from four variables, and shows how much "
           "each one contributed to that specific prediction.")

data = get_data()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Your video")

    country = st.selectbox(
        "Country",
        sorted(COUNTRY_LABELS),
        index=sorted(COUNTRY_LABELS).index("US"),
        format_func=lambda c: f"{COUNTRY_LABELS[c]} ({c})",
    )

    target = st.radio(
        "Engagement metric",
        ["engagement_rate", "like_rate"],
        format_func=lambda t: "(likes + comments) / views" if t == "engagement_rate"
        else "likes / views",
    )

    model = get_model(country, target)

    publish_date = st.date_input("Publish date",
                                 value=pd.Timestamp("2026-01-04"))
    publish_hour = st.slider("Publish hour (local time)", 0, 23, 0,
                             help="Only the hour and weekday are used. "
                                  "Year, month and day-of-month are ignored.")

    title_length = st.slider("Title length (characters)", 5, 120, 20)
    tag_count = st.slider("Tag count", 0, 60, 3)

    category = st.selectbox(
        "Category",
        model.valid_categories,
        format_func=lambda c: CATEGORY_NAMES.get(c, c),
    )

timestamp = pd.Timestamp(publish_date) + pd.Timedelta(hours=publish_hour)
result = model.explain(timestamp, title_length, tag_count, category)

# ---------------------------------------------------------------- results
st.subheader(f"{COUNTRY_LABELS[country]} · {timestamp.day_name()} "
             f"{publish_hour:02d}:00 · {CATEGORY_NAMES.get(category, category)}")

left, middle, right = st.columns(3)
left.metric("Predicted", f"{result['prediction'] * 100:.2f}%")
middle.metric("Typical video", f"{result['baseline'] * 100:.2f}%")
right.metric("Difference", f"{result['difference'] * 100:+.2f} pts")

st.markdown("### What drove this prediction")

table = result["importance"].copy()
table["Variable"] = table["variable"].map({
    "publish_date": "Publish date", "title_length": "Title length",
    "tag_count": "Tag count", "category": "Category",
})
table["Contribution"] = table["contribution"].map(lambda v: f"{v:+.6f}")
table["Share"] = table["share_decimal"].map(lambda v: f"{v:.4f}")
table["Percent"] = table["share_percent"].map(lambda v: f"{v:.2f}%")
table["Effect"] = table["direction"].map({"raises": "▲ raises", "lowers": "▼ lowers"})

chart, detail = st.columns([1, 1])

with chart:
    st.bar_chart(table.set_index("Variable")["contribution"], horizontal=True)

with detail:
    st.dataframe(
        table[["Variable", "Contribution", "Share", "Percent", "Effect"]],
        hide_index=True, use_container_width=True,
    )

st.caption(
    f"Contributions sum to {table['contribution'].sum():+.6f}, matching the "
    f"difference exactly. Percentages are each variable's share of that gap — "
    f"not a share of the predicted rate, and not a significance test."
)

# ------------------------------------------------------------ reliability
verdict = "descriptive only" if model.r2_channel < 0.05 else "generalizes"
with st.expander(f"Model reliability for {COUNTRY_LABELS[country]} — {verdict}"):
    a, b = st.columns(2)
    a.metric("R² random split", f"{model.r2_random:.3f}",
             help="Inflated: the same channels appear in training and testing.")
    b.metric("R² channel split", f"{model.r2_channel:.3f}",
             help="Honest: every test channel is unseen. Negative means worse "
                  "than guessing the average.")

    top34 = model.data["channel_id"].value_counts().head(34).sum() / len(model.data)
    st.write(f"{len(model.data):,} videos · {model.data['channel_id'].nunique():,} "
             f"channels · top 34 channels supply {top34 * 100:.0f}% of rows")

    if model.r2_channel < 0.05:
        st.warning(
            "This model cannot predict for channels it has not seen. A few dozen "
            "large channels dominate the data, and the forest learns to recognize "
            "them rather than learning what makes a video engaging. Read the "
            "prediction as a description of trending videos with this profile, "
            "not a forecast for a new upload."
        )

with st.expander("How the contributions are calculated"):
    st.markdown(
        """
        The model is a random forest, so there are no coefficients — nothing gets
        multiplied by anything. Each of 300 trees sorts your video down a series
        of yes/no splits into a leaf holding an average engagement rate, and those
        300 answers are averaged.

        Because there is no coefficient to read off, each variable's effect is
        measured by changing it and observing the result:

        1. Take 400 real videos from this country. Average the model's predictions
           for them — that is the **baseline**.
        2. Overwrite some of their columns with your video's values, leave the rest
           real, and predict again. Do this for all 2⁴ = 16 combinations.
        3. For each variable, compare every pair of combinations differing only by
           that variable, and take a weighted average of the gaps.

        All 16 are needed because context changes the answer — a choice that helps
        on its own can hurt once the others are fixed. The weighting is what
        guarantees the four contributions sum exactly to prediction − baseline.
        This is the Shapley value from cooperative game theory.
        """
    )
