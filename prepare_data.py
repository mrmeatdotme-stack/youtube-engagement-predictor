"""
Run ONCE locally. Converts the 11 raw CSVs into one compact file for the
web app. Drops description/title/tags text after the features are computed,
which cuts ~558 MB of raw data down to a fraction of that.

    python prepare_data.py /path/to/csvs
"""
import sys
from engagement_predictor import load_data

source = sys.argv[1] if len(sys.argv) > 1 else "."

data = load_data(source)

keep = ["country", "channel_id", "publish_hour", "weekday", "title_length",
        "tag_count", "category_id", "category", "engagement_rate", "like_rate"]
slim = data[keep].copy()

slim["country"] = slim["country"].astype("category")
slim["weekday"] = slim["weekday"].astype("category")
slim["category"] = slim["category"].astype("category")
slim["publish_hour"] = slim["publish_hour"].astype("int8")
slim["category_id"] = slim["category_id"].astype("int16")
slim["title_length"] = slim["title_length"].astype("int16")
slim["tag_count"] = slim["tag_count"].astype("int16")

slim.to_pickle("trending_slim.pkl.gz", compression="gzip")

print(f"rows: {len(slim)}")
print(f"in memory: {slim.memory_usage(deep=True).sum() / 1e6:.1f} MB")
