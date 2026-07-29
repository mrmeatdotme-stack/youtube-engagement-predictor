"""
Predicts engagement rate for a hypothetical YouTube video from publish date,
title length, tag count, and category, with exact Shapley attribution
showing each variable's contribution to that specific prediction.
"""

import glob
import os
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error


DATA_DIR = "/mnt/user-data/uploads"

# publish_time is UTC in every file; hour-of-day only means something local
COUNTRY_TIMEZONES = {
    "BR": "America/Sao_Paulo", "CA": "America/Toronto", "DE": "Europe/Berlin",
    "FR": "Europe/Paris", "GB": "Europe/London", "IN": "Asia/Kolkata",
    "JP": "Asia/Tokyo", "KR": "Asia/Seoul", "MX": "America/Mexico_City",
    "RU": "Europe/Moscow", "US": "America/New_York",
}

CATEGORY_NAMES = {
    1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music",
    15: "Pets & Animals", 17: "Sports", 18: "Short Movies",
    19: "Travel & Events", 20: "Gaming", 21: "Videoblogging",
    22: "People & Blogs", 23: "Comedy", 24: "Entertainment",
    25: "News & Politics", 26: "Howto & Style", 27: "Education",
    28: "Science & Technology", 29: "Nonprofits & Activism", 30: "Movies",
    31: "Anime/Animation", 32: "Action/Adventure", 33: "Classics",
    34: "Comedy", 35: "Documentary", 36: "Drama", 37: "Family",
    38: "Foreign", 39: "Horror", 40: "Sci-Fi/Fantasy", 41: "Thriller",
    42: "Shorts", 43: "Shows",
}

NAME_TO_ID = {}
for _id, _name in CATEGORY_NAMES.items():
    NAME_TO_ID.setdefault(_name.lower(), _id)

# publish_hour and weekday are one input: they both come from the same date
FEATURE_GROUPS = {
    "publish_date": ["publish_hour", "weekday"],
    "title_length": ["title_length"],
    "tag_count": ["tag_count"],
    "category": ["category_id"],
}

RAW_COLUMNS = ["publish_hour", "weekday", "title_length", "tag_count", "category_id"]
CATEGORICAL_COLUMNS = ["weekday", "category_id"]


def load_data(data_dir=DATA_DIR, verbose=True):
    paths = sorted(glob.glob(os.path.join(data_dir, "*_Trending.csv")))
    if not paths:
        raise FileNotFoundError(f"No *_Trending.csv files found in {data_dir}")

    frames = []
    for path in paths:
        country = os.path.basename(path)[:2]
        frame = pd.read_csv(path)
        frame["country"] = country

        utc = pd.to_datetime(frame["publish_time"], utc=True, errors="coerce")
        timezone = COUNTRY_TIMEZONES.get(country, "UTC")
        try:
            local = utc.dt.tz_convert(timezone).dt.tz_localize(None)
        except Exception as exc:
            raise RuntimeError(
                f"No timezone database, so {timezone} cannot be resolved.\n"
                "  JupyterLite / Pyodide:  import piplite; await piplite.install('tzdata')\n"
                "  Anywhere else:          pip install tzdata\n"
                "  Then restart the kernel and re-run.\n"
                "  Fixed UTC offsets are not a substitute: this data spans 2006-2026, "
                "so daylight saving shifts the hour for US/CA/GB/DE/FR."
            ) from exc
        frame["publish_local"] = local
        frame["publish_hour"] = local.dt.hour
        frame["weekday"] = local.dt.day_name()

        frames.append(frame)
        if verbose:
            print(f"  {country}  {len(frame):>6} rows")

    data = pd.concat(frames, ignore_index=True)

    safe_views = data["views"].replace(0, np.nan)
    data["engagement_rate"] = (data["likes"] + data["comments"]) / safe_views
    data["like_rate"] = data["likes"] / safe_views

    data["title_length"] = data["title"].fillna("").str.len()
    data["tag_count"] = data["tags"].fillna("").apply(
        lambda t: len(t.split("|")) if t else 0
    )

    data["category_id"] = pd.to_numeric(data["category_id"], errors="coerce")
    data = data.dropna(subset=["category_id"])
    data["category_id"] = data["category_id"].astype(int)
    data["category"] = data["category_id"].map(CATEGORY_NAMES)

    if verbose:
        print(f"\n{len(data)} rows, {data['country'].nunique()} countries")

    return data


class EngagementPredictor:

    def __init__(self, country, target="engagement_rate", min_category_videos=30,
                 background_size=400, random_state=42):
        self.country = country
        self.target = target
        self.min_category_videos = min_category_videos
        self.background_size = background_size
        self.random_state = random_state

    def fit(self, data, verbose=True):
        subset = data[data["country"] == self.country].copy()
        subset = subset[subset[self.target].notna()]
        subset = subset[(subset[self.target] > 0) & (subset[self.target] <= 1)]
        subset = subset.dropna(subset=RAW_COLUMNS)

        if len(subset) < 200:
            raise ValueError(f"Not enough usable rows for {self.country}")

        counts = subset["category_id"].value_counts()
        self.valid_categories = sorted(counts[counts >= self.min_category_videos].index)
        subset = subset[subset["category_id"].isin(self.valid_categories)]

        self.data = subset
        self.raw = subset[RAW_COLUMNS].reset_index(drop=True)

        X = self._encode(self.raw)
        self.columns = X.columns
        y = subset[self.target].reset_index(drop=True)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )
        random_model = self._new_model().fit(X_tr, y_tr)
        self.r2_random = r2_score(y_te, random_model.predict(X_te))
        self.mae = mean_absolute_error(y_te, random_model.predict(X_te))
        self.mae_baseline = mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))

        # channel-split: every test channel unseen, so the model can't score
        # a video by recognizing who made it
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                     random_state=self.random_state)
        train_idx, test_idx = next(
            splitter.split(X, y, groups=subset["channel_id"].values)
        )
        channel_model = self._new_model().fit(X.iloc[train_idx], y.iloc[train_idx])
        self.r2_channel = r2_score(y.iloc[test_idx], channel_model.predict(X.iloc[test_idx]))

        self.model = self._new_model().fit(X, y)

        rng = np.random.default_rng(self.random_state)
        size = min(self.background_size, len(self.raw))
        self.background = self.raw.iloc[
            rng.choice(len(self.raw), size=size, replace=False)
        ].reset_index(drop=True)

        self.baseline = float(self.model.predict(self._encode(self.background)).mean())
        self.observed_mean = float(y.mean())
        self.observed_median = float(y.median())

        if verbose:
            self.reliability_report()

        return self

    def _new_model(self):
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5,
            random_state=self.random_state, n_jobs=-1,
        )

    def _encode(self, raw):
        encoded = pd.get_dummies(raw, columns=CATEGORICAL_COLUMNS)
        if hasattr(self, "columns"):
            encoded = encoded.reindex(columns=self.columns, fill_value=0)
        return encoded

    def reliability_report(self):
        top34 = self.data["channel_id"].value_counts().head(34).sum() / len(self.data)

        print(f"\n{'=' * 62}")
        print(f"RELIABILITY - {self.country} - {self.target}")
        print(f"{'=' * 62}")
        print(f"  videos                 : {len(self.data)}")
        print(f"  channels               : {self.data['channel_id'].nunique()}")
        print(f"  share from top 34      : {top34 * 100:.0f}%")
        print(f"  observed mean          : {self.observed_mean:.4f}")
        print(f"  observed median        : {self.observed_median:.4f}")
        print(f"  R^2, random split      : {self.r2_random: .4f}   (channel leakage)")
        print(f"  R^2, channel split     : {self.r2_channel: .4f}   (honest)")
        print(f"  MAE                    : {self.mae:.5f} vs {self.mae_baseline:.5f} baseline")

        if self.r2_channel < 0.05:
            print("  VERDICT: no transfer to unseen channels; descriptive only")
        else:
            print("  VERDICT: generalizes to unseen channels")

    def _build_row(self, publish_date, title_length, tag_count, category):
        timestamp = pd.to_datetime(publish_date)

        if isinstance(category, str):
            key = category.strip().lower()
            if key not in NAME_TO_ID:
                raise ValueError(f"Unknown category: {category}")
            category_id = NAME_TO_ID[key]
        else:
            category_id = int(category)

        if category_id not in self.valid_categories:
            available = [CATEGORY_NAMES.get(c, c) for c in self.valid_categories]
            raise ValueError(
                f"{CATEGORY_NAMES.get(category_id, category_id)} has fewer than "
                f"{self.min_category_videos} videos in {self.country}. "
                f"Available: {available}"
            )

        return pd.DataFrame([{
            "publish_hour": timestamp.hour,
            "weekday": timestamp.day_name(),
            "title_length": int(title_length),
            "tag_count": int(tag_count),
            "category_id": category_id,
        }])

    def _coalition_value(self, row, fixed_groups):
        scenario = self.background.copy()
        for group in fixed_groups:
            for column in FEATURE_GROUPS[group]:
                scenario[column] = row.iloc[0][column]
        return float(self.model.predict(self._encode(scenario)).mean())

    def explain(self, publish_date, title_length, tag_count, category):
        row = self._build_row(publish_date, title_length, tag_count, category)
        prediction = float(self.model.predict(self._encode(row))[0])

        groups = list(FEATURE_GROUPS)
        n = len(groups)

        # exact Shapley: only 2^4 coalitions, so no sampling needed
        values = {}
        for size in range(n + 1):
            for coalition in combinations(groups, size):
                values[frozenset(coalition)] = self._coalition_value(row, coalition)

        contributions = {}
        for group in groups:
            others = [g for g in groups if g != group]
            total = 0.0
            for size in range(len(others) + 1):
                weight = factorial(size) * factorial(n - size - 1) / factorial(n)
                for coalition in combinations(others, size):
                    total += weight * (values[frozenset(coalition) | {group}]
                                       - values[frozenset(coalition)])
            contributions[group] = total

        magnitude = sum(abs(v) for v in contributions.values())

        table = pd.DataFrame({
            "variable": groups,
            "contribution": [contributions[g] for g in groups],
        })
        table["share_decimal"] = table["contribution"].abs() / magnitude if magnitude else 0.0
        table["share_percent"] = table["share_decimal"] * 100
        table["direction"] = np.where(table["contribution"] >= 0, "raises", "lowers")
        table = table.sort_values("share_decimal", ascending=False).reset_index(drop=True)

        return {
            "inputs": {
                "publish_date": str(pd.to_datetime(publish_date)),
                "weekday": row.iloc[0]["weekday"],
                "hour": int(row.iloc[0]["publish_hour"]),
                "title_length": int(title_length),
                "tag_count": int(tag_count),
                "category": CATEGORY_NAMES.get(int(row.iloc[0]["category_id"]), category),
                "country": self.country,
            },
            "prediction": prediction,
            "baseline": self.baseline,
            "difference": prediction - self.baseline,
            "importance": table,
        }

    def report(self, publish_date, title_length, tag_count, category):
        result = self.explain(publish_date, title_length, tag_count, category)
        inputs = result["inputs"]

        print(f"\n{'=' * 62}")
        print(f"HYPOTHETICAL VIDEO - {inputs['country']}")
        print(f"{'=' * 62}")
        print(f"  publish date  : {inputs['publish_date']} "
              f"({inputs['weekday']}, {inputs['hour']:02d}:00 local)")
        print(f"  title length  : {inputs['title_length']} characters")
        print(f"  tag count     : {inputs['tag_count']} tags")
        print(f"  category      : {inputs['category']}")
        print(f"\n  PREDICTED {self.target.upper()}: {result['prediction']:.4f} "
              f"({result['prediction'] * 100:.2f}%)")
        print(f"  baseline                   : {result['baseline']:.4f}")
        print(f"  difference                 : {result['difference']:+.4f}")

        print(f"\n  {'variable':<15}{'contribution':>14}{'decimal':>12}"
              f"{'percent':>11}{'effect':>9}")
        print(f"  {'-' * 61}")
        for _, line in result["importance"].iterrows():
            print(f"  {line['variable']:<15}{line['contribution']:>+14.6f}"
                  f"{line['share_decimal']:>12.4f}{line['share_percent']:>10.2f}%"
                  f"{line['direction']:>9}")
        print(f"  {'-' * 61}")
        print(f"  {'sum':<15}{result['importance']['contribution'].sum():>+14.6f}"
              f"{1.0:>12.4f}{100.0:>10.2f}%")

        if self.r2_channel < 0.05:
            print(f"\n  CAUTION: channel-split R^2 {self.r2_channel:.3f} - descriptive, "
                  "not a forecast")

        return result


if __name__ == "__main__":
    youtube = load_data()
    predictor = EngagementPredictor("JP").fit(youtube)
    predictor.report(
        publish_date="2026-03-05 14:30",
        title_length=48,
        tag_count=3,
        category="Entertainment",
    )
