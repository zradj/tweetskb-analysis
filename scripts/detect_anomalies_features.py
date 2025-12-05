import glob
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
from pathlib import Path
import sys

output_dir = Path('output')
output_glob = output_dir.glob('daily_features_*')

df = None

for entry in output_glob:
    if entry.is_dir():
        csv_files = entry.glob('part-*.csv')
        for path in csv_files:
            if df is None:
                df = pd.read_csv(path)
                continue
            df = pd.concat([df, pd.read_csv(path)])

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(by='date')

print("Data:")
print(df)

# 2) Features for anomaly detection
feature_cols = [
    "tweet_count",
    "avg_pos_intensity",
    "avg_neg_intensity",
    "avg_likes_per_tweet",
    "avg_shares_per_tweet",
    "total_likes",
    "total_shares",
]

X = df[feature_cols].fillna(0)

# 3) IsolationForest
model = IsolationForest(
    contamination=0.15,  # tweak depending on how many anomalies you expect
    random_state=42
)
df["anomaly"] = model.fit_predict(X)  # -1 = anomaly, 1 = normal

print("\nWith anomaly labels:")
print(df)

df.to_csv("output/daily_features_with_anomalies.csv", index=False)

# 4) Simple visualization: tweet_count with anomalies marked
plt.figure(figsize=(25, 15))
plt.plot(df["date"], df["tweet_count"], label="tweet_count", zorder=1)
anom = df[df["anomaly"] == -1]
plt.scatter(anom["date"], anom["tweet_count"], marker="*", s=50, label="anomaly", zorder=2)
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("output/daily_features_anomalies.png")

print(df[df['anomaly'] == -1])

print("\nSaved:")
print("  output/daily_features_with_anomalies.csv")
print("  output/daily_features_anomalies.png")
