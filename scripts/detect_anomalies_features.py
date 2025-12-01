import glob
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# 1) Load daily features CSV
csv_files = glob.glob("output/daily_features_2023-06/part-*.csv")
if not csv_files:
    raise FileNotFoundError("No CSV found in output/daily_features_2023-06")
csv_path = csv_files[0]

print(f"Using CSV: {csv_path}")
df = pd.read_csv(csv_path)
df["date"] = pd.to_datetime(df["date"])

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
plt.figure()
plt.plot(df["date"], df["tweet_count"], marker="o", label="tweet_count")
anom = df[df["anomaly"] == -1]
plt.scatter(anom["date"], anom["tweet_count"], marker="x", label="anomaly")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("output/daily_features_anomalies.png")

print("\nSaved:")
print("  output/daily_features_with_anomalies.csv")
print("  output/daily_features_anomalies.png")