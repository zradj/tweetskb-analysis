import glob
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# 1) Find the CSV Spark wrote
csv_files = glob.glob("output/daily_counts_2023-06/part-*.csv")
if not csv_files:
    raise FileNotFoundError("No CSV found in output/daily_counts_2023-06")
csv_path = csv_files[0]

print(f"Using CSV: {csv_path}")

# 2) Load into pandas
df = pd.read_csv(csv_path)
df["date"] = pd.to_datetime(df["date"])

print("Data:")
print(df)

# 3) Prepare features (here only tweet_count; you can add more later)
X = df[["tweet_count"]]

# 4) IsolationForest for anomaly detection
model = IsolationForest(
    contamination=0.1,   # assume ~10% of days can be anomalous
    random_state=42
)
df["anomaly"] = model.fit_predict(X)  # -1 = anomaly, 1 = normal

print("\nWith anomaly labels:")
print(df)

# 5) Save results to a new CSV
df.to_csv("output/daily_counts_with_anomalies.csv", index=False)

# 6) Plot (optional but nice for report)
plt.figure()
plt.plot(df["date"], df["tweet_count"], marker="o")
anomalies = df[df["anomaly"] == -1]
plt.scatter(anomalies["date"], anomalies["tweet_count"], marker="x")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("output/daily_anomalies_plot.png")
print("\nSaved anomaly results to:")
print("  output/daily_counts_with_anomalies.csv")
print("  output/daily_anomalies_plot.png")