import glob
import pandas as pd
from sklearn.ensemble import IsolationForest
from pathlib import Path
import matplotlib.pyplot as plt

output_dir = Path('output')
output_glob = output_dir.glob('daily_counts_*')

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
plt.plot(df["date"], df["tweet_count"], zorder=1)
anomalies = df[df["anomaly"] == -1]
plt.scatter(anomalies["date"], anomalies["tweet_count"], s=50, marker="*", zorder=2)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("output/daily_anomalies_plot.png")
print("\nSaved anomaly results to:")
print("  output/daily_counts_with_anomalies.csv")
print("  output/daily_anomalies_plot.png")