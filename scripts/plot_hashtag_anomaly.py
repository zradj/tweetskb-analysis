import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("output/daily_hashtag_with_anomalies.csv")
df["date"] = pd.to_datetime(df["date"])

# Pick one anomaly hashtag from your output
target_tag = "UCLfinal"   # you can change to "WWDC23", "LunaClassic", etc.

df_tag = df[df["hashtag"] == target_tag].sort_values("date")

if df_tag.empty:
    print(f"No data for hashtag: {target_tag}")
    raise SystemExit

plt.figure(figsize=(10, 5))
plt.plot(df_tag["date"], df_tag["tweet_count"], marker="o", label="tweet_count")

anom = df_tag[df_tag["anomaly"] == 1]
if not anom.empty:
    plt.scatter(anom["date"], anom["tweet_count"], marker="x", s=120, label="anomaly")

plt.title(f"Daily tweet count for #{target_tag} with anomalies")
plt.xlabel("Date")
plt.ylabel("Tweet count")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

out_path = f"output/hashtag_{target_tag}_anomalies.png"
plt.savefig(out_path)
print(f"Saved: {out_path}")