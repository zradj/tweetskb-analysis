import glob
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import sys
import os


output_dir = Path("output")
output_dir.mkdir(exist_ok=True)
csv_glob = "output/daily_features_ensemble_*/part-*.csv"

### data reading
all_files = sorted(glob.glob(csv_glob))

df_list = []
for p in all_files:
    df_list.append(pd.read_csv(p))

df = pd.concat(df_list, ignore_index=True)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)
###

# all needed features
features = [
    "tweet_count",
    "avg_pos_intensity",
    "avg_neg_intensity",
    "avg_likes_per_tweet",
    "avg_shares_per_tweet",
    "total_likes",
    "total_shares",
]

# filling all features Nans with 0
df[features] = df[features].fillna(0)

# add temporal features
df['day_of_week'] = df['date'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].isin([5,6]).astype(int)

# rolling stats and diffs (per each week)
for col in features:
    df[f'{col}_rolling_mean'] = df[col].rolling(window=7, min_periods=1, center=False).mean()
    df[f'{col}_rolling_std'] = df[col].rolling(window=7, min_periods=1, center=False).std().fillna(0.0)
    df[f'{col}_delta'] = df[col].diff().fillna(0.0)
    # rolling z-score (point vs local)
    df[f'{col}_r_zscore'] = ((df[col] - df[f'{col}_rolling_mean']) /
                             (df[f'{col}_rolling_std'].replace(0, np.nan))).fillna(0.0)

# we initialize the delta scores for each features here (used later in rolling z-scores)
model_features = features + [f'{c}_delta' for c in features] + ['is_weekend']
X = df[model_features].fillna(0.0).values

# standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# computing IsolationForest scores. we take 5% as the percentage of anomalies
isof = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
isof_pred = isof.fit_predict(X_scaled)
# sample scores from the predictions 
isof_score = -isof.score_samples(X_scaled)
# min-max scaling of the scores to the [0, 1] range (in order to use in the ensemble)
isof_score_norm = (isof_score - isof_score.min()) / (isof_score.max() - isof_score.min() + 1e-12)

df['isof_pred'] = isof_pred
df['isof_score'] = isof_score_norm

# LOF detector
n_neighbors = max(5, int(np.sqrt(len(df))))
lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=0.05)
lof_pred = lof.fit_predict(X_scaled)
# negative, because higher score should mean a bigger probability of anomaly
lof_scores_raw = -lof.negative_outlier_factor_
# min-max scaling (also added very small number to denominator to avoid division by 0)
lof_scores_norm = (lof_scores_raw - lof_scores_raw.min()) / (lof_scores_raw.max() - lof_scores_raw.min() + 1e-12)

df['lof_pred'] = lof_pred
df['lof_score'] = lof_scores_norm

# PCA detector
pca = PCA(n_components=min(5, X_scaled.shape[1]))
X_pca = pca.fit_transform(X_scaled)
# Euclidean distance will be the score for PCA
pca_dist = np.linalg.norm(X_pca, axis=1)
# min-max scaling (also added very small number to denominator to avoid division by 0)
df['pca_score'] = (pca_dist - pca_dist.min()) / (pca_dist.max() - pca_dist.min() + 1e-12)

# here we detect if z score is too big for at least one of the features (in which case it is more likely an anomaly)
UNIV_Z_THRESHOLD = 3.0
df['z_too_big'] = False
for col in features:
    df['z_too_big'] = df['z_too_big'] | (df[f'{col}_r_zscore'].abs() > UNIV_Z_THRESHOLD)

df['z_too_big'] = df['z_too_big'].astype(int)

# here, we combine the scores from the anomaly detectors above to produce an ensemble score
df['ensemble_score'] = (df['isof_score'] + df['lof_score'] + df['pca_score'] + df['z_too_big']) / 4.0

# detect anomalies based on where the score is >= 0.2
df['anomaly'] = (df['ensemble_score'] >= 0.2).astype(int)

out_csv = output_dir / "daily_features_ensemble.csv"
df.to_csv(out_csv, index=False)
print("Wrote:", out_csv)

# plot with counts
plt.figure(figsize=(14, 6))
plt.plot(df['date'], df['tweet_count'], label='tweet_count', zorder=1)
anom_df = df[df['anomaly'] == 1]
plt.scatter(anom_df['date'], anom_df['tweet_count'], color='red', label='anomaly', zorder=2)
plt.xticks(rotation=45)
plt.legend()
plt.title("Tweet count with detected anomalies")
plt.tight_layout()
plt.savefig(output_dir / "tweet_count_anomalies.png")
plt.close()
print("Wrote:", output_dir / "tweet_count_anomalies.png")

# heatmap (lines) for each score type
plt.figure(figsize=(14, 6))
plt.plot(df['date'], df['isof_score'], label='isof_score', alpha=0.8)
plt.plot(df['date'], df['lof_score'], label='lof_score', alpha=0.8)
plt.plot(df['date'], df['pca_score'], label='pca_score', alpha=0.8)
plt.plot(df['date'], df['ensemble_score'], label='ensemble_score', linewidth=2, color='black')
plt.xticks(rotation=45)
plt.legend()
plt.title("Anomaly scores")
plt.tight_layout()
plt.savefig(output_dir / "anomaly_scores.png")
plt.close()

# debug printing
print('only anomaly:')
print(df[df['anomaly'] == 1])
print()
print('-' * 100)
print('all:')
print(df)
