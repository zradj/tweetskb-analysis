# tweetskb-analysis

Daily anomaly detection on the [TweetsKB](https://data.gesis.org/tweetskb/) dataset.

The pipeline reads monthly TweetsKB RDF dumps (N3/Turtle) and uses PySpark to
aggregate them into one row of features per day: tweet volume, sentiment and
engagement. It then runs an ensemble of unsupervised detectors over those daily
features to flag unusual days.

Results currently cover **January 2022 – June 2023**.

![Tweet count with detected anomalies](output/tweet_count_anomalies.png)

## Pipeline

```
datasets/month_YYYY-MM.n3
        │
        ▼  scripts/build_daily_features.py   (PySpark)
output/daily_features_ensemble_YYYY-MM/part-*.csv
        │
        ▼  scripts/detect_anomalies_features.py   (pandas + scikit-learn)
output/daily_features_ensemble.csv
output/tweet_count_anomalies.png
output/anomaly_scores.png
```

### 1. Feature extraction: `scripts/build_daily_features.py`

Takes a single monthly `.n3` file. It reads the file line by line with Spark and
pulls the following with regular expressions:

- **Tweets** (`sioc:Post`): blank-node id, `dc:created` timestamp, emotion set, interaction counters
- **Emotion sets** (`onyx:EmotionSet`): links to the positive and negative emotion nodes
- **Emotions** (`onyx:hasEmotionCategory`): `positive-emotion` / `negative-emotion` intensity
- **Interaction counters** (`schema:InteractionCounter`): `LikeAction` and `ShareAction` counts

It joins these on their blank-node ids and aggregates them per calendar day:

| Column | Description |
| --- | --- |
| `tweet_count` | Distinct tweets that day |
| `avg_pos_intensity` / `avg_neg_intensity` | Mean positive / negative sentiment intensity |
| `avg_likes_per_tweet` / `avg_shares_per_tweet` | Mean likes / shares per tweet |
| `total_likes` / `total_shares` | Sum of likes / shares |

The result is written to `output/daily_features_ensemble_YYYY-MM/` as a single
CSV part file. If that directory already exists, the script skips the month.

Spark runs in local mode (`local[2]`, 2 GB driver memory). Change the settings
at the top of the script to suit your machine.

### 2. Anomaly detection: `scripts/detect_anomalies_features.py`

Loads every monthly part file, concatenates them in date order, and adds:

- temporal features: `day_of_week`, `is_weekend`
- for each base feature: a 7-day rolling mean and std, the day-over-day delta, and a rolling z-score

The base features, their deltas and `is_weekend` are standardized and scored by
four detectors. Each score is normalized to `[0, 1]`:

| Detector | Score column |
| --- | --- |
| Isolation Forest (200 trees, 5% contamination) | `isof_score` |
| Local Outlier Factor (k = max(5, √n)) | `lof_score` |
| PCA (5 components), distance from origin in component space | `pca_score` |
| Rolling z-score: 1 if \|z\| > 3 for any base feature | `z_too_big` |

`ensemble_score` is the mean of the four scores. A day is flagged as
`anomaly = 1` when `ensemble_score >= 0.2`.

Outputs:

- `output/daily_features_ensemble.csv`: all features, per-detector scores, ensemble score and the anomaly flag for each day
- `output/tweet_count_anomalies.png`: daily tweet count with the anomalies marked
- `output/anomaly_scores.png`: each detector's score and the ensemble score over time

![Anomaly scores](output/anomaly_scores.png)

## Setup

Requirements:

- **Python 3.12+**. `build_daily_features.py` nests same-type quotes inside an f-string, which older versions reject.
- **Java** (8/11/17) for Spark
- Python packages:

```bash
pip install pyspark pandas numpy scikit-learn matplotlib
```

## Data

Download the monthly TweetsKB dumps you want from
<https://data.gesis.org/tweetskb/> and place them in `datasets/`, named
`month_YYYY-MM.n3` (for example `datasets/month_2023-06.n3`). The output
directory names come from this pattern. `datasets/` and `data/` are
git-ignored.

## Usage

Process a single month and recompute the anomalies:

```bash
python scripts/build_daily_features.py datasets/month_2023-06.n3
python scripts/detect_anomalies_features.py
```

Run both commands from the repository root, because all paths are relative to
it.

To process every file in `datasets/`:

```bash
bash script.sh
```

> **Note:** `script.sh` runs `git add .`, `git commit` and `git push` after
> each month. It was written to checkpoint long-running batch jobs. Remove
> those lines if you don't want it to commit and push automatically.

Months that already have an output directory are skipped. Delete the matching
`output/daily_features_ensemble_YYYY-MM/` directory to reprocess a month.

## Known limitations

- **Month-boundary dates appear twice.** A dump can contain tweets whose UTC
  date falls on the first day of the next month. That date then appears in two
  monthly CSVs and is never merged. In the current output this affects dates
  such as `2022-10-01`, `2022-11-01`, `2023-01-01` and `2023-06-01`. Each
  duplicate row holds only part of the day's volume, so these rows are often
  flagged as anomalies. Grouping by `date` after loading would fix this.
- The rolling features are calculated but not used as model inputs. Only the
  rolling z-score is used, through `z_too_big`.
- The anomaly threshold (`0.2`) and the contamination rate (`5%`) were tuned by
  hand.
