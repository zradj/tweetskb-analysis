python scripts/build_daily_features.py "datasets/month_2022-10.n3"

for file in datasets/*.n3
do
  # Check if the file exists and is a .gz file
  if [ -f "$file" ]; then
   echo "Processing $file..."
    git add .
    git commit -m "upd data analysis"
    git push
    # python scripts/build_daily_features.py "$file"
    python scripts/build_daily_counts.py "$file"
  fi
done

python scripts/detect_anomalies_daily.py
python scripts/detect_detect_anomalies_features.py

git add .
git commit -m "finish data analysis"
git push
