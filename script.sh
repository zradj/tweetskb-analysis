for file in datasets/*.n3
do
  if [ -f "$file" ]; then
    echo "Processing $file..."
    python scripts/build_daily_features.py "$file"
    python scripts/detect_anomalies_features.py
    git add .
    git commit -m "process file $file"
    git push
  fi
done
