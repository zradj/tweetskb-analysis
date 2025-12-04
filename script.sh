for file in datasets/*.n3
do
  # Check if the file exists and is a .gz file
  if [ -f "$file" ]; then
    echo "Processing $file..."
    # python scripts/build_daily_features.py "$file"
    python scripts/build_daily_counts.py "$file"
  fi
done
