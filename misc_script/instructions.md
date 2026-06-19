# Change 1000 to 10000
python3 -c create_10k_records.py

time python pipeline.py synthetic_10000.jsonl --preprocess-only --output preprocessed_10000.jsonl --stats