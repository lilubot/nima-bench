#!/bin/bash
set -e
mkdir -p data/
echo "Downloading LongMemEval S (cleaned)..."
wget -O data/longmemeval_s_cleaned.json \
  "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"
echo "Done: $(python3 -c "import json; print(len(json.load(open('data/longmemeval_s_cleaned.json'))), 'items')")"
