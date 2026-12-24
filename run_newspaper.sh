#!/bin/bash

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Starting Daily Newspaper Pipeline at $(date)"

# Navigate to the directory
cd "$PROJECT_DIR"

# Run the backend text generation
"$PROJECT_DIR/.venv/bin/python" generate_newspaper.py

# Run the photo desk image processor
"$PROJECT_DIR/.venv/bin/python" fetch_images.py

echo "Pipeline complete at $(date)"
