#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. Create and activate virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python -m venv .venv
fi

# 2. Activate
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate

# 3. Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

# 4. Copy .env if missing
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo ""
  echo "⚠️  .env file created from .env.example"
  echo "    Please set your OPENAI_API_KEY in .env before continuing."
  echo ""
  exit 1
fi

# 5. Start the application
echo "Starting Multi-Agent System on http://localhost:8000"
python app.py
