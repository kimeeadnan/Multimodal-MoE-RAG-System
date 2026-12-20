#!/usr/bin/env bash
# Launch the Streamlit UI. Opens on any machine; answering needs a GPU.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements-ui.txt
fi
PYTHONPATH=src exec .venv/bin/streamlit run streamlit_app.py "$@"
