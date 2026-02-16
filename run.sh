#!/bin/bash
cd "$(dirname "$0")"
source venv/bin/activate
caffeinate -ds python -u main.py 2>&1 | tee run.log
