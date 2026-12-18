#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
python -m experiments.analyze_results
python -m experiments.generate_figures
