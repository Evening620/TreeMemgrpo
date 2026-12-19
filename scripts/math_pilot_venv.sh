#!/usr/bin/env bash
# Compatibility entry point. All stages now use Conda.
exec bash "$(dirname "$0")/math_pilot_conda.sh" "$@"
