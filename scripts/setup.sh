#!/usr/bin/env bash
# First steps on a new machine: python environment of the generators, then a check that everything is there.
# Usage: bash scripts/setup.sh            needs Isaac Sim 5.1 + Isaac Lab 2.3.2; export ISAACLAB_ROOT=/path/to/IsaacLab when it is not ~/IsaacLab
set -euo pipefail; cd "$(dirname "$0")/.."; unset PYTHONPATH PYTHONHOME          # paths of Isaac Sim or ROS would hide the packages of .venv
PY="${PYTHON:-python3}"; if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then          # no environment yet, or a broken one from a first try without python3-venv
  "$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Python 3.12 is needed, this is %d.%d: the plant banks hold objects of its scipy. Set PYTHON=/path/to/python3.12" % sys.version_info[:2])'
  rm -rf .venv; "$PY" -m venv .venv || { rm -rf .venv; echo "could not make the environment: sudo apt install python3-venv, then once more"; exit 1; }
fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python scripts/make_share.py --check
LAB="${ISAACLAB_ROOT:-$HOME/IsaacLab}"
if [ -d "$LAB/source/isaaclab" ]; then echo "Isaac Lab: $LAB ($(cat "$LAB/VERSION" 2>/dev/null || echo unknown version), tested with 2.3.2)"; else echo "Isaac Lab not found at $LAB: export ISAACLAB_ROOT=/path/to/IsaacLab"; fi
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no NVIDIA GPU found (needed for rendering and physics)"
