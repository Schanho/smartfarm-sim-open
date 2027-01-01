#!/usr/bin/env bash
# smartfarm_sim launcher (Isaac Sim 5.1 python + Isaac Lab, always headless).
# Usage:
#   bash run.sh py <script.py> [args...]      run a script with the Isaac Sim python
#   bash run.sh render [render_isaac.py args] render a USD to PNG, log in /tmp/sfs/render_<pid>.log, prints only "[render]" lines
#   bash run.sh usd <script.py> [args...]     run a generator with the plain usd-core venv
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="${ISAACLAB_ROOT:-$HOME/IsaacLab}"
SIM_PYTHON="${SIM_PYTHON:-$LAB_ROOT/_isaac_sim/python.sh}"     # Isaac Sim installed with pip: export SIM_PYTHON=/path/to/env/bin/python
need_sim() { [ -x "$SIM_PYTHON" ] && [ -d "$LAB_ROOT/source/isaaclab" ] && return; echo "Isaac Lab not found. Set ISAACLAB_ROOT to the Isaac Lab 2.3.2 folder (with _isaac_sim linked to Isaac Sim 5.1), or SIM_PYTHON to the python that has isaacsim." >&2; exit 1; }
CALL_DIR="$PWD"
sim_env() {
  export PYTHONPATH="$REPO_DIR:$LAB_ROOT/source/isaaclab:$LAB_ROOT/source/isaaclab_assets${PYTHONPATH:+:$PYTHONPATH}"
  if [ -d "$REPO_DIR/.sim_packages" ]; then export PYTHONPATH="$REPO_DIR/.sim_packages:$PYTHONPATH"; fi          # rsl-rl-lib 5.4.0, see README
  export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES          # this accepts the licence of NVIDIA Isaac Sim, see README
}
case "${1:-help}" in
  py) shift; need_sim; sim_env; exec "$SIM_PYTHON" "$@" ;;
  usd) shift; export PYTHONPATH="$REPO_DIR"; exec "$REPO_DIR/.venv/bin/python" "$@" ;;
  render)
    # share the GPU: go through scripts/gpu_run.sh (slots + free memory check) unless we were already started by it
    if [ -z "${SFS_GPU_SLOT:-}" ] && ! ps -o args= -p "$PPID" | grep -q gpu_run.sh; then
      export SFS_GPU_SLOT=1; exec bash "$REPO_DIR/scripts/gpu_run.sh" bash "$REPO_DIR/run.sh" "$@"
    fi
    shift; need_sim; sim_env; D=/tmp/sfs; { mkdir -p $D && [ -w $D ]; } 2>/dev/null || { D=/tmp/sfs_$(id -u); mkdir -p $D; }; LOG="${RENDER_LOG:-$D/render_$$.log}"; cd "$CALL_DIR"
    set +e; "$SIM_PYTHON" "$REPO_DIR/scripts/render_isaac.py" "$@" >"$LOG" 2>&1; RC=$?; set -e
    grep -a "^\[render\]" "$LOG" || true
    if [ $RC -ne 0 ] || ! grep -aq "^\[render\] finished" "$LOG"; then echo "render failed (exit $RC), see $LOG"; grep -aq OUT_OF_DEVICE_MEMORY "$LOG" && echo "GPU memory was full, try again later"; grep -aE "Traceback|Error" "$LOG" | tail -8; exit 1; fi ;;
  *) sed -n 2,7p "${BASH_SOURCE[0]}"; exit 0 ;;
esac
