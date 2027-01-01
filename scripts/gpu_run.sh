#!/usr/bin/env bash
# Run a GPU job of this project only when enough memory is free (other sessions share the card). Two slots: the second one needs 3 GB more head room.
# - no lock is held while waiting for memory, so that small jobs can pass
# - memory must stay free for ~4 s; when the head room is small, also no other job may have started in the last 40 s (it may still be loading)
# - guard: when less than 900 MiB (render jobs: 3000, or SFS_GUARD) stays free for ~1 s, only THIS job is stopped and queued again (at most 3 starts)
# Usage: bash scripts/gpu_run.sh [-m MiB_needed=7000] [-w max_wait_s=900] <command...>
echo 800 > /proc/$$/oom_score_adj 2>/dev/null          # when the main memory runs out, the kernel stops this job first and not somebody else's
NEED=7000; WAIT=900; GUARD=900; case "$*" in *render*) GUARD=3000;; esac; GUARD=${SFS_GUARD:-$GUARD}          # MiB: pictures give way first, they are quickly made again, a training is not
while getopts "m:w:" o; do case $o in m) NEED=$OPTARG;; w) WAIT=$OPTARG;; *) exit 2;; esac; done; shift $((OPTIND-1))
free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
young() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do e=$(ps -o etimes= -p $p 2>/dev/null | tr -d ' '); [ -n "$e" ] && [ "$e" -lt 40 ] && return 0; done; return 1; }
TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); [ -n "$TOTAL" ] || { echo "[gpu_run] no NVIDIA GPU found"; exit 2; }
[ "$TOTAL" -gt "$NEED" ] || { echo "[gpu_run] this card has $TOTAL MiB, the job asks for $NEED: use a smaller scene, image or number of environments and a smaller -m"; exit 75; }
LOCKS=/tmp/sfs; { mkdir -p $LOCKS && [ -w $LOCKS ]; } 2>/dev/null || { LOCKS=/tmp/sfs_$(id -u); mkdir -p $LOCKS; }          # /tmp/sfs may belong to somebody else
exec 7>$LOCKS/gpu_a.lock 8>$LOCKS/gpu_b.lock || { echo "[gpu_run] cannot open the lock files in $LOCKS"; exit 2; }; T0=$SECONDS; FREE="?"; TRY=0; TOLD=0
while :; do
  FD=0; if flock -n 7; then FD=7; REQ=$NEED; elif flock -n 8; then FD=8; REQ=$((NEED+3000)); fi
  if [ $FD -ne 0 ]; then
    OK=0; for _ in 1 2 3; do FREE=$(free); [ "$FREE" -ge "$REQ" ] || break; [ "$FREE" -lt $((REQ+2000)) ] && young && break; OK=$((OK+1)); sleep 1.2; done
    if [ $OK -eq 3 ]; then
      TRY=$((TRY+1)); [ $((SECONDS-T0)) -gt 8 ] && echo "[gpu_run] start $TRY after $((SECONDS-T0)) s"
      setsid "$@" 7>&- 8>&- & P=$!; trap 'kill -TERM -- -$P 2>/dev/null; sleep 1; kill -KILL -- -$P 2>/dev/null; exit 143' TERM INT; LOW=0
      while kill -0 $P 2>/dev/null; do
        sleep .3; [ "$(free)" -lt $GUARD ] && LOW=$((LOW+1)) || LOW=0
        if [ $LOW -ge 3 ]; then echo "[gpu_run] GPU almost full, stopping my own job (start $TRY)"; kill -KILL -- -$P 2>/dev/null; wait $P 2>/dev/null; LOW=-1; break; fi
      done
      if [ $LOW -ne -1 ]; then wait $P; exit $?; fi
      [ $TRY -ge 3 ] && { echo "[gpu_run] stopped 3 times, giving up"; exit 76; }
      flock -u $FD; sleep 20
    else flock -u $FD; fi
  fi
  [ $((SECONDS-T0)) -ge "$WAIT" ] && { echo "[gpu_run] gave up after ${WAIT}s: slots busy or only ${FREE} MiB free, needed ${NEED}"; exit 75; }
  [ $TOLD -eq 0 ] && [ $((SECONDS-T0)) -gt 8 ] && { TOLD=1; echo "[gpu_run] waiting: $(free) of $TOTAL MiB free, $NEED needed$([ $FD -eq 0 ] && echo ', both slots busy'), at most ${WAIT} s"; }
  sleep $((1 + RANDOM % 3))
done
