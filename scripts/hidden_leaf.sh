#!/usr/bin/env bash
# Task "hidden_old_leaf": everything that depends on the plant files, again with one command after the plants were rebuilt.
#   bash scripts/hidden_leaf.sh table [k ...]      all 25 hidden leaves (or the k-th ones, numbers: .venv/bin/python tests/table_hidden.py --list): searches every missing plan, measures two hands part, two hands bunch, one hand
#                                                  with 24 identical and 24 random plants (and 24 random ones with simulated trusses) -> docs/hidden_leaf_results.md, tests/hidden_results.json.
#                                                  25 leaves took about 14 h (searches, stored plans are not searched again) + 3 h (measurement)
#   bash scripts/hidden_leaf.sh search [k ...]     scripted motions (plans) for the k-th hidden leaf of plan_hidden.auto_targets (default 0 2 4 5: middle, inner, high, inner; 1 = between two plants, 3 = under): two hands and one hand -> tests/hidden_plans.json
#   bash scripts/hidden_leaf.sh test [k ...]       tests/test_hidden.py for the same leaves, camera check, tests/test_removal.py, tests/test_reward.py
#   bash scripts/hidden_leaf.sh demo               picture sequences "part" and "bunch" -> docs/img/removal (DEMO_PLANTS, DEMO_ORGAN choose another leaf)
#   bash scripts/hidden_leaf.sh bench              speed and memory for 16, 64, 128 environments, and with simulated fruit trusses
#   bash scripts/hidden_leaf.sh all
# Logs in ${LOG:-/tmp/sfs/hidden}. One GPU job at a time, all through scripts/gpu_run.sh. A plan belongs to the content of the plant files (hash); old ones are ignored.
cd "$(dirname "$0")/.."; LOG=${LOG:-/tmp/sfs/hidden}; mkdir -p "$LOG" 2>/dev/null && [ -w "$LOG" ] || { LOG=/tmp/sfs_$(id -u)/hidden; mkdir -p "$LOG"; }; W=${1:-help}; shift; K=${*:-0 2 4 5}
job() {  # job <name> <prefix> <MiB> <script> [args]: a second and third start only when Kit itself crashed before the script began
  local n=$1 p=$2 m=$3; shift 3
  for _ in 1 2 3; do
    timeout ${LIMIT:-1500} bash scripts/gpu_run.sh -m "$m" -w 900 bash run.sh py "$@" > "$LOG/$n.log" 2>&1
    grep -aq "Segmentation fault" "$LOG/$n.log" && ! grep -aq "^\[$p\]" "$LOG/$n.log" && { sleep 5; continue; }; break
  done
  echo "== $n: $*"; grep -a "^\[$p\]" "$LOG/$n.log" | cut -c1-700
}
search() { for k in $K; do for m in part bunch one; do LIMIT=3000 job "search_${k}_$m" search 5500 sfgym/search_hidden.py --target "$k" --modes $m; done; done; }                       # 8 to 16 min per mode with two hands, 2 to 5 min with one
tests() {
  for k in $K; do job "test_$k" test 5500 tests/test_hidden.py --target "$k"; job "test_one_$k" test 5500 tests/test_hidden.py --target "$k" --hands 1 --only plans; done
  job test_part3 test 5500 tests/test_hidden.py --plants plant_04_lod1 --organ old_leaf_51 --only plans --modes part      # one more leaf for the sweep
  job test_camera test 6500 tests/test_hidden.py --target 0 --hands 1 --envs 10 --camera; job test_camera2 test 6500 tests/test_hidden.py --target 2 --hands 1 --envs 10 --camera; job test_mixed test 5500 tests/test_hidden.py --variants plant_05_lod1,plant_07_lod1,plant_12_lod1,plant_02_lod1 --only mixed; job test_removal test 5500 tests/test_removal.py
  P8="--plants plant_08_lod1 --organ old_leaf_51"; job test_reward reward 5500 tests/test_reward.py $P8; job test_reward_one reward 5500 tests/test_reward.py $P8 --mode one; for t in old_leaf runner fruit; do job "test_reward_$t" reward 5500 tests/test_reward.py --task $t; done       # reward and hands in fruits, all four tasks
}
demo() {
  local P=${DEMO_PLANTS:-plant_16_lod1,plant_08_lod1,plant_17_lod1} O=${DEMO_ORGAN:-plant_08_lod1/old_leaf_51} m; D="--plants $P --organ $O"
  for m in part bunch; do env -u PYTHONPATH -u PYTHONHOME .venv/bin/python tests/table_hidden.py --has "$P/$O/$m" || LIMIT=3000 job "demo_search_$m" search 6000 sfgym/search_hidden.py $D --modes $m --envs 128 --n_cover 24; done       # 10 min each, only when the plan is missing
  job demo demo 5500 sfgym/demo_hidden.py $D --modes part --out "$LOG/seq"; job demo_bunch demo 5500 sfgym/demo_hidden.py $D --modes bunch --out "$LOG/seq"
  job frames_part frames 7000 sfgym/render_frames.py --rec "$LOG/seq/part.npz" --out docs/img/removal --res 1600x900 --spp 256 --cam="${CAM_PART:-.34,-.58,.32;.02,-.05,.035;42}"
  job frames_bunch frames 7000 sfgym/render_frames.py --rec "$LOG/seq/bunch.npz" --out docs/img/removal --res 1600x900 --spp 256 --cam="${CAM_BUNCH:-.05,-.40,.70;.0,-.05,.03;42}"
}
table() {  # numbers of the leaves; a plan that is there and belongs to the plant files is not searched again (delete it in tests/hidden_plans.json for a new search), a measurement is made again
  local T="$LOG/table" all; all=$(env -u PYTHONPATH -u PYTHONHOME .venv/bin/python tests/table_hidden.py --list | cut -d' ' -f1); mkdir -p "$T"
  for k in ${*:-$all}; do
    for m in part bunch one; do env -u PYTHONPATH -u PYTHONHOME .venv/bin/python tests/table_hidden.py --missing $m | grep -qw "$k" && LIMIT=3000 job "search_leaf${k}_$m" search 5500 sfgym/search_hidden.py --leaf "$k" --modes $m
      env -u PYTHONPATH -u PYTHONHOME .venv/bin/python tests/table_hidden.py --missing $m --weak .7 | grep -qw "$k" && LIMIT=3000 job "search_leaf${k}_${m}_again" search 5500 sfgym/search_hidden.py --leaf "$k" --modes $m --seed 1; done                    # clean in less than 70 % of its last test: one more try, the better plan stays
    for h in 2 1; do LIMIT=3000 job "table_${k}_$h" table 5500 tests/table_hidden.py --leaf "$k" --hands $h --parts "$T"; LIMIT=3000 job "table_${k}_${h}_trusses" table 6000 tests/table_hidden.py --leaf "$k" --hands $h --parts "$T" --trusses; done
  done
  env -u PYTHONPATH -u PYTHONHOME .venv/bin/python tests/table_hidden.py --write --parts "$T"
}
bench() { for n in 16 64 128; do job "bench_$n" bench 6500 sfgym/bench.py --envs $n --task hidden_old_leaf --two_hands; job "bench_${n}_cam" bench 9000 sfgym/bench.py --envs $n --task hidden_old_leaf --two_hands --camera; done; job bench_64_trusses bench 6500 sfgym/bench.py --envs 64 --task hidden_old_leaf --two_hands --trusses; }
case $W in table) table "$@" ;; search) search ;; test) tests ;; demo) demo ;; bench) bench ;; all) search; tests; demo; bench ;; *) sed -n 2,11p "$0" ;; esac
