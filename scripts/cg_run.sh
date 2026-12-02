#!/usr/bin/env bash
# Minimal cgroup runner (bash only): the parent maps no Python/numpy/onnxruntime pages, so every page the
# child touches - shared libraries included - is charged to the child's cgroup.
# usage: cg_run.sh <limit_bytes> <tag> -- <command...>    prints: status peak_bytes failcnt
set -u
LIMIT=$1; TAG=$2; shift 3
CG=/sys/fs/cgroup/memory/ctrlf_strict_$TAG
[ -d "$CG" ] && rmdir "$CG"
mkdir "$CG"; echo "$LIMIT" > "$CG/memory.limit_in_bytes"; echo "$LIMIT" > "$CG/memory.memsw.limit_in_bytes" 2>/dev/null; echo 0 > "$CG/memory.swappiness"
sync; echo 3 > /proc/sys/vm/drop_caches
( echo $BASHPID > "$CG/cgroup.procs"; exec "$@" ) >/dev/null 2>/tmp/cg_run_err_$TAG
RC=$?
PEAK=$(cat "$CG/memory.max_usage_in_bytes"); FAIL=$(cat "$CG/memory.failcnt")
OOM=$(grep -c "oom_kill 1" "$CG/memory.oom_control")
STATUS=ok; [ $RC -ne 0 ] && STATUS=error; [ "$OOM" -ge 1 ] || [ $RC -eq 137 ] && STATUS=oom
sleep 0.2; rmdir "$CG" 2>/dev/null
echo "$STATUS $PEAK $FAIL"
