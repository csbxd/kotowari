#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
d=${1:-bench-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$(dirname "$d")"
mkdir "$d"
sha256sum build/kotowari tests/{100000,1048576}.bin > "$d/inputs.sha256"
gpu_events() {
    dmesg | awk 'tolower($0) ~ /xid|out of memory|oom.kill|fallen off the bus/'
}
gpu_events > "$d/dmesg.start"
nvidia-smi > "$d/smi.start"
cat checks/short.in > "$d/jobs"
printf 'tests/100000.bin 64 2 0 -\ntests/1048576.bin 128 2 0 -\n' >> "$d/jobs"
SWEEP_LONG=1 FULL_BENCH=1 ./build/kotowari 1048576 "${CHUNK:-8192}" 0 1 "${DRAFT:-1}" < "$d/jobs" > "$d/ids" 2> "$d/run.log" &
pid=$!
(
while kill -0 "$pid" 2>/dev/null; do
   date +%s
   nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks.mem --format=csv,noheader,nounits
   awk '/MemAvailable:|SwapFree:/{print $1,$2}' /proc/meminfo
   awk '/VmRSS:|VmHWM:/{print $1,$2}' "/proc/$pid/status" 2>/dev/null || :
   sleep 2
done
) > "$d/stats" &
monitor=$!
rc=0
wait $pid || rc=$?
wait "$monitor" || :
gpu_events > "$d/dmesg.end"
nvidia-smi > "$d/smi.end"
refenv/bin/python -m checks.read "$d/ids" > "$d/text"
echo "$rc" > "$d/rc"
if [ "$rc" -eq 0 ]; then refenv/bin/python -m checks.assess "$d"; fi
exit "$rc"
