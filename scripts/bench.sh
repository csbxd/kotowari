#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
chunk=${CHUNK:-8192}
case "$chunk" in
    4096|8192) ;;
    *) echo 'The full-prefill replay needs an aligned chunk of 4096 or 8192.' >&2; exit 2 ;;
esac
export LINK_TILE=${LINK_TILE:-1024} DRAFT_WIDTH=${DRAFT_WIDTH:-8}
exclusive=${KOTOWARI_BENCH_EXCLUSIVE:-1}
other_clients() {
    nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits |
        awk -v own="$1" 'NF && $1 != own {seen[$1]=1} END {print length(seen)}'
}
if [[ "$exclusive" == 1 && $(other_clients 0) != 0 ]]; then
    echo 'GPU compute clients still active. Use KOTOWARI_BENCH_EXCLUSIVE=0 only for shared-load measurements.' >&2
    exit 1
fi
group="/sys/fs/cgroup$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)"
d=${1:-bench-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$(dirname "$d")"
mkdir "$d"
printf '%s\n' "chunk=$chunk" "link_tile=$LINK_TILE" "draft_width=$DRAFT_WIDTH" \
    "exclusive=$exclusive" > "$d/settings"
sha256sum build/kotowari tests/{code,zh,reason,short,100000,1048576}.bin > "$d/inputs.sha256"
gpu_events() {
    dmesg | awk 'tolower($0) ~ /xid|out of memory|oom.kill|fallen off the bus/'
}
gpu_events > "$d/dmesg.start"
nvidia-smi > "$d/smi.start"
cat checks/short.in > "$d/jobs"
printf 'tests/100000.bin 64 2 0 -\ntests/1048576.bin 128 2 0 -\n' >> "$d/jobs"
SWEEP_LONG=1 FULL_BENCH=1 ./build/kotowari 1048576 "$chunk" 0 1 1 < "$d/jobs" > "$d/ids" 2> "$d/run.log" &
pid=$!
(
while kill -0 "$pid" 2>/dev/null; do
   date +%s
   nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks.mem --format=csv,noheader,nounits
   others=$(other_clients "$pid")
   echo "OtherGpuClients: $others"
   awk '/MemAvailable:|SwapFree:/{print $1,$2}' /proc/meminfo
   awk '/VmRSS:|VmHWM:/{print $1,$2}' "/proc/$pid/status" 2>/dev/null || :
   sleep 2
done
) > "$d/stats" &
monitor=$!
rc=0
wait "$pid" || rc=$?
wait "$monitor" || rc=1
if [[ -r "$group/memory.peak" ]]; then
    cat "$group/memory.peak" > "$d/cgroup.peak"
    cat "$group/memory.events" > "$d/cgroup.events"
fi
gpu_events > "$d/dmesg.end"
nvidia-smi > "$d/smi.end"
refenv/bin/python -m checks.read "$d/ids" > "$d/text"
echo "$rc" > "$d/rc"
if [ "$rc" -eq 0 ]; then refenv/bin/python -m checks.assess "$d"; fi
exit "$rc"
