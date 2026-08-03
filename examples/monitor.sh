#!/usr/bin/env bash
# Live resource monitor for the DocExtract container.
# Prints memory/CPU every 2s and reports the PEAK when you stop it (Ctrl+C).
# Uses `docker stats` only — no HTTP calls.

CONTAINER="${1:-docextract-api}"
PEAK_MEM=0
PEAK_CPU=0

to_mib() {
  # "1.946GiB" -> 1992.7 ; "877.3MiB" -> 877.3
  local v="$1"
  case "$v" in
    *GiB) echo "$(echo "${v%GiB}" | awk '{printf "%.1f", $1*1024}')" ;;
    *MiB) echo "${v%MiB}" ;;
    *KiB) echo "$(echo "${v%KiB}" | awk '{printf "%.1f", $1/1024}')" ;;
    *)    echo 0 ;;
  esac
}

report() {
  echo
  echo "==================== PEAK USAGE ===================="
  printf "  Peak memory : %.1f MiB (%.2f GB)\n" "$PEAK_MEM" "$(awk -v m="$PEAK_MEM" 'BEGIN{printf m/1024}')"
  printf "  Peak CPU    : %s%%\n" "$PEAK_CPU"
  echo "===================================================="
  exit 0
}
trap report INT TERM

echo "Monitoring container: $CONTAINER  (Ctrl+C to stop and show peak)"
printf "%-10s %-24s %-10s %-16s\n" "TIME" "MEMORY" "CPU" "NET I/O"

while true; do
  line=$(docker stats "$CONTAINER" --no-stream --format "{{.MemUsage}}|{{.CPUPerc}}|{{.NetIO}}" 2>/dev/null) || { echo "container not running"; exit 1; }
  mem_raw="${line%%|*}"; rest="${line#*|}"
  cpu="${rest%%|*}"; net="${rest#*|}"
  mem_used=$(to_mib "$(echo "$mem_raw" | awk '{print $1}')")

  awk -v a="$mem_used" -v b="$PEAK_MEM" 'BEGIN{exit !(a>b)}' && PEAK_MEM="$mem_used"
  cpu_num="${cpu%\%}"
  awk -v a="$cpu_num" -v b="$PEAK_CPU" 'BEGIN{exit !(a>b)}' && PEAK_CPU="$cpu_num"

  printf "%-10s %-24s %-10s %-16s\n" "$(date +%H:%M:%S)" "$mem_raw" "$cpu" "$net"
  sleep 2
done
