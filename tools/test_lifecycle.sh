#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Exercise the lifecycle functions with no real daemon, signals or hardware.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export TRIM_APPDEST="$tmp" TRIM_PKGVAR="$tmp/var" TRIM_PKGETC="$tmp/etc"
mkdir -p "$tmp/server"
touch "$tmp/server/fancontrold.py"
sed '/^case /,$d' "$root/package/cmd/main" > "$tmp/functions"
source "$tmp/functions"

alive=0
pending=0
restores=0
leftover_pids() { if (( alive )); then echo 42; fi; }
check_process() { (( alive )); }
kill() {
    case "$1" in
        -TERM) pending=3 ;;
        -KILL) alive=0 ;;
    esac
}
sleep() {
    if (( pending )); then
        pending=$((pending - 1))
        if (( ! pending )); then alive=0; fi
    fi
}
restore_bios() {
    if (( alive )); then echo 'restore before process exit' >&2; exit 1; fi
    restores=$((restores+1))
    rm -f "$PKGVAR/fan-ownership.json"
}
nohup() { :; }

# Idle stop must leave unowned channels alone.
stop_process
[[ $restores == 0 ]] || exit 1
# A status query after a crash must not lose the recovery record.
echo 42 > "$PID_FILE"
touch "$PKGVAR/fan-ownership.json"
if status; then exit 1; fi
stop_process
[[ $restores == 1 ]] || exit 1
[[ ! -f "$PID_FILE" ]] || exit 1
# With an untracked process wait for shutdown before recovery.
alive=1
touch "$PKGVAR/fan-ownership.json"
stop_process
[[ $alive == 0 && $restores == 2 ]] || exit 1
# A startup timeout must reap the new child, and remove both markers.
alive=1
leftover_pids() { :; }
if start_process; then exit 1; fi
[[ $alive == 0 ]] || exit 1
[[ ! -e "$PID_FILE" && ! -e "$SOCKET" ]] || exit 1
# A stuck process or failed recovery must leave evidence for a later retry.
# A child may still have a PID even though its command line is gone.
alive=0
waits=0
sleep() { waits=$((waits+1)); }
if start_process; then exit 1; fi
[[ $waits -le 2 && ! -e "$PID_FILE" ]] || exit 1

alive=1
kill() { :; }
echo 42 > "$PID_FILE"
touch "$PKGVAR/fan-ownership.json"
if stop_process; then exit 1; fi
[[ -f "$PID_FILE" && -f "$PKGVAR/fan-ownership.json" ]] || exit 1
alive=0
restore_bios() { return 1; }
if stop_process; then exit 1; fi
[[ -f "$PKGVAR/fan-ownership.json" ]] || exit 1
# On fnOS, race two real callbacks against an isolated, inert socket server.
if [[ -r /proc/self/cmdline ]]; then
    rm -f "$PKGVAR/fan-ownership.json"
    cat > "$DAEMON" <<'PYTHON'
import os, socket, time
from pathlib import Path
root = Path(os.environ["TRIM_APPDEST"])
with (root / "started").open("a") as handle:
    print(os.getpid(), file=handle)
time.sleep(0.3)
sock = socket.socket(socket.AF_UNIX)
sock.bind(str(root / "app.sock"))
while root.exists():
    time.sleep(0.1)
PYTHON
    bash "$root/package/cmd/main" start &
    first=$!
    bash "$root/package/cmd/main" start &
    second=$!
    result=0
    wait "$first" || result=1
    wait "$second" || result=1
    bash "$root/package/cmd/main" stop
    [[ $result == 0 && $(wc -l < "$tmp/started") -eq 1 ]] || exit 1
    echo 'Concurrent lifecycle checks passed'
fi
echo 'Lifecycle checks passed'
