#!/bin/bash
# Smoke test of an installed Llama Code: `--version`, `doctor`, then the app on a
# private X display (Xvfb), checked through its automation bridge: the window
# draws the sidebar and the composer, and offers llama.cpp. CI runs it on each
# distribution after installing the package (.github/workflows/release.yml); it
# works locally too, with nothing written outside a temporary folder:
#
#   packaging/smoke.sh [path/to/llama-code] [screenshot.png]
#
# Needs Xvfb and curl (and ImageMagick's `import` for the screenshot).
set -euo pipefail
BIN=${1:-llama-code}
SHOT=${2:-}
WORK=$(mktemp -d)
XPID=""
APP=""
cleanup() {
    [ -n "$APP" ] && kill "$APP" 2>/dev/null || true
    [ -n "$XPID" ] && kill "$XPID" 2>/dev/null || true
    rm -rf "$WORK"
}
trap cleanup EXIT

# Everything the app writes goes to the temporary folder.
export LLAMA_CODE_CONFIG_DIR=$WORK/config LLAMA_CODE_DATA_DIR=$WORK/data
export LLAMA_CODE_SESSIONS_DIR=$WORK/sessions LLAMA_CODE_STRATA_DIR=$WORK/strata
export LLAMA_CODE_BROWSER_DIR=$WORK/browser LLAMA_CODE_NATIVE_HOSTS_DIR=$WORK/hosts
export LLAMA_CODE_CHROME_SOCKET=$WORK/chrome.sock LLAMA_CODE_NO_KWIN=1
export LLAMA_CODE_AUTOMATION_PORT=0 LLAMA_CODE_AUTOMATION_PORT_FILE=$WORK/port
mkdir -p "$WORK/config"
# No update check (no network needed), pages in the app's own Chrome.
printf 'check_updates_on_launch = false\nweb_browser = "separate"\n' > "$WORK/config/config.toml"

"$BIN" --version
"$BIN" doctor || echo "(doctor says something needed is missing)"

# A free display number.
N=$((100 + RANDOM % 800))
while [ -e "/tmp/.X$N-lock" ]; do N=$((N + 1)); done
Xvfb ":$N" -screen 0 1600x1000x24 -nolisten tcp >"$WORK/xvfb.log" 2>&1 &
XPID=$!
for _ in $(seq 50); do [ -e "/tmp/.X11-unix/X$N" ] && break; sleep 0.1; done

env -u WAYLAND_DISPLAY DISPLAY=":$N" GDK_BACKEND=x11 NO_AT_BRIDGE=1 "$BIN" >"$WORK/app.log" 2>&1 &
APP=$!
for _ in $(seq 300); do [ -s "$WORK/port" ] && break; sleep 0.1; done
if [ ! -s "$WORK/port" ]; then
    echo "FAIL: the app didn't start its automation bridge"; cat "$WORK/app.log"; exit 1
fi
PORT=$(cat "$WORK/port")

# The page is drawn: sidebar, composer, and the llama.cpp banner.
CHECK="return !!document.querySelector('.sidebar') && !!document.querySelector('.composer') && (document.querySelector('.strip')?.textContent ?? '')"
OUT=""
for _ in $(seq 120); do
    OUT=$(curl -s -X POST --data "$CHECK" "http://127.0.0.1:$PORT/eval" || true)
    case "$OUT" in *llama.cpp*) break ;; esac
    sleep 0.5
done
if [ -n "$SHOT" ] && command -v import >/dev/null; then
    import -display ":$N" -window root "$SHOT" || true
fi
case "$OUT" in
    *"llama.cpp isn't installed yet"*) echo "OK: the window is drawn and offers llama.cpp: $OUT" ;;
    *) echo "FAIL: the window didn't show what it should (got: $OUT)"; cat "$WORK/app.log"; exit 1 ;;
esac
