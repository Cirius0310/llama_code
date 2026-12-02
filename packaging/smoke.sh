#!/bin/bash
# Smoke test of an installed Llama Code: `--version`, `doctor`, then the app on a
# private X display (Xvfb), checked through its automation bridge (the page has
# the sidebar and the composer, and offers llama.cpp) and on screen (painted). CI runs it on each
# distribution after installing the package (.github/workflows/release.yml); it
# works locally too, with nothing written outside a temporary folder:
#
#   packaging/smoke.sh [path/to/llama-code] [screenshot.png]
#
# Needs Xvfb, curl and ImageMagick (`import` and `identify`, to check that the
# window is painted and for the screenshot).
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
case "$OUT" in
    *"llama.cpp isn't installed yet"*) echo "OK: the page is there and offers llama.cpp: $OUT" ;;
    *) echo "FAIL: the window didn't show what it should (got: $OUT)"; cat "$WORK/app.log"; exit 1 ;;
esac

# The page being there isn't the window being painted: wait until the screen has
# more than a few colors (text and icons), up to 20 s.
if command -v import >/dev/null && command -v identify >/dev/null; then
    COLORS=0
    for _ in $(seq 40); do
        import -display ":$N" -window root "$WORK/shot.png" 2>/dev/null || true
        COLORS=$(identify -format %k "$WORK/shot.png" 2>/dev/null || echo 0)
        [ "$COLORS" -gt 50 ] && break
        sleep 0.5
    done
    [ -n "$SHOT" ] && cp "$WORK/shot.png" "$SHOT"
    if [ "$COLORS" -le 50 ]; then
        echo "FAIL: the window stays blank ($COLORS colors on screen)"; cat "$WORK/app.log"; exit 1
    fi
    echo "OK: the window is painted ($COLORS colors on screen)"
else
    echo "(no ImageMagick: the painting isn't checked)"
fi
