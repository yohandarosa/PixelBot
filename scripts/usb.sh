# Source from a launcher at the repository root. Only close tunnels we own.
tunnels=()
cleanup() {
    for pid in "${tunnels[@]:-}"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
    done
}
trap cleanup EXIT
forward_port() {
    local port="$1" pid log=".local/stream-usb-$1.log"
    if nc -z 127.0.0.1 "$port" 2>/dev/null; then return; fi
    iproxy -s 127.0.0.1 "$port:$port" >"$log" 2>&1 &
    pid=$!
    tunnels+=("$pid")
    sleep 1
    kill -0 "$pid" 2>/dev/null || { cat "$log" >&2; exit 1; }
}
