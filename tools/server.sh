#!/bin/bash
# server.sh - Nibbler as a permanent server on a machine with a CMP 170HX: two models, one at a time on the card.
#   tools/server.sh build [qwen4|flash]     builds the server program (both when none is named) and puts it into server/bin/
#   tools/server.sh start <qwen4|flash> [<size>] [--ctx-max <size>] [--localhost] [--api-key <key>] [-- <more options of nibbler>]
#                                           in the background; replaces the one that runs, and is remembered
#   tools/server.sh start auto [<size>] [--ctx-max <size>] [--localhost] [--api-key <key>] [-- <more options>]
#                                           both models at one address: each request's "model" decides, and the card changes over
#                                           (tools/router.py; 20 to 90 s when the other one is asked for)
#        <size> | --ctx-min <size>          the context at the start (8k); a size is tokens or 8k, 16k ... 256k (k = 1024)
#        --ctx-max <size> | --fixed         how far it may grow when a conversation reaches its end (256k), or not at all;
#                                           qwen4 takes up to 512k, flash 256k. --grow-to is the older name of --ctx-max
#        --max-time <seconds> | --max-tokens <n>   the longest wait for an answer, and the longest answer: at either the client gets
#                                           what was written so far and an error code (none unless given; 0 takes it back)
#        --lan | --localhost                who may connect: every machine in the network (unless given), or only this one
#        --api-key <key> | --no-api-key     requests must carry "Authorization: Bearer <key>", or none is asked for (unless given)
#   tools/server.sh start                   the remembered one again
#   tools/server.sh stop | restart | status
#   tools/server.sh log                     follows the server's log (Ctrl+C ends only the watching)
#   tools/server.sh plan                    what a start would take of the card and the RAM; starts nothing
#   tools/server.sh print                   the server's command line; starts nothing
#   tools/server.sh autostart on|off        with the machine, as a systemd user service (one file in ~/.config/systemd/user)
#   tools/server.sh run                     in this terminal (what the service calls)
#
# A conversation that reaches the end of the context doubles it, 8k -> 16k -> ... -> 256k, while 4 GiB of the RAM stay free.
# Flash-Next: up to 64k the conversations' 2 GiB of the card are enough. For 128k and 256k experts leave the card, so it writes
# slower from then on, until the next start. Started with more than 72k it gives the conversations that room at once.
# Without --localhost and without --api-key everybody in the network can use the server. A key is kept in server/api-key (only you can
# read it) and remembered like the other settings; naming a model in a start begins again without one.
# Settings are lines NAME=value in server/server.conf: MODEL CTX GROW MAX_TIME MAX_TOKENS HOST (0.0.0.0 or 127.0.0.1) KEY (on or off) PORT SLOTS MORE, and for auto
# ALIASES: other names for the models, such as claude-*=flash,gpt-*=qwen4 (without it an unknown name is an error). Models folder: NIBBLER_MODELS, else MODELS there,
# else the one of the installation, else /mnt/1tbm2ssd/NibblerModels. No root; the NVIDIA driver is not touched.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
home=${NIBBLER_SERVER_HOME:-$root/server}
conf=$home/server.conf unit=nibbler-server.service
unit_file=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit
die() { echo "$*" >&2; exit 1; }
usage() { sed -n '2,31p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

# 8192 or 8k -> 8192
size() {
    [[ $1 =~ ^([0-9]{1,7})([kK]?)$ ]] || die "$1: a size is tokens, such as 8192, or 8k"
    echo $((10#${BASH_REMATCH[1]} * (${#BASH_REMATCH[2]} ? 1024 : 1)))
}

local_only() { [ "$HOST" = 127.0.0.1 ] || [ "$HOST" = localhost ]; }
# the key into the variable key: the one just given, else the one kept; empty when none is asked for
new_key=''
the_key() {
    key=''
    case $KEY in
        on) key=${new_key:-$(cat "$home/api-key" 2> /dev/null || true)}
            [ -n "$key" ] || die "KEY=on, but no key in $home/api-key: start with --api-key <key>" ;;
        off) ;;
        *) die "KEY=$KEY in $conf: on or off" ;;
    esac
}
value() { sed -n "s/^$1=//p" "$conf" 2> /dev/null | tail -n 1 || true; }
settings() {
    MODEL=$(value MODEL) CTX=$(value CTX) GROW=$(value GROW) MAX_TIME=$(value MAX_TIME) MAX_TOKENS=$(value MAX_TOKENS) HOST=$(value HOST) KEY=$(value KEY) PORT=$(value PORT) SLOTS=$(value SLOTS) MORE=$(value MORE) ALIASES=$(value ALIASES) MODELS=${NIBBLER_MODELS:-$(value MODELS)}
    CTX=${CTX:-8192} GROW=${GROW:-262144} MAX_TIME=${MAX_TIME:-0} MAX_TOKENS=${MAX_TOKENS:-0} PORT=${PORT:-8086}
    # settings of before there was KEY: open to the network meant with a key, and it stays so
    if [ -z "$KEY" ]; then KEY=off; if [ -n "$HOST" ] && ! local_only && [ -s "$home/api-key" ]; then KEY=on; fi; fi
    HOST=${HOST:-0.0.0.0}
    if [ -z "$MODELS" ]; then
        MODELS=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1])).get("modelsDir") or "")' "$root/installed/settings.json" 2> /dev/null || true)
        MODELS=${MODELS:-/mnt/1tbm2ssd/NibblerModels}
    fi
}
save() {
    mkdir -p "$home"
    if [ -n "$new_key" ]; then
        (umask 077; : > "$home/api-key.new"; chmod 600 "$home/api-key.new"; printf '%s\n' "$new_key" > "$home/api-key.new")
        mv -f -- "$home/api-key.new" "$home/api-key"
    fi
    { echo '# written by tools/server.sh start; change it and run tools/server.sh restart'
      printf '%s=%s\n' MODEL "$MODEL" CTX "$CTX" GROW "$GROW" MAX_TIME "$MAX_TIME" MAX_TOKENS "$MAX_TOKENS" HOST "$HOST" KEY "$KEY" PORT "$PORT" SLOTS "$SLOTS" MORE "$MORE" ALIASES "$ALIASES" MODELS "$MODELS"; } > "$conf.new"
    mv -f -- "$conf.new" "$conf"
}

# the server's command line into the array cmd
command_line() {
    local most
    if [ "$MODEL" = auto ]; then auto_line; return; fi
    case $MODEL in
        qwen4) slots=${SLOTS:-8} most=524288 ;;
        flash) slots=${SLOTS:-4} most=262144 ;;      # max_position_embeddings of its config.json: beyond it the answers get worse
        '') die 'Which model? tools/server.sh start <qwen4|flash|auto>' ;;
        *) die "MODEL=$MODEL: qwen4, flash or auto" ;;
    esac
    [[ $CTX =~ ^[0-9]+$ ]] && [ "$CTX" -ge 4096 ] && [ "$CTX" -le "$most" ] || die "context $CTX: 4096 to $most tokens for $MODEL"
    CTX=$((CTX / 256 * 256))
    cmd=("$home/bin/nibbler-$MODEL" --models "$MODELS" --host "$HOST" --port "$PORT" --ctx "$CTX" --slots "$slots")
    if [ "$MODEL" = flash ] && [ "$CTX" -gt 73728 ]; then
        # Left alone, the server gives the conversations 4 GiB at most, which is 151,808 tokens: a longer context would be cut to that.
        # 28,288 bytes per token, 13 pages of 256 tokens to spare; rounded up to 0.1 GiB. What it drops goes to 8 GiB of RAM
        local tenths=$((((CTX + 13 * 256) * 28288 * 10 + 1073741823) / 1073741824))
        cmd+=(--kv-gib "$((tenths / 10)).$((tenths % 10))" --host-cache-gib 8)
    fi
    [[ $GROW =~ ^[0-9]+$ ]] && [ "$GROW" -le 524288 ] || die "the largest context, $GROW: 0 (fixed) or up to 524288 tokens"
    local grow=$((GROW < most ? GROW : most))
    [ "$GROW" -le "$most" ] || echo "$MODEL: the context grows to $most at most, the longest text this model is made for" >&2
    if [ "$grow" -gt "$CTX" ]; then cmd+=(--ctx-max "$((grow / 256 * 256))"); fi
    [[ $MAX_TIME =~ ^[0-9]+([.][0-9]+)?$ ]] || die "MAX_TIME=$MAX_TIME: seconds, 0 for no limit"
    [[ $MAX_TOKENS =~ ^[0-9]{1,9}$ ]] || die "MAX_TOKENS=$MAX_TOKENS: tokens, 0 for no limit"
    if [[ $MAX_TIME =~ [1-9] ]]; then cmd+=(--max-time "$MAX_TIME"); fi
    if [[ $MAX_TOKENS =~ [1-9] ]]; then cmd+=(--max-tokens "$MAX_TOKENS"); fi
    the_key
    if [ -n "$key" ]; then cmd+=(--api-key "$key"); fi      # for auto inside as well: the router passes requests on as they came
    local more=()
    read -r -a more <<< "$MORE" || true
    cmd+=("${more[@]}")
}
# auto: the router at HOST:PORT; the model's own server behind it, on this machine only and one port further
auto_line() {
    command -v python3 > /dev/null || die 'start auto needs python3'
    local host=$HOST port=$PORT m router a list=() open=()
    local_only || open=(--allowed-host host.docker.internal)      # what a container calls this machine; a server open to the network knows it by itself
    router=(python3 -B -I "$root/tools/router.py" --host "$host" --port "$port" --backend-port "$((port + 1))" --state "$home/router-model")
    for m in qwen4 flash; do
        MODEL=$m HOST=127.0.0.1 PORT=$((port + 1))
        command_line
        cmd+=("${open[@]}")
        router+=(--backend "$m=$(printf '%q ' "${cmd[@]}")")
    done
    MODEL=auto HOST=$host PORT=$port
    if [ "$KEY" = on ]; then router+=(--key-file "$home/api-key"); fi
    IFS=, read -r -a list <<< "$ALIASES" || true
    for a in "${list[@]}"; do router+=(--alias "$a"); done
    cmd=("${router[@]}")
}
check_files() {
    if [ "$MODEL" = auto ]; then
        local m
        for m in qwen4 flash; do MODEL=$m; check_files; done
        MODEL=auto
        return
    fi
    [ -x "$home/bin/nibbler-$MODEL" ] || die "The program is not built yet: tools/server.sh build $MODEL"
    local f=$MODELS/qwen4-nvfp4 what='installer/linux/install.sh --checkpoint radixark --models-dir <folder>'
    if [ "$MODEL" = flash ]; then f=$MODELS/qwen3.8-flash-next-nvfp4 what='tools/flash-next.sh model nvfp4, then tools/flash-next.sh drafter'; fi
    [ -f "$f/config.json" ] || die "No model in $f. It is fetched with: $what"
}

unit_there() { [ -f "$unit_file" ] && grep -qF "$root/tools/server.sh" "$unit_file" && systemctl --user show-environment > /dev/null 2>&1; }
# the process of the server this script started (auto: the router, whose command line names the programs); nothing when none runs. The program's path is checked: a pid can be given away again
running() {
    local p=''
    if unit_there; then p=$(systemctl --user show -p MainPID --value "$unit" 2> /dev/null); [ "$p" != 0 ] || p=''; fi
    [ -n "$p" ] || p=$(cat "$home/pid" 2> /dev/null || true)
    [[ $p =~ ^[0-9]+$ ]] && { tr '\0' ' ' < "/proc/$p/cmdline"; } 2> /dev/null | grep -F "$home/bin/nibbler-" > /dev/null && echo "$p"
}
stop() {
    local p i
    p=$(running) || { echo 'No server of this script runs.'; return 0; }
    if unit_there && [ "$(systemctl --user show -p MainPID --value "$unit")" = "$p" ]; then systemctl --user stop "$unit"; else kill -TERM "$p"; fi
    for ((i = 0; i < 60; i++)); do kill -0 "$p" 2> /dev/null || { echo "stopped (process $p)"; return 0; }; sleep 1; done
    die "Process $p did not end within 60 s. To end it at once: kill -KILL $p"
}
where() { local h=$HOST; [ "$h" != 0.0.0.0 ] || h=127.0.0.1; echo "http://$h:$PORT"; }
# who can use the server, in words
access() {
    local a at=''
    if local_only; then echo 'For this machine only'
    else
        if [ "$HOST" = 0.0.0.0 ]; then      # without the bridges of Docker and the like
            for a in $(ip -o -4 addr show scope global 2> /dev/null | awk '$2 !~ /^(docker|br-|veth|virbr)/ { sub("/.*", "", $4); print $4 }' || true); do at+=" http://$a:$PORT/v1"; done
        else at=" http://$HOST:$PORT/v1"; fi
        echo "Open to the network:${at:- port $PORT}"
    fi
    if [ "$KEY" = on ]; then echo "It asks for the key in $home/api-key (Authorization: Bearer <key>)"
    elif local_only; then echo 'It asks for no key'
    else echo 'It asks for no key: everybody in the network can use it. To change that: --api-key <key> or --localhost'; fi
}
start() {
    command_line; check_files
    running > /dev/null && stop
    if [ "$MODEL" = auto ] && [ -n "$(ss -Hltn "sport = :$((PORT + 1))" 2> /dev/null || true)" ]; then die "Port $((PORT + 1)) is in use by another program; auto needs it beside $PORT. Another pair: PORT=<number> in $conf"; fi
    if [ -n "$(ss -Hltn "sport = :$PORT" 2> /dev/null || true)" ]; then die "Port $PORT is in use by another program. Another one: PORT=<number> in $conf"; fi
    local used i
    for ((i = 0; i < 15; i++)); do      # the memory of a server that just ended comes back within seconds
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -n 1 | tr -dc 0-9 || true)
        [ "${used:-0}" -gt 1500 ] || break
        sleep 1
    done
    if [ "${used:-0}" -gt 1500 ]; then
        nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2 || true
        die "The card is in use ($used MiB): stop that program first."
    fi
    save
    mkdir -p "$home"
    [ ! -f "$home/server.log" ] || mv -f -- "$home/server.log" "$home/server.log.1"
    if unit_there; then
        systemctl --user reset-failed "$unit" 2> /dev/null || true
        systemctl --user start "$unit"
    else
        setsid nohup "${cmd[@]}" < /dev/null > "$home/server.log" 2>&1 &
        echo $! > "$home/pid"
    fi
    echo "Loading $MODEL, context $CTX (Flash-Next: about 90 s, longer when its files are not in the RAM yet)"
    local t0=$SECONDS
    while [ $((SECONDS - t0)) -lt 1200 ]; do
        if curl -fsS -m 2 -o /dev/null "$(where)/health" 2> /dev/null; then
            echo "Ready after $((SECONDS - t0)) s: $(where)/v1"
            local real; real=$(curl -fsS -m 5 "$(where)/health" 2> /dev/null | grep -o '"max_context":[0-9]*' | tr -dc 0-9 || true)
            if [ -n "$real" ] && [ "$real" -gt "$CTX" ]; then echo "The context grows as needed, to $real tokens with the RAM that is free now"; fi
            if [ -n "$real" ] && [ "$real" -lt "$CTX" ]; then echo "NOTE: the server has room for $real tokens, not $CTX" >&2; fi
            access
            return 0
        fi
        if [ $((SECONDS - t0)) -gt 3 ] && ! running > /dev/null; then break; fi
        sleep 1
    done
    echo "The server did not come up. The end of $home/server.log:" >&2
    tail -n 25 "$home/server.log" >&2
    return 1
}

build() {
    local m parts models=(qwen4 flash)
    [ -z "${1:-}" ] || models=("$1")
    export NIBBLER_GPU=${NIBBLER_GPU:-cmp170hx}      # on Arm, build.sh alone would build for the DGX Spark
    for m in "${models[@]}"; do
        case $m in
            qwen4) bash "$root/build.sh" cmp all nibbler; from=$root/build/cmp/bin/nibbler ;;
            flash)
                parts=$(sed -n "s/^flash_parts='\(.*\)'$/\1/p" "$root/tools/cmp170hx.sh")
                [ -n "$parts" ] || die 'flash_parts is missing in tools/cmp170hx.sh'
                NIBBLER_MODEL=flash-next bash "$root/build.sh" flash "$parts" nibbler; from=$root/build/flash/bin/nibbler ;;
            *) die "build $m: qwen4 or flash" ;;
        esac
        mkdir -p "$home/bin"
        # a copy: later builds and tests do not change the program that serves; one that runs keeps its old file until its next start
        cp -- "$from" "$home/bin/nibbler-$m.new" && mv -f -- "$home/bin/nibbler-$m.new" "$home/bin/nibbler-$m"
        ls -lh "$home/bin/nibbler-$m"
    done
}

autostart() {
    case ${1:-} in
        on)
            command_line; check_files
            [[ $root != *[[:space:]%\\\"]* ]] || die "The project's path must not hold spaces, quotes or percent signs for a service: $root"
            systemctl --user show-environment > /dev/null 2>&1 || die 'systemctl --user does not answer: log in directly (not through su) and run this again.'
            local was=0; if running > /dev/null; then was=1; stop; fi
            mkdir -p "$(dirname "$unit_file")"
            cat > "$unit_file" <<UNIT
# $unit - written by tools/server.sh autostart on; "autostart off" removes it
[Unit]
Description=Nibbler server on the CMP 170HX
StartLimitIntervalSec=300
StartLimitBurst=5

[Service]
Type=exec
ExecStart=/bin/bash $root/tools/server.sh run
StandardOutput=append:$home/server.log
StandardError=append:$home/server.log
KillSignal=SIGTERM
TimeoutStopSec=60
LimitMEMLOCK=infinity
Restart=on-failure
RestartSec=15
RestartPreventExitStatus=1 2

[Install]
WantedBy=default.target
UNIT
            systemctl --user daemon-reload; systemctl --user enable "$unit"
            echo 'The server starts with your session. To start it with the machine, before anybody logs in, once: sudo loginctl enable-linger '"$(id -un)"
            if [ $was = 1 ]; then start; else echo 'Now: tools/server.sh start'; fi ;;
        off)
            [ -f "$unit_file" ] || { echo 'It is off already.'; return 0; }
            grep -qF "$root/tools/server.sh" "$unit_file" || die "$unit_file belongs to another folder; left as it is."
            systemctl --user disable --now "$unit" || true
            rm -f -- "$unit_file"; systemctl --user daemon-reload || true
            echo 'off; the server is stopped' ;;
        *) usage ;;
    esac
}

settings
case ${1:-} in
    build) build "${2:-}" ;;
    start | print | plan)
        what=$1; shift
        case ${1:-} in qwen4 | flash | auto) MODEL=$1 CTX=8192 GROW=262144 MAX_TIME=0 MAX_TOKENS=0 SLOTS='' MORE='' HOST=0.0.0.0 KEY=off; shift ;; esac
        most_given=''
        while [ $# -gt 0 ]; do
            case $1 in
                --fixed) GROW=0 most_given='' ;;
                --ctx-min) [ -n "${2:-}" ] || usage; CTX=$(size "$2"); shift ;;
                --ctx-max | --grow-to) [ -n "${2:-}" ] || usage; GROW=$(size "$2") most_given=1; shift ;;
                --max-time) [[ ${2:-} =~ ^[0-9]+([.][0-9]+)?$ ]] || usage; MAX_TIME=$2; shift ;;
                --max-tokens) [[ ${2:-} =~ ^[0-9]{1,9}$ ]] || usage; MAX_TOKENS=$2; shift ;;
                --lan) HOST=0.0.0.0 ;;
                --localhost) HOST=127.0.0.1 ;;
                --api-key)      # one word of plain characters: a header carries it
                    (LC_ALL=C; [[ ${2:-} =~ ^[!-~]{1,512}$ && $2 != -* ]]) || die '--api-key <key>: letters, digits and signs without spaces, not beginning with "-"'
                    new_key=$2 KEY=on; shift ;;
                --no-api-key) new_key='' KEY=off ;;
                --) shift; MORE=$*; break ;;
                [0-9]*) CTX=$(size "$1") ;;
                *) usage ;;
            esac
            shift
        done
        [ -z "$most_given" ] || [ "$GROW" -ge "$CTX" ] || die "the largest context ($GROW) is smaller than the one at the start ($CTX)"
        case $what in
            start) start ;;
            print) command_line; printf '%q ' "${cmd[@]}"; echo ;;
            plan) [ "$MODEL" != auto ] || die 'plan takes one model: tools/server.sh plan <qwen4|flash> [<size>]'; command_line; check_files; "${cmd[@]}" --plan ;;
        esac ;;
    stop) stop ;;
    restart) start ;;
    run) command_line; check_files; exec "${cmd[@]}" ;;
    running) running > /dev/null ;;
    status)
        if p=$(running); then
            echo "$MODEL, context $CTX, process $p, $(where)/v1: $(curl -fsS -m 5 "$(where)/health" 2> /dev/null || echo 'still loading')"
            access
            nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader 2> /dev/null || true
        else echo 'not running'; exit 3; fi ;;
    log) tail -n 40 -F "$home/server.log" ;;
    autostart) autostart "${2:-}" ;;
    *) usage ;;
esac
