#!/bin/bash
# update.sh - one command on the machine with the card: fetches the newest source archive, unpacks it over this folder, runs every
# test (tools/cmp170hx.sh check) and sends the report back to where the archive came from.
#   tools/update.sh <user@host:/path/nibbler-cmp170hx-src.tar.gz>    the first time; the address is kept in .update-from
#   tools/update.sh                                                  from then on
#   tools/update.sh --no-send        leaves the report here      --only-fetch      unpacks and stops there
# Nothing is deleted: toolchain/, installed/, build/, cmp-logs/ and llama-swap.yaml are not in the archive. rsync over ssh asks for
# the password twice (archive, report) unless the machine has your key: ssh-copy-id <user@host>.
set -euo pipefail
main() {
    local root from='' send=1 only=0 a try
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    for a in "$@"; do
        case $a in
            --no-send) send=0 ;;
            --only-fetch) only=1 ;;
            -*) sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
            *) from=$a ;;
        esac
    done
    if [ -z "$from" ] && [ -s "$root/.update-from" ]; then from=$(cat "$root/.update-from"); fi
    if [ -z "$from" ]; then echo 'Where from? tools/update.sh <user@host:/path/nibbler-cmp170hx-src.tar.gz>' >&2; exit 2; fi
    exec 8> "$root/.update.lock"
    if ! flock -n 8; then
        echo 'Another update.sh is running here, or was stopped with Ctrl+Z and still waits:' >&2
        ps -eo pid,stat,args | grep '[t]ools/update.sh' | grep -v "^ *$$ " >&2 || true
        echo 'State T: stopped. End it with: kill -KILL -- -<its pid>' >&2
        exit 1
    fi
    local ssh='ssh -o ServerAliveInterval=60' archive=$root/../nibbler-cmp170hx-src.tar.gz
    echo "== fetch $from"
    if ! [ "$from" -ef "$archive" ]; then
        # A dropped connection leaves a part of the file: the next try goes on from there. Never unpacked before it is whole.
        local code
        for try in 1 2 3 4 5; do
            code=0; rsync -aP --timeout=120 -e "$ssh" "$from" "$archive" 8>&- || code=$?
            if [ $code = 0 ]; then break; fi
            if [ $code = 23 ]; then echo "There is no such file, or it may not be read: $from   Nothing was changed." >&2; exit 1; fi
            if [ $code = 20 ]; then exit 130; fi      # Ctrl+C
            if [ $try = 5 ]; then echo 'The archive did not arrive. Nothing was changed.' >&2; exit 1; fi
            echo "Interrupted: try $((try + 1)) of 5"; sleep 3
        done
    fi
    gzip -t "$archive" || { echo 'The archive is damaged: run the command again.' >&2; exit 1; }
    if ! tar -tzf "$archive" | grep -x 'Nibbler/tools/cmp170hx.sh' > /dev/null; then echo "$archive is not Nibbler's source archive." >&2; exit 1; fi
    tar -xzf "$archive" -C "$root" --strip-components=1
    printf '%s\n' "$from" > "$root/.update-from"
    echo "== sources: $(tr '\n' ' ' < "$root/SOURCE_COMMIT")"
    if [ "$only" = 1 ]; then return 0; fi
    local code=0 report
    # The script just unpacked, not a copy that bash read before
    bash "$root/tools/cmp170hx.sh" check 8>&- || code=$?
    report=$(cat "$root/cmp-logs/last-report" 2> /dev/null || true)
    if [ "$send" = 1 ] && [ -f "$report" ]; then
        echo "== send the report to ${from%/*}/"
        # sshd closes a connection whose password does not come in time (two minutes as a rule): one more try, then the command
        local sent=0
        for try in 1 2; do
            if rsync -azP -e "$ssh" "$report" "${from%/*}/"; then sent=1; break; fi
            if [ $try = 1 ]; then echo 'Not sent (no password in time, or the connection was lost). Once more:' >&2; fi
        done
        if [ $sent = 0 ]; then
            { echo; echo 'The report was not sent. It is kept here; send it whenever you like with:'; echo
              printf '  rsync -azP %q %q\n\n' "$(realpath "$report")" "${from%/*}/"; } >&2
            code=1
        fi
    fi
    return $code
}
main "$@"; exit
