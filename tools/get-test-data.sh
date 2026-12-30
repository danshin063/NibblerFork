#!/bin/bash
# get-test-data.sh - the tests' reference data (about 310 MB), which the source tree on GitHub does not carry: from the upstream
# project's repository, at the commit this port was made from, each file checked by its SHA-256 (tools/test-data.txt).
# Only the tests need it; the server is built and runs without it. Files already there are kept; run it again after an interruption.
#   tools/get-test-data.sh            fetch what is missing
#   tools/get-test-data.sh --check    only say what is missing or different
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
list=tools/test-data.txt
base=${NIBBLER_TEST_DATA_URL:-https://raw.githubusercontent.com/HelgeMagnusKeck/Nibbler/10406b7522a37c257d0cd8183adba16682b7e138}
for t in curl sha256sum xargs; do command -v $t > /dev/null || { echo "$t is missing" >&2; exit 1; }; done
missing() { sha256sum --check --quiet "$list" 2> /dev/null | sed -n 's/: FAILED.*$//p' || true; }
want=$(missing)
if [ -z "$want" ]; then echo 'The test data is complete.'; exit 0; fi
echo "$(printf '%s\n' "$want" | wc -l) files are missing or different"
if [ "${1:-}" = --check ]; then printf '%s\n' "$want"; exit 1; fi
printf '%s\n' "$want" | xargs -P 6 -d '\n' -I{} sh -c 'mkdir -p "$(dirname "$1")" && curl -fsSL --retry 5 --retry-delay 2 -o "$1.part" "$2/$1" && mv -f -- "$1.part" "$1" && echo "  $1"' _ {} "$base" || true
want=$(missing)
if [ -n "$want" ]; then echo 'Still missing (run it again):' >&2; printf '%s\n' "$want" >&2; exit 1; fi
echo 'The test data is complete.'
