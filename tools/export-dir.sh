#!/bin/bash
# export-dir.sh - the project's source as a folder of a few megabytes, ready for a repository of its own: no .git, no compilers, no builds,
# and without the tests' reference data, which tools/get-test-data.sh fetches from the upstream project (tools/test-data.txt).
# Left out as well: the Russian documents (*.ru.*). The English slides go into slides/. It fails if Russian text is left anywhere.
#   tools/export-dir.sh [folder]      default: ../export/nibbler-cmp170hx; it must not exist yet
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
to=${1:-$root/../export/nibbler-cmp170hx}
[ ! -e "$to" ] || { echo "$to exists already: move it away or delete it first." >&2; exit 1; }
mkdir -p "$to"
# files by git's list, less those test-data.txt names (its lines: sha256, two blanks, path)
git ls-files -co --exclude-standard | while IFS= read -r p; do [ -e "$p" ] && printf '%s\n' "$p"; done | sort -u | grep -vE '\.ru\.(md|svg|json)$' |
    grep -vxF -f <(cut -c67- tools/test-data.txt) | tar -cf - -T - | tar -xf - -C "$to"
mv -- "$to/README.md" "$to/README.upstream.md"
mv -- "$to/docs/github/README.md" "$to/"
rmdir "$to/docs/github"
slides=$root/../NibblerForkPresentations/NibblerFork-CMP170HX-EN-github.pptx
[ ! -f "$slides" ] || install -D -m 644 "$slides" "$to/slides/NibblerFork-CMP170HX.pptx"
python3 -B -I - "$to" <<'PY' || { echo 'Russian text, or a company name, in the files above (or no python3): not for the public tree' >&2; exit 1; }
import os, re, sys, zipfile
found, rx = [], re.compile("(?i)deep" "eyes|[\u0400-\u052f\u1c80-\u1c8a]")
for d, _, names in os.walk(sys.argv[1]):
    for n in names:
        p = os.path.join(d, n)
        parts = [(n, open(p, "rb").read())]
        if n.endswith(".pptx"):
            with zipfile.ZipFile(p) as z: parts = [(x, z.read(x)) for x in z.namelist()]
        found += ["%s %s" % (p, x) for x, b in parts if b"\0" not in b and rx.search(x + b.decode("utf-8", "replace"))]
print("\n".join(found), end="\n" if found else "")
sys.exit(bool(found))
PY
printf '%s\nthe upstream commit this port is based on; exported %s\n' "$(git rev-parse HEAD)" "$(date +%Y-%m-%d)" > "$to/UPSTREAM_COMMIT"
echo "$(find "$to" -type f | wc -l) files, $(du -sh --apparent-size "$to" | cut -f1): $to"
