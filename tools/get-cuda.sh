#!/bin/bash
# get-cuda.sh - the CUDA compiler for build.sh, unpacked into a folder of your own: no root, no apt, no package
# repository added, nothing outside the folder is written. The installed NVIDIA driver cannot be touched by it.
# (NVIDIA's apt repository also holds drivers: once it is added, a plain "apt upgrade" may replace the one you have.)
#   tools/get-cuda.sh             CUDA 13.3 into toolchain/ of the project folder (about 120 MB to download)
#   tools/get-cuda.sh --list      only says what it would fetch
# CUDA_VERSION=13.3 and CUDA_DEST choose another version and folder. To remove it: delete the folder.
set -euo pipefail
version=${CUDA_VERSION:-13.3}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dest=${CUDA_DEST:-$root/toolchain/cuda-$version}
# NVIDIA's debian12 repository holds the same files (only two empty meta packages differ); these serve both systems
case $(uname -m) in
    x86_64) repo_arch=x86_64 target=x86_64-linux ;;
    aarch64) repo_arch=sbsa target=sbsa-linux ;;
    *) echo "This is for x86-64 and aarch64, not $(uname -m)." >&2; exit 1 ;;
esac
repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/$repo_arch
list=0
[ "${1:-}" = --list ] && list=1
for t in curl python3 sha256sum dpkg-deb; do command -v $t > /dev/null || { echo "$t is missing" >&2; exit 1; }; done
if [ $list = 0 ]; then
    [ ! -e "$dest" ] || { echo "$dest exists already: use it, or delete it first." >&2; exit 1; }
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
curl -fsSL "${NIBBLER_CUDA_INDEX:-$repo/Packages.gz}" | gzip -dc > "$tmp/Packages"
# The packages cuda-minimal-build needs, by name from this list alone: never a driver
python3 -I - "$tmp/Packages" "${version/./-}" > "$tmp/want" <<'PY'
import re, sys
index, v = open(sys.argv[1], encoding="utf-8", errors="replace").read(), sys.argv[2]
pk = {}
for b in index.split("\n\n"):
    d = dict(re.findall(r"^([A-Z][\w-]*): (.*)$", b, re.M))
    if d.get("Package"): pk.setdefault(d["Package"], []).append(d)
num = lambda d: [int(x) for x in re.findall(r"\d+", d["Version"])]
todo, seen = ["cuda-minimal-build-" + v], {}
if todo[0] not in pk: sys.exit("the repository has no " + todo[0])
while todo:
    n = todo.pop()
    if n in seen or n not in pk: continue        # not in pk: a package of the system
    if not n.endswith("-" + v): continue          # the shared config packages are not needed
    seen[n] = d = max(pk[n], key=num)
    todo += [re.split(r"[ (|:]", x.strip())[0] for x in d.get("Depends", "").split(",") if x.strip()]
for n, d in sorted(seen.items()):
    if re.match(r"nvidia-|libnvidia-(?!ptx)|cuda-drivers|libcuda", n): sys.exit("refused: " + n + " belongs to a driver")
    print(n, d["SHA256"], d["Size"], re.sub(r"^\./", "", d["Filename"]))
PY
awk '{ s += $3; print "  " $1 } END { printf "%d packages, %.0f MB\n", NR, s / 1e6 }' "$tmp/want"
[ $list = 1 ] && exit 0
mkdir -p "$tmp/root" "$tmp/deb"
while read -r n sha _ file; do
    curl -fsSL --retry 3 -o "$tmp/deb/$n" "$repo/$file"
    echo "$sha  $tmp/deb/$n" | sha256sum -c --quiet
    dpkg-deb -x "$tmp/deb/$n" "$tmp/root"          # unpacks only: no install scripts run
    rm -f -- "$tmp/deb/$n"
done < "$tmp/want"
src=$tmp/root/usr/local/cuda-$version
[ -x "$src/bin/nvcc" ] || { echo "the packages hold no bin/nvcc" >&2; exit 1; }
[ -e "$src/include" ] || ln -s "targets/$target/include" "$src/include"
[ -e "$src/lib64" ] || ln -s "targets/$target/lib" "$src/lib64"
mkdir -p "$(dirname "$dest")"
mv -- "$src" "$dest"
"$dest/bin/nvcc" --version | tail -n 2
echo "CUDA $version is in $dest; build.sh finds it in $root/toolchain/cuda-$version, elsewhere set CUDA_DIR=$dest"
