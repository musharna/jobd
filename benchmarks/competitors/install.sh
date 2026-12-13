#!/usr/bin/env bash
# Fetch the pinned competitor tools into benchmarks/competitors/.tools/.
# Nothing is installed system-wide: release binaries and .deb contents are
# unpacked under .tools/, gpushift goes into its own venv there. Every
# download is checked against the SHA-256 below before it is used.
#
#   bash benchmarks/competitors/install.sh
#
# Linux x86_64 only (the pinned binaries are). Needs curl, tar, dpkg-deb, uv.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$HERE/.tools"
DL="$T/downloads"
mkdir -p "$T/bin" "$DL"

PUEUE_VER=4.0.5
HQ_VER=0.27.0
TSP_DEB=task-spooler_1.0.1+dfsg1-1_amd64.deb
NQ_DEB=nq_0.3.1-4_amd64.deb
UBUNTU=http://archive.ubuntu.com/ubuntu/pool/universe

fetch() { # url dest sha256
  if [ ! -f "$2" ] || ! echo "$3  $2" | sha256sum -c --status; then
    curl -sSfL --retry 3 -o "$2.part" "$1"
    mv "$2.part" "$2"
  fi
  echo "$3  $2" | sha256sum -c --quiet
}

fetch "https://github.com/Nukesor/pueue/releases/download/v$PUEUE_VER/pueue-x86_64-unknown-linux-musl" \
  "$DL/pueue" 5bf543b1861a5e5f449e38a5c6902cbcef473dca4d510023c22ec707b7c9307f
fetch "https://github.com/Nukesor/pueue/releases/download/v$PUEUE_VER/pueued-x86_64-unknown-linux-musl" \
  "$DL/pueued" de73266add8b61d622bd011a078929a2a788609b7e8511fb07e9162e6977ad7e
install -m 0755 "$DL/pueue" "$DL/pueued" "$T/bin/"

fetch "https://github.com/It4innovations/hyperqueue/releases/download/v$HQ_VER/hq-v$HQ_VER-linux-x64.tar.gz" \
  "$DL/hq.tar.gz" 919af81ff78ed4bc39ada22c9f647edd8047783ee45a677818e08c102c22a092
tar -xzf "$DL/hq.tar.gz" -C "$T/bin" hq

fetch "$UBUNTU/t/task-spooler/$TSP_DEB" "$DL/$TSP_DEB" \
  04daf5eed05504204290ebd14381be19580a90076dce9ccc8357287370eb59de
fetch "$UBUNTU/n/nq/$NQ_DEB" "$DL/$NQ_DEB" \
  206b803895ab544028a7de93ebdad72bef11fe3c9a9b74d629486a1cd8927dd2
for deb in "$TSP_DEB" "$NQ_DEB"; do
  rm -rf "$DL/x" && mkdir -p "$DL/x" && dpkg-deb -x "$DL/$deb" "$DL/x"
  cp "$DL"/x/usr/bin/* "$T/bin/"
done
echo "1.0.1+dfsg1-1 (Ubuntu noble)" > "$T/VERSION-task-spooler"
echo "0.3.1-4 (Ubuntu noble)" > "$T/VERSION-nq"

if [ ! -x "$T/gpushift-venv/bin/gpushift" ]; then
  uv venv -q "$T/gpushift-venv"
fi
uv pip install -q --python "$T/gpushift-venv/bin/python" -r "$HERE/requirements.txt"

ls "$T/bin"
echo "tools ready in $T"
