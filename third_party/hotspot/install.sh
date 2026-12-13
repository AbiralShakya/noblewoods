#!/usr/bin/env bash
# Reproducible install of HotSpot 7.0 for noblewoods (fresh Ubuntu 24.04; root or passwordless sudo).
#
#   third_party/hotspot/install.sh [PREFIX]
#
# PREFIX defaults to third_party/hotspot/install. Produces:
#   PREFIX/bin/hotspot            HotSpot 7.0 (commit pinned in versions.env) + patches/*.patch, SUPERLU=1
#   PREFIX/bin/hotspot-upstream   the same commit with no patches (used to reproduce upstream examples)
#   PREFIX/examples/              HotSpot's distributed examples (validation/thermal/reproduce_examples.py)
#   PREFIX/hotspot.json           manifest: commit, patch sha256s, binary sha256s, build flags, compiler,
#                                 package versions, platform, date, and the command that produced it
# The noblewoods backend finds the binary through $NOBLEWOODS_HOTSPOT or PREFIX/bin/hotspot and refuses to
# run a binary whose sha256 does not match the manifest.
#
# Package versions are pinned (versions.env). If Ubuntu has since replaced a pinned version, the install
# fails; HOTSPOT_ALLOW_UNPINNED=1 installs the current version instead and the manifest records it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=versions.env
source "$HERE/versions.env"
PREFIX="${1:-$HERE/install}"
mkdir -p "$PREFIX"
PREFIX="$(cd "$PREFIX" && pwd)"
SRC="$PREFIX/src"
SUDO=""
if [ "$(id -u)" != "0" ]; then SUDO="sudo"; fi

if ! command -v apt-get >/dev/null 2>&1; then
  echo "[hotspot] apt-get not found: this script targets Ubuntu 24.04" >&2
  exit 1
fi
PKGS=(build-essential git ca-certificates)
if [ "${HOTSPOT_ALLOW_UNPINNED:-0}" = "1" ]; then
  PKGS+=("${SUPERLU_DEB%%=*}" "${BLAS_DEB%%=*}")
else
  PKGS+=("$SUPERLU_DEB" "$BLAS_DEB")
fi
echo "[hotspot] installing build dependencies: ${PKGS[*]}"
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get update -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "${PKGS[@]}" >/dev/null

if [ "${HOTSPOT_ALLOW_UNPINNED:-0}" != "1" ]; then
  for spec in "$SUPERLU_DEB" "$BLAS_DEB"; do
    pkg="${spec%%=*}" want="${spec#*=}"
    have="$(dpkg-query -W -f='${Version}' "$pkg")"
    if [ "$have" != "$want" ]; then
      echo "[hotspot] $pkg is $have, pinned $want" >&2
      exit 1
    fi
  done
fi

build_one () {   # $1 = source dir, $2 = "patched" | "upstream"
  local dir="$1" kind="$2"
  rm -rf "$dir"
  git clone -q "$HOTSPOT_REPO" "$dir"
  git -C "$dir" checkout -q "$HOTSPOT_COMMIT"
  local got tagc
  got="$(git -C "$dir" rev-parse HEAD)"
  tagc="$(git -C "$dir" rev-list -n1 "$HOTSPOT_TAG")"
  if [ "$got" != "$HOTSPOT_COMMIT" ] || [ "$tagc" != "$HOTSPOT_COMMIT" ]; then
    echo "[hotspot] checked out $got, tag $HOTSPOT_TAG is $tagc, expected $HOTSPOT_COMMIT" >&2
    exit 1
  fi
  if [ "$kind" = "patched" ]; then
    for p in "$HERE"/patches/*.patch; do
      echo "[hotspot] applying $(basename "$p")"
      git -C "$dir" apply --whitespace=nowarn "$p"
    done
  fi
  # shellcheck disable=SC2086
  make -C "$dir" $HOTSPOT_MAKE_FLAGS -j"$(nproc)" >"$dir/build.log" 2>&1 || { tail -40 "$dir/build.log" >&2; exit 1; }
}

START=$(date +%s)
build_one "$SRC/hotspot-patched" patched
build_one "$SRC/hotspot-upstream" upstream
mkdir -p "$PREFIX/bin"
install -m 0755 "$SRC/hotspot-patched/hotspot" "$PREFIX/bin/hotspot"
install -m 0755 "$SRC/hotspot-upstream/hotspot" "$PREFIX/bin/hotspot-upstream"
rm -rf "$PREFIX/examples" && cp -r "$SRC/hotspot-upstream/examples" "$PREFIX/examples"
END=$(date +%s)

sha () { sha256sum "$1" | cut -d' ' -f1; }
ver () { dpkg-query -W -f='${Version}' "$1"; }
esc () { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }
PATCH_JSON=""
for p in "$HERE"/patches/*.patch; do
  [ -n "$PATCH_JSON" ] && PATCH_JSON+=", "
  PATCH_JSON+="{\"name\": \"$(basename "$p")\", \"sha256\": \"$(sha "$p")\"}"
done
OS="$(. /etc/os-release && echo "$PRETTY_NAME")"
cat >"$PREFIX/hotspot.json" <<JSON
{
  "tool": "HotSpot",
  "version": "7.0",
  "repo": "$HOTSPOT_REPO",
  "tag": "$HOTSPOT_TAG",
  "commit": "$HOTSPOT_COMMIT",
  "make_flags": "$HOTSPOT_MAKE_FLAGS",
  "patches": [$PATCH_JSON],
  "binaries": {
    "hotspot": {"path": "bin/hotspot", "sha256": "$(sha "$PREFIX/bin/hotspot")", "patched": true},
    "hotspot-upstream": {"path": "bin/hotspot-upstream", "sha256": "$(sha "$PREFIX/bin/hotspot-upstream")", "patched": false}
  },
  "packages": {"libsuperlu-dev": "$(ver libsuperlu-dev)", "libblas-dev": "$(ver libblas-dev)", "gcc": "$(ver gcc)"},
  "pinned": $( [ "${HOTSPOT_ALLOW_UNPINNED:-0}" = "1" ] && echo false || echo true ),
  "compiler": "$(esc "$(gcc --version | head -1)")",
  "platform": "$(esc "$(uname -srvmo)")",
  "os_release": "$(esc "$OS")",
  "built_utc": "$(date -u +%Y-%m-%dT%H:%M:%S+00:00)",
  "build_seconds": $((END - START)),
  "command": "third_party/hotspot/install.sh $PREFIX"
}
JSON
echo "[hotspot] manifest $PREFIX/hotspot.json; build ${END}-${START} -> $((END - START)) s"
echo "[hotspot] installed: $PREFIX/bin/hotspot  (export NOBLEWOODS_HOTSPOT=$PREFIX/bin/hotspot)"
