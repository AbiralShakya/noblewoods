#!/usr/bin/env bash
# Build an offline installation bundle of Noble Woods on a networked machine.
#
#   scripts/build_offline_bundle.sh [--python PYTHON] [--output DIR] [--build-constraint FILE]
#
# The bundle targets the Python version, operating system and architecture of
# PYTHON (default python3); build it with the same Python version as the
# offline machine. It needs pip and Git. The result is one archive,
# DIR/noblewoods-VERSION-offline-PYTAG-PLATFORM.tar (DIR defaults to dist),
# with a .sha256 file beside it. Install it with install_offline.sh.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=python3
args=()
while (( $# )); do
  case $1 in
    --python)
      if (( $# < 2 )); then echo "error: --python needs an interpreter." >&2; exit 2; fi
      python=$2; shift 2 ;;
    --python=*) python=${1#--python=}; shift ;;
    -h|--help) sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    *) args+=("$1"); shift ;;
  esac
done
if ! command -v "$python" > /dev/null 2>&1; then
  echo "error: Python interpreter not found: $python. Pass --python with the interpreter to build for." >&2
  exit 2
fi
if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11, 4))' 2> /dev/null; then
  echo "error: $python is older than Python 3.11.4. Pass --python with the interpreter to build for." >&2
  exit 2
fi
exec "$python" -I "$here/offline_bundle.py" build --source "$here/.." ${args[@]+"${args[@]}"}
