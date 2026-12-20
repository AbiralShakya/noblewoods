#!/usr/bin/env bash
# Install Noble Woods from an offline bundle into a new virtual environment.
#
#   install_offline.sh [--python PYTHON] [--no-checksum] BUNDLE NEW_VENV
#
# BUNDLE is an archive made by build_offline_bundle.sh, or its extracted
# directory. PYTHON (default python3) must have the Python version, operating
# system and architecture the bundle was built for. The installer needs Git but
# no network access: it checks an archive against the NAME.sha256 file beside
# it (--no-checksum accepts an archive without one), verifies every file
# against the bundle manifest and installs only from the bundle.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=python3
options=()
usage() { echo "Usage: $0 [--python PYTHON] [--no-checksum] BUNDLE NEW_VENV" >&2; exit 2; }
while (( $# )); do
  case $1 in
    --python) if (( $# < 2 )); then usage; fi; python=$2; shift 2 ;;
    --python=*) python=${1#--python=}; shift ;;
    --no-checksum) options+=(--no-checksum); shift ;;
    -h|--help) sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$0"; exit 0 ;;
    --) shift; break ;;
    -*) usage ;;
    *) break ;;
  esac
done
if (( $# != 2 )); then usage; fi
if ! command -v "$python" > /dev/null 2>&1; then
  echo "error: Python interpreter not found: $python. Pass --python with the interpreter the bundle was built for." >&2
  exit 2
fi
if ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11, 4))' 2> /dev/null; then
  echo "error: $python is older than Python 3.11.4. Pass --python with the interpreter the bundle was built for." >&2
  exit 2
fi
exec "$python" -I "$here/offline_bundle.py" install ${options[@]+"${options[@]}"} -- "$1" "$2"
