#!/usr/bin/env sh
# Build the Ramulator 2.1 that VLSR runs for HBM4 settings its stored table does not hold.
#
#     sh physical/ramulator/install.sh [FOLDER]          default: ~/.local/share/vlsr/ramulator2
#
# Needs git, cmake, a C++20 compiler and Python 3.10 or newer (PYTHON=... picks one). JOBS=... limits the compiler processes.
# The commit is the one the stored table (vlsr/backends/ramulator_data/hbm4.json) was made with, with two patches from this folder:
#   readwrite_trace_addr.patch   without it the controller merges every write of a trace that gives bank addresses
#   clang_template_call.patch    one missing keyword that clang refuses; it changes no result
set -eu
here=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
into=${1:-"$HOME/.local/share/vlsr/ramulator2"}
python=${PYTHON:-python3}
commit=7bead6cb7c4b03e095c6d4769ae3181a8e0bf6da

if [ -e "$into" ]; then
    echo "$into is already there. Move it away first, or name another folder." >&2
    exit 1
fi
python=$("$python" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10 or newer is needed"; print(sys.executable)')
mkdir -p "$(dirname "$into")"
git clone --quiet https://github.com/CMU-SAFARI/ramulator2 "$into"
git -C "$into" -c advice.detachedHead=false checkout --quiet "$commit"
git -C "$into" apply "$here/readwrite_trace_addr.patch" "$here/clang_template_call.patch"
JOBS=${JOBS:-4} sh "$into/build.sh" -DPython_EXECUTABLE="$python" -DCMAKE_CXX_FLAGS=-DFMT_CONSTEVAL=      # clang 21 refuses fmt 10's compile-time check of its own strings
PYTHONPATH="$into/python" "$python" -c 'import ramulator; from ramulator.dram import HBM4'
printf '%s\n' "$python" > "$into/vlsr_python"          # written last: VLSR looks for it to know the build finished
echo "Ramulator 2.1 is ready in $into"
