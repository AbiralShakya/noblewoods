# Optional cache analysis and validation tools

HayStack at `0753e076f0ea28da68533577edb60fbc5092ccbe` performs fully
associative LRU analysis. Its research build uses an artifact-compatible
LLVM/Clang toolchain, Boost program-options, GMP, NTL with GMP support,
libtool and Autotools. LLVM 8.0.1 with the Ubuntu 18.04 C++ ABI matches the
original source interfaces. Fetch dependencies before building on an offline
worker.

```sh
git clone https://github.com/spcl/haystack.git
git -C haystack checkout 0753e076f0ea28da68533577edb60fbc5092ccbe
git -C haystack -c url.https://repo.or.cz/.insteadOf=git://repo.or.cz/ submodule update --init --recursive
git -C haystack apply --recount "$PWD/physical/cache/haystack-counts.patch"
cd haystack
./autogen.sh
./configure --disable-shared --prefix="$PWD/install" --with-clang-prefix="$(llvm-config --prefix)"
make -C isl gitversion.h
make -C isl libisl.la
make -C barvinok/polylib
make -C barvinok libbarvinok.la
make -C pet gitversion.h
make -C pet libpet.la
make -C src
make -C src install
```

The patch exposes the result from `HayStack::countCacheMisses` as integer
counts per source line. It preserves the analytical implementation. Set
`NOBLEWOODS_HAYSTACK` to the installed binary if it is outside `PATH`.

The validation environment can install pycachesim 0.3.1 and Kerncraft 0.8.18
without adding either to the runtime package. See the cache documentation for
their source distribution hashes. Run the replay with
`NW_CACHE_REPLAY=1 python -m pytest tests/test_cache_stream.py`.
