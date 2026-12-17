#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
mkdir -p build
case "$(uname -s)" in
  Darwin) set -- -dynamiclib -fobjc-arc -framework Accelerate -framework Foundation -framework Metal metal.mm ;;
  *) set -- -shared -fPIC -fopenmp ;;
esac
"${CXX:-c++}" -O3 -ffast-math -std=c++17 cpu.cpp "$@" -o "build/kernels.$$.so"
mv "build/kernels.$$.so" build/kernels.so
