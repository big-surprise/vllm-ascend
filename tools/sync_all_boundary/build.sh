#!/usr/bin/env bash
set -euo pipefail
op_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cmake -S "$op_dir" -B "$op_dir/build_out" --preset=default
cmake --build "$op_dir/build_out" --target binary package -j8
