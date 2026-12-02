#!/usr/bin/env bash
# Builds the C++ inference port with the exact flags verified stable
# during development (see README.md "Build" -- -O2/-O1 crashed
# intermittently and were not shippable in the time available; -O0 was
# the only configuration verified clean across repeated runs).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
g++ -std=c++17 -O0 -Wall -o "$here/basira" "$here/src/main.cpp"
echo "Built $here/basira"
