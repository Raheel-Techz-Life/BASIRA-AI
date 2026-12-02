# Builds the C++ inference port with the exact flags verified stable
# during development (see README.md "Build" -- -O2/-O1 crashed
# intermittently and were not shippable in the time available; -O0 was
# the only configuration verified clean across repeated runs).
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
g++ -std=c++17 -O0 -Wall -o "$here\basira.exe" "$here\src\main.cpp"
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
Write-Host "Built $here\basira.exe"
