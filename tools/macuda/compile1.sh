#!/bin/bash
# compile1.sh "SRC|OBJ|DEFINE": one job of build.sh
IFS="|" read -r src obj def <<< "$1"
cd "$(dirname "$0")/../.."
if tools/macuda/hostcc.sh "$src" build-macuda/obj/$obj $def > build-macuda/log/$obj.log 2>&1; then echo "ok   $obj"
else echo "FAIL $obj ($(grep -c "error:" build-macuda/log/$obj.log) errors)"; fi
