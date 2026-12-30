#!/usr/bin/env bash
# Unpacks a download made by package.sh and uses it for a moment: tools/try-package.sh <system> [folder it's in]
set -euo pipefail
cd "$(dirname "$0")/.."

system=$1
from=$(cd "${2:-artifacts}" && pwd)
to=$(mktemp -d)
trap 'rm -rf "$to"' EXIT
cd "$to"

case $system in
win-*)
    powershell -NoProfile -Command "Expand-Archive -Path '$(cygpath -w "$from"/NeuralNetworkLab-*-"$system".zip)' -DestinationPath ."
    NeuralNetworkLab/NeuralNetworkLab.exe --check | cat
    ;;
linux-*)
    tar -xzf "$from"/NeuralNetworkLab-*-"$system".tar.gz
    xvfb-run -a NeuralNetworkLab/NeuralNetworkLab --check
    ;;
osx-*)
    ditto -x -k "$from"/NeuralNetworkLab-*-"$system".zip .
    codesign --verify --deep --strict "Neural Network Lab.app"
    "Neural Network Lab.app/Contents/MacOS/NeuralNetworkLab" --check
    ;;
esac
