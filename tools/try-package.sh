#!/usr/bin/env bash
# Unpacks a download made by package.sh, uses it for a moment, closes it and opens it again: tools/try-package.sh <system> [folder it's in]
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
    NeuralNetworkLab/NeuralNetworkLab.exe --check-again | cat
    ;;
linux-*)
    tar -xzf "$from"/NeuralNetworkLab-*-"$system".tar.gz
    xvfb-run -a NeuralNetworkLab/NeuralNetworkLab --check
    xvfb-run -a NeuralNetworkLab/NeuralNetworkLab --check-again
    ;;
osx-*)
    ditto -x -k "$from"/NeuralNetworkLab-*-"$system".zip .
    codesign --verify --deep --strict "Neural Network Lab.app"
    # a release has to be one that Macs open without a warning
    if [ -n "${NOTARY_KEY:-}" ]; then
        xcrun stapler validate "Neural Network Lab.app"
        codesign --verify --check-notarization -R=notarized "Neural Network Lab.app"
    fi
    "Neural Network Lab.app/Contents/MacOS/NeuralNetworkLab" --check
    "Neural Network Lab.app/Contents/MacOS/NeuralNetworkLab" --check-again
    ;;
esac
