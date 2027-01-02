#!/usr/bin/env bash
# Makes the download for one system: tools/package.sh <win-x64|linux-x64|osx-arm64|osx-x64> [folder to put it in]
# It runs without .NET installed. The Mac one has to be made on a Mac.
# For a Mac to open it without a warning, set MAC_SIGN_IDENTITY to a "Developer ID Application" certificate's name or
# hash, and NOTARY_KEY (the .p8 file), NOTARY_KEY_ID and NOTARY_ISSUER to an App Store Connect API key.
set -euo pipefail
cd "$(dirname "$0")/.."

system=$1
out=${2:-artifacts}
project=src/NeuralNetworkLab.Desktop/NeuralNetworkLab.Desktop.csproj
version=$(sed -n 's:.*<Version>\(.*\)</Version>.*:\1:p' "$project")
name="NeuralNetworkLab-$version-$system"
work="$out/$system"

rm -rf "$work" "$out/$name".*
mkdir -p "$work"
dotnet publish "$project" -c Release -r "$system" --self-contained -p:DebugType=none -o "$work/app"

# the licences of what's inside it: ours, .NET's and the packages'
mkdir "$work/app/licences"
cp LICENSE "$work/app/licences/NeuralNetworkLab.txt"
packages=$(dotnet nuget locals global-packages --list | sed 's/^global-packages: //' | tr -d '\r')
if command -v cygpath > /dev/null; then packages=$(cygpath -u "$packages"); fi
runtime=$(ls -d "$packages/microsoft.netcore.app.runtime.$system"/10.* | tail -1)
cp "$runtime/LICENSE.TXT" "$work/app/licences/dotnet.txt"
cp "$runtime/THIRD-PARTY-NOTICES.TXT" "$work/app/licences/dotnet-third-party.txt"
cp src/NeuralNetworkLab.Desktop/licences/* "$work/app/licences/"

case $system in
win-*)
    mv "$work/app" "$work/NeuralNetworkLab"
    (cd "$work" && powershell -NoProfile -Command "Compress-Archive -Path NeuralNetworkLab -DestinationPath '../$name.zip'")
    ;;
linux-*)
    mv "$work/app" "$work/NeuralNetworkLab"
    chmod +x "$work/NeuralNetworkLab/NeuralNetworkLab"
    tar -czf "$out/$name.tar.gz" -C "$work" NeuralNetworkLab
    ;;
osx-*)
    app="$work/Neural Network Lab.app"
    mkdir -p "$app/Contents/Resources"
    mv "$work/app" "$app/Contents/MacOS"
    # only programs can be signed in MacOS, so the rest goes in Resources (Program.cs looks there)
    mv "$app/Contents/MacOS/wwwroot" "$app/Contents/MacOS/licences" "$app/Contents/Resources/"
    chmod +x "$app/Contents/MacOS/NeuralNetworkLab"

    icons="$work/appicon.iconset"
    mkdir "$icons"
    for size in 16 32 128 256 512; do
        sips -z $size $size src/NeuralNetworkLab.Desktop/appicon.png --out "$icons/icon_${size}x${size}.png" > /dev/null
    done
    iconutil -c icns "$icons" -o "$app/Contents/Resources/appicon.icns"

    cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Neural Network Lab</string>
    <key>CFBundleDisplayName</key><string>Neural Network Lab</string>
    <key>CFBundleIdentifier</key><string>com.putridparrot.neuralnetworklab</string>
    <key>CFBundleExecutable</key><string>NeuralNetworkLab</string>
    <key>CFBundleIconFile</key><string>appicon</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundleVersion</key><string>$version</string>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

    if [ -n "${MAC_SIGN_IDENTITY:-}" ]; then
        # each file asks Apple for a timestamp, and out of a couple of hundred one sometimes fails, so it tries again
        sign() {
            local pause
            for pause in 5 15 30 none; do
                if codesign --force --options runtime --timestamp --sign "$MAC_SIGN_IDENTITY" "$@"; then return 0; fi
                if [ "$pause" != none ]; then echo "Signing failed, trying again in $pause seconds" >&2; sleep "$pause"; fi
            done
            return 1
        }
        export -f sign
        export MAC_SIGN_IDENTITY
        # everything inside first, several at a time, then the app around it
        find "$app/Contents/MacOS" -type f ! -name NeuralNetworkLab -print0 | xargs -0 -n 10 -P 8 bash -c 'sign "$@"' sign
        # .NET compiles as it runs, which has to be asked for
        sign --entitlements tools/mac-entitlements.plist "$app"
    else
        # not a developer's signature, but an Apple silicon Mac won't run a program with none at all
        codesign --force --deep --sign - "$app"
    fi
    codesign --verify --deep --strict "$app"

    if [ -n "${NOTARY_KEY:-}" ]; then
        # Apple checks it, and its approval is attached to the app so that it opens without an internet connection too
        key=(--key "$NOTARY_KEY" --key-id "$NOTARY_KEY_ID" --issuer "$NOTARY_ISSUER")
        ditto -c -k --keepParent "$app" "$work/notarize.zip"
        xcrun notarytool submit "$work/notarize.zip" "${key[@]}" --wait --timeout 30m --output-format json | tee "$work/notary.json"
        if [ "$(plutil -extract status raw "$work/notary.json")" != Accepted ]; then
            xcrun notarytool log "$(plutil -extract id raw "$work/notary.json")" "${key[@]}"
            exit 1
        fi
        xcrun stapler staple "$app"
    fi
    ditto -c -k --keepParent "$app" "$out/$name.zip"
    ;;
esac
ls -l "$out/$name".*
