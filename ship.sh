#!/bin/bash
# One-command release: bump patch version, rebuild with PyInstaller, commit, push, publish a GitHub release.
# Usage: ./ship.sh "one-line description of what changed"
# Note: this rebuild bundles faster-whisper/ctranslate2/onnxruntime -- expect several minutes, not seconds.
set -e
cd "$(dirname "$0")"

MSG="${1:?Usage: ./ship.sh \"description of what changed\"}"

IFS='.' read -r MAJOR MINOR PATCH < VERSION
PATCH=$((PATCH + 1))
VERSION="$MAJOR.$MINOR.$PATCH"
echo "$VERSION" > VERSION
echo "==> Building v$VERSION"

.venv/Scripts/pyinstaller.exe --noconfirm "Record & Transcribe.spec"

echo "==> Committing and pushing"
git add -A -- . ':!dist' ':!__pycache__' ':!.venv'
git commit -m "v$VERSION: $MSG"
git push origin master

echo "==> Publishing GitHub release"
gh release create "v$VERSION" "dist/Record & Transcribe.exe" --title "v$VERSION" --notes "$MSG"

echo "==> Done: v$VERSION built and released"
echo "    (reinstall/relaunch dist/Record & Transcribe.exe yourself to pick it up locally)"
