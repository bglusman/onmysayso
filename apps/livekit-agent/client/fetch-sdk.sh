#!/usr/bin/env bash
# Download the pinned livekit-client SDK next to index.html (not committed). Usage: client/fetch-sdk.sh [DIR]
set -euo pipefail
VERSION=2.26.3
dir="${1:-$(dirname "$0")}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
(cd "$tmp" && npm pack "livekit-client@$VERSION" --silent >/dev/null && tar xzf "livekit-client-$VERSION.tgz")
cp "$tmp/package/dist/livekit-client.umd.js" "$tmp/package/dist/livekit-client.e2ee.worker.js" "$dir/"
echo "livekit-client $VERSION -> $dir"
