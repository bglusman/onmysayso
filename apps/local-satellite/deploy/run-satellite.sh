#!/bin/sh
# Start the satellite with its token from the login Keychain (item "onmysayso-satellite"), so no file or plist holds it.
set -eu
cd "$(dirname "$0")/../../.."
ONMYSAYSO_SATELLITE_TOKEN="$(security find-generic-password -s onmysayso-satellite -w)"
export ONMYSAYSO_SATELLITE_TOKEN
exec .venv/bin/local-satellite run
