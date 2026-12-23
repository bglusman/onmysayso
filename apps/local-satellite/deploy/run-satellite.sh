#!/bin/sh
# Start the satellite with its token from the login Keychain (item "librarian-satellite"), so no file or plist holds it.
set -eu
cd "$(dirname "$0")/../../.."
LIBRARIAN_SATELLITE_TOKEN="$(security find-generic-password -s librarian-satellite -w)"
export LIBRARIAN_SATELLITE_TOKEN
exec .venv/bin/local-satellite run
