#!/bin/sh
# Opens the GEOMETRIA GUI (offline dashboard) in your default browser.
cd "$(dirname "$0")" && exec python3 -m geometria.cli gui "$@"
