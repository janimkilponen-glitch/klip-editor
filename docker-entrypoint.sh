#!/bin/sh
# Map the container's application user to Unraid's PUID/PGID, prepare writable
# top-level mount points, then drop privileges before starting Streamlit.
set -eu

if [ "$(id -u)" = "0" ]; then
    PUID="${PUID:-99}"
    PGID="${PGID:-100}"

    if [ "$(id -u klip)" != "$PUID" ] || [ "$(id -g klip)" != "$PGID" ]; then
        groupmod -o -g "$PGID" klip
        usermod -o -u "$PUID" -g "$PGID" klip
    fi

    mkdir -p /state /data /output /scratch /home/klip/.streamlit
    # Only the mount-point directories are adjusted here (never recursively
    # across large media shares); existing files need host-side ownership.
    chown "$PUID:$PGID" /state /data /output /scratch /home/klip /home/klip/.streamlit 2>/dev/null || true

    exec gosu klip:klip "$@"
fi

exec "$@"
