FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    LANG=C.UTF-8 \
    HOME=/home/klip

# FFmpeg performs clipping/thumbnails; gosu drops root after PUID/PGID mapping.
# Build-time UID/GID match Unraid's nobody:users (99:100) and can be remapped
# at runtime through the PUID and PGID environment variables.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg gosu \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -o -g 100 klip \
    && useradd -o -u 99 -g 100 -d /home/klip -m -s /bin/sh klip

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ./
COPY src ./src
COPY docker-entrypoint.sh /usr/local/bin/klip-entrypoint.sh

RUN chmod 755 /usr/local/bin/klip-entrypoint.sh \
    && mkdir -p /state /data /output /videos /scratch /home/klip/.streamlit \
    && chown -R klip:klip /app /home/klip /state /data /output /videos /scratch

ENV KLIP_EDITOR_STATE_DIR=/state \
    KLIP_EDITOR_DATA_DIR=/data \
    KLIP_EDITOR_OUTPUT_DIR=/output \
    KLIP_EDITOR_VIDEOS_DIR=/videos \
    KLIP_EDITOR_YOUTUBE_ENABLED=0 \
    TMPDIR=/scratch \
    PUID=99 \
    PGID=100

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).read()"

ENTRYPOINT ["/usr/local/bin/klip-entrypoint.sh"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
