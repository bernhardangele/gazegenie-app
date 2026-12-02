FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libcairo2-dev \
    pkg-config \
    build-essential \
    tesseract-ocr \
    libtesseract-dev \
    tesseract-ocr-eng \
    tesseract-ocr-spa \
    tesseract-ocr-script-latn \
    fonts-dejavu-core \
    fonts-dejavu-extra \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir "torch==2.*" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app
RUN pip install --no-cache-dir --no-deps .

ARG FETCH_OSF_TESTFILES=1
RUN mkdir -p /app/results /app/plots /app/fonts /app/unzipped /app/testfiles \
    && if [ "$FETCH_OSF_TESTFILES" = "1" ]; then \
        python3 /app/scripts/fetch_testfiles.py --target-dir /app/testfiles \
        && rm -f /app/testfiles/asc_files.zip; \
    fi \
    && chown -R user:user /app/results /app/plots /app/fonts /app/unzipped /app/testfiles

USER user
ENV HOME=/home/user \
    MPLCONFIGDIR=/tmp/matplotlib \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=8080

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'curl -fsS http://127.0.0.1:${PORT:-8080}/_stcore/health || exit 1'

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --server.enableCORS=false --server.enableXsrfProtection=false --server.maxUploadSize=500"]
