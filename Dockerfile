# Multi-stage Dockerfile cho PtosisCheck Backend
# Hỗ trợ cấu hình mirror qua --build-arg và tự động chuyển mirror dự phòng khi tuyến IPv4 Fastly bị nghẽn
ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""

# Stage 1: Build & Dependencies (tất cả gói đều có manylinux wheel cho Python 3.11)
FROM python:3.11-slim AS builder

ARG PIP_INDEX_URL
WORKDIR /build

# Ép cài PyTorch bản CPU-only từ PyTorch CPU index để tránh kéo CUDA/nvidia-* (~2 GB) từ PyPI
RUN pip install --no-cache-dir --user --retries 2 --timeout 30 \
    --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"

COPY requirements.txt .
RUN if [ -n "$PIP_INDEX_URL" ]; then \
        pip install --no-cache-dir --user --retries 3 --timeout 45 -i "$PIP_INDEX_URL" -r requirements.txt; \
    else \
        pip install --no-cache-dir --user --retries 3 --timeout 45 -r requirements.txt \
        || pip install --no-cache-dir --user --retries 2 --timeout 45 -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt; \
    fi

# Stage 2: Final Runtime (Non-Root)
FROM python:3.11-slim AS runtime

ARG APT_MIRROR
WORKDIR /app

RUN set -eux; \
    if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources; \
    fi; \
    ((apt-get update -o Acquire::Retries=1 -o Acquire::http::Timeout=10 && apt-cache show libgl1 >/dev/null 2>&1) || ( \
        sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources && \
        apt-get update \
    )); \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /usr/sbin/nologin appuser

# Sao chép các gói Python đã cài đặt từ builder cho non-root user
COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH \
    HOME=/home/appuser \
    PYTHONUNBUFFERED=1

# Sao chép mã nguồn ứng dụng
COPY --chown=appuser:appuser app /app/app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
