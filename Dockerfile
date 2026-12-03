FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /home/user/app/backend

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 tesseract-ocr tesseract-ocr-eng tesseract-ocr-urd \
    && rm -rf /var/lib/apt/lists/*

COPY --chown=user backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

COPY --chown=user backend/ /home/user/app/backend/
COPY --chown=user frontend/ /home/user/app/frontend/
RUN printf 'window.TRUTHLENS_CONFIG = {\n  API_BASE_URL: ""\n};\n' > /home/user/app/frontend/js/config.js \
    && chown user:user /home/user/app/frontend/js/config.js

USER user

EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
