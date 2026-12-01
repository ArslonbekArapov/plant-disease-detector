# CPU inference image for the FastAPI service.
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/best.pt OMP_NUM_THREADS=2

WORKDIR /app
COPY requirements.txt .
RUN pip install --index-url ${TORCH_INDEX_URL} torch torchvision \
 && pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .
COPY models/best.pt ./models/best.pt

RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if b'\"ok\"' in urllib.request.urlopen('http://localhost:8000/health').read() else 1)"
CMD ["uvicorn", "plantdx.api:app", "--host", "0.0.0.0", "--port", "8000"]
