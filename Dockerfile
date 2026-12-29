FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1

COPY requirements-service.txt ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements-service.txt

RUN useradd --no-create-home service
USER service
COPY --chown=service:service src ./src
COPY --chown=service:service api ./api
COPY --chown=service:service results/checkpoints/best ./results/checkpoints/best

EXPOSE 8000
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
