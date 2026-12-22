FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DVC_NO_ANALYTICS=1 EVIDENTLY_DO_NOT_TRACK=1     OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
WORKDIR /workspace
COPY requirements.txt requirements.lock ./
RUN pip install --no-cache-dir --no-compile -r requirements.txt -c requirements.lock && pip check
COPY scoring scoring
COPY models models
COPY examples examples
COPY tests tests
CMD ["uvicorn", "scoring.api:app", "--host", "0.0.0.0", "--port", "8000"]
