FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# separate layer so editing the code does not reinstall everything, and the
# cache mount keeps rebuilds offline once the wheels are downloaded once
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

COPY params.yaml .
COPY src/ src/
COPY api/ api/

# the model is not baked in, it comes from the mounted ./models volume
EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
