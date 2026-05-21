# Dockerfile — CPU-only PyTorch for ICM+RND sparse-reward explorer
FROM python:3.10-slim

WORKDIR /app

# Install system deps for OpenGL (required by gymnasium rendering, optional)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY src/ ./src/
COPY tests/ ./tests/

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "-m", "src.explorer.cli"]
CMD ["--mode", "all", "--episodes", "500", "--output", "/app/output"]
