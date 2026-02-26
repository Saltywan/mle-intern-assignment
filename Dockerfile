FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt /app/
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Install curl
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch
RUN uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu --system

RUN uv pip install -r requirements.txt --system


# Copy application code
COPY api_server.py /app/
COPY load_redis.py /app/

# Expose port
EXPOSE 8000

# Run the API server with 2 workers for better CPU utilization
CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
