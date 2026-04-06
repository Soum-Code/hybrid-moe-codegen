# Stage 1: Build & Deploy Architecture for Neural Engine 3B
FROM python:3.11-slim

# Set environment variables for stability and performance
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEVICE=cpu \
    PORT=8080

# Install system dependencies for bitsandbytes and torch
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
# Note: We use bitsandbytes for 4-bit quantization on CPU (requires specific build or config)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install fastapi uvicorn transformers peft accelerate bitsandbytes datasets

# Copy the core engine components
COPY api.py .
COPY final_aot_moe_adapter/ ./final_aot_moe_adapter/

# Expose the dynamic port
EXPOSE 8080

# Launch the Neural Engine
# We use a wrapper to handle the $PORT environment variable from Cloud Run
CMD uvicorn api:app --host 0.0.0.0 --port $PORT
