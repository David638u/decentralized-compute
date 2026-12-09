# Decentralize AI Hackathon prototype — inference server image.
# CPU base for local testing. For Nosana (GPU), switch the base and
# torch install to the CUDA variant, e.g.:
#   FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime
# and install torch from the CUDA index instead of the CPU index.
FROM python:3.11-slim

WORKDIR /app

# No build tools are needed for the pinned wheels used here.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple

COPY app/ ./app/

EXPOSE 8000

# Nosana runs the container and expects the service on port 8000.
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
