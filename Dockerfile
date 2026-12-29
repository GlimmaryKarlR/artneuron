# ArtNueron robotic runtime
# Build:  docker build -t artneuron-robot .
# Run:    docker run --rm --device=/dev/video0 -e ARTNEURON_SOURCE=0 artneuron-robot
# Demo:   docker run --rm artneuron-robot demo --backend hash

FROM python:3.11-slim

WORKDIR /app

# System deps for opencv-python (headless) and basic video I/O.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1 \
  && rm -rf /var/lib/apt/lists/*

COPY requirements-robot.txt ./
RUN pip install --no-cache-dir --upgrade pip \
  && pip install --no-cache-dir -r requirements-robot.txt

COPY . .

# Precompute nothing at build time; models/cache are mounted or downloaded on first run.
# Mount a volume at /root/.cache/huggingface to persist downloaded LLM weights.
# Mount a volume at /app/brain_package to provide exported skills.

ENV ARTNEURON_SOURCE=0
ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python3", "artneuron_robot.py"]
CMD ["run", "--source", "0", "--backend", "gpt2"]
