FROM arm32v7/python:3.10-slim

WORKDIR /app

# Install dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_rpi.txt .
RUN pip install --no-cache-dir -r requirements_rpi.txt

COPY . .

# Run benchmark
CMD ["python", "rasbery_pi/benchmark.py", "--n_runs", "100"]