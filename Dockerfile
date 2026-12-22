FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 fonts-liberation && rm -rf /var/lib/apt/lists/*
WORKDIR /ledger
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["bash", "-c", "./fetch_data.sh && cd src && ./run_all.sh && cd .. && python compare_results.py"]
