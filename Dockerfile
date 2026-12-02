FROM python:3.11-slim

WORKDIR /skill
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# The Agent supplies translations in /app/work; this entrypoint assembles and verifies.
ENTRYPOINT ["python", "scripts/assemble.py", "--input", "/input", "--work", "/app/work", "--output", "/app/output"]
