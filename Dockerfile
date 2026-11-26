FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY data/heart.csv ./data/heart.csv
COPY src/ ./src/
RUN python -m src.train

COPY app.py ./
COPY templates/ ./templates/

EXPOSE 8000

CMD ["sh", "-c", "exec fastapi run app.py --host 0.0.0.0 --port ${PORT:-8000}"]