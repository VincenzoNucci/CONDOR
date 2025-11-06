FROM python:3.12-slim

COPY src/matrix_profiles/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/data
RUN mkdir -p /app/results

WORKDIR /app

COPY src/matrix_profiles/app/ .
ADD data/ data/


CMD ["python", "main.py"]
