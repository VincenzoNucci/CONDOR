FROM python:3.12-slim

RUN apt-get update && apt-get install -y git \
    && rm -rf /var/apt/cache/*

RUN pip install git+https://github.com/pingkoc/cutnorm.git

COPY src/condor/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /app/data
RUN mkdir -p /app/results

WORKDIR /app

COPY src/condor/app/ .
ADD data/ data/

CMD ["python", "main.py"]