FROM python:3.9-slim

WORKDIR /opt/ml/code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/

ENV PYTHONPATH=/opt/ml/code

ENTRYPOINT ["python", "src/training/train.py"]
