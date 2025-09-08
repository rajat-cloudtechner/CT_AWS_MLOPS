FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ec2_rightsizer ./ec2_rightsizer
COPY README.md .
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "ec2_rightsizer.cli", "--help"]
