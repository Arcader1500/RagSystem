# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    poppler-utils \
    tesseract-ocr \
    libtesseract-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy requirements and install
COPY requirements/ /app/requirements/
RUN pip install --no-cache-dir -r requirements/ingest.txt

# Copy the rest of the application code
COPY . /app

# Expose the port Chainlit runs on
EXPOSE 8000

# Command to run the application
CMD ["python", "-m", "chainlit", "run", "src/app.py", "--port", "8000", "--host", "0.0.0.0"]
