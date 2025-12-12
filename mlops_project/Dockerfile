# -----------------------------
# Dockerfile cho Flask + MLflow model
# -----------------------------
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy project files
COPY . /app

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose port
EXPOSE 5050

# Run Flask
CMD ["python", "app.py"]
