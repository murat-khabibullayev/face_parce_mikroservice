FROM python:3.10-slim

WORKDIR /app

# No need to install libgl1-mesa-glx because we are using opencv-python-headless

# Install PyTorch CPU first to save space (since this is an open-source template)
RUN pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application and models
COPY app/ /app/app/
COPY models/ /app/models/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
