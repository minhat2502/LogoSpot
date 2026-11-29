# LogoSpot prototype - FastAPI + giao dien HTML (chay GPU hoac CPU)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 YOLO_CONFIG_DIR=/tmp/ultralytics

# Thu vien he thong cho OpenCV (ultralytics keo opencv-python)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cung phien ban voi .venv da kiem thu; bo CUDA 12.6 di kem trong wheel (chay duoc ca khi may khong co GPU)
RUN pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY logospot_core.py app.py monitor.py anh_mau.py ./
COPY static ./static
# anh mau co nhan duoc gan tu may that (xem docker-compose.yml); thieu thi trang Nhan dien van chay
RUN mkdir -p /app/anh_mau_demo /app/ket_qua/nhat_ky_demo

EXPOSE 8000
# mot worker, moi lan mot anh (giong ban chay tay)
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
