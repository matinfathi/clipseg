FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV HOST=0.0.0.0

# Combine apt-get update and install commands to reduce layers
RUN apt-get update && \
    apt-get install -y libgl1 git-lfs && \
    git lfs install && \
    git clone https://huggingface.co/CIDAS/clipseg-rd64-refined /app/clipseg-rd64-refined && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY detection.py main.py ./

# Combine pip install commands to reduce layers
RUN pip install --upgrade pip && \
    pip install --no-cache-dir \
    fastapi==0.115.7 \
    matplotlib==3.10.0 \
    opencv-python-headless==4.11.0.86 \
    pyqt6==6.8.0 \
    python-multipart==0.0.20 \
    scipy==1.15.1 \
    torchaudio==2.5.1 \
    torchvision==0.20.1 \
    transformers==4.48.0 \
    uvicorn==0.34.0

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
