# Show-and-Tell Image Captioning (Attention & BiRNN Extensions)

## Overview
This repository implements and extends the classic **Show-and-Tell** neural image captioning architecture with progressive ablations spanning frozen CNN training, end-to-end CNN–RNN fine-tuning, attention mechanisms, and bidirectional RNN decoding on GPU (TensorFlow 1.15, Dockerized for reproducible training and evaluation).

---

## Prerequisites
- NVIDIA GPU driver >= 418
- [Docker](https://docs.docker.com/get-docker/) & [NVIDIA Docker runtime](https://github.com/NVIDIA/nvidia-docker)

---

## Quick Start with Docker

1. **Pull the official TF 1.15 GPU image**
   ```bash
   docker pull tensorflow/tensorflow:1.15.0-gpu-py3
   ```

2. **Clone and enter the repository**
   ```bash
   git clone https://github.com/ColinChan1366/Show_and_Tell_DEMO.git
   cd Show_and_Tell_DEMO
   ```

3. **Launch the container**
   ```bash
   docker run --gpus all -it --rm \
     -v $(pwd):/workspace \
     -w /workspace \
     -p 6006:6006 \
     tensorflow/tensorflow:1.15.0-gpu-py3 \
     bash
   ```

4. **Install dependencies inside the container**
   ```bash
   pip install -r requirements.txt
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

   # System libs for OpenCV
   apt-get update && apt-get install -y \
     libsm6 libxext6 libxrender-dev libgomp1 libglib2.0-0
   ```

5. **Clean old weights (optional)**
   ```bash
   rm -rf ./train/*.npy ./models/*
   ```

---

## Training Experiments

- **Experiment 1** — Frozen CNN + RNN decoder:
  ```bash
  python main.py --phase=train \
    --open_atten=False \
    --load_cnn \
    --cnn_model_file=vgg16_weights.npz
  ```

- **Experiment 2** — End-to-end fine-tuning (CNN & RNN from Experiment 1 checkpoint):
  ```bash
  python3 main.py --phase=train \
    --open_atten=False \
    --load \
    --model_file=./models/experiment_1/112900.npy \
    --train_cnn
  ```

- **Experiment 3** — Joint training from scratch (unfrozen CNN & RNN):
  ```bash
  python main.py --phase=train \
    --open_atten=False \
    --load_cnn \
    --train_cnn \
    --cnn_model_file=vgg16_weights.npz
  ```

- **Experiment 4** — Frozen CNN + RNN with Attention:
  ```bash
  python main.py --phase=train \
    --open_atten=True \
    --load_cnn \
    --cnn_model_file=vgg16_weights.npz
  ```

- **Experiment 5** — Frozen CNN + Bidirectional RNN with Attention:
  ```bash
  python main.py --phase=train \
    --open_atten=True \
    --load_cnn \
    --cnn_model_file=vgg16_weights.npz \
    --open_bidirection=True
  ```

---

## Monitoring with TensorBoard

Logs are written to `./summary` inside the container (mapped to host):

```bash
tensorboard --logdir=./summary/experiment_1 --host=0.0.0.0 --port=6006 &
```

Then open `http://localhost:6006` in your browser.

---

## Evaluation / Inference

```bash
python3 main.py --phase=test --model_file=./models/ckpt-1000000
```

---

## Notes
- The Docker image ships with CUDA 10.0 & cuDNN 7.4, compatible with TensorFlow 1.15.
- All Python packages listed in `requirements.txt` are installed inside the container.
- For Jupyter, add `-p 8888:8888` and run `jupyter notebook --ip 0.0.0.0 --allow-root`.
