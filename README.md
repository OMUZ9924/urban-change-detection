# 🔄 Urban Change Detection

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Multi-temporal satellite change detection pipeline with an interactive Streamlit dashboard. Detects urban expansion, construction, and land cover transitions from Sentinel-2 imagery.

---

## Features

- 🛰️ Bi-temporal change detection from Sentinel-2 pairs
- 🧠 CNN-based change classifier (Siamese U-Net)
- 📊 Interactive Streamlit dashboard with before/after sliders
- 🗺️ Change heatmaps with categorical labels
- 📈 Statistical analysis of change areas
- 🐳 Docker support for deployment

## Demo

```bash
git clone https://github.com/OMUZ9924/urban-change-detection.git
cd urban-change-detection
pip install -r requirements.txt
streamlit run app.py
```

## Architecture

```mermaid
graph TD
    A[T1 Image] --> C[Shared Encoder]
    B[T2 Image] --> C
    C --> D[Feature Difference]
    D --> E[Decoder]
    E --> F[Change Map]
    F --> G[Streamlit Dashboard]
```

## Project Structure

```
urban-change-detection/
├── src/
│   ├── model.py         # Siamese U-Net for change detection
│   ├── dataset.py       # Bi-temporal dataset loader
│   ├── train.py         # Training script
│   ├── predict.py       # Inference on image pairs
│   └── metrics.py       # Change detection metrics
├── app.py               # Streamlit dashboard
├── configs/
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

## License

MIT
