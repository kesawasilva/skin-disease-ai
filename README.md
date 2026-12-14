# Skin Disease Detector 🩺

An AI tool that identifies common skin diseases from a photo and shows information
about the disease, its causes, and what to do.

> **Disclaimer:** Educational project only, not a medical device. Always consult a doctor.

## Features
- Upload or capture a skin photo and get the top 3 likely conditions with confidence
- Info on each condition: description, causes, treatment
- Private admin portal (local only) to add diseases, add images, edit info and retrain

## Tech
Python, PyTorch (EfficientNet-B0 transfer learning), Streamlit

## Setup
```bash
conda create -n skinai python=3.11 -y
conda activate skinai
pip install -r requirements.txt
```

## Train (needs your own dataset in data/train/<DiseaseName>/*.jpg)
```bash
python train.py
```

## Run the app
```bash
streamlit run app.py
```

## Run the admin portal (local only)
```bash
streamlit run admin_app.py --server.port 8502
```