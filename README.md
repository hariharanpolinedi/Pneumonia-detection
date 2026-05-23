# Pneumonia-detection

Chest X-ray pneumonia classification using a ResNet50V2 CNN with a full image-processing pipeline (CLAHE, denoising, segmentation) and a Streamlit web app for inference.

## Project structure

| Path | Description |
|------|-------------|
| `app.py` | Streamlit UI for uploading X-rays and running inference |
| `Pneumonia_DL_Optimised.ipynb` | Model training notebook |
| `Pneumonia_Inference.ipynb` | Inference / evaluation notebook |
| `Pneumonia_IP_FullDataset.ipynb` | Full-dataset preprocessing notebook |
| `results/` | Metrics plots, Grad-CAM, and `best_model.keras` (not in repo — see below) |
| `papers/` | Reference papers |

## Setup

```bash
pip install streamlit tensorflow opencv-python-headless numpy matplotlib pillow
```

Place your trained weights at `results/best_model.keras`, then run:

```bash
streamlit run app.py
```

## Data & model files

Large assets are **not** tracked in Git (GitHub file size limits):

- `chest_xray/` — raw dataset (~2.4 GB)
- `processed_xray/` — preprocessed images
- `results/best_model.keras` — trained model (~239 MB)

Add these locally after cloning, or use [Git LFS](https://git-lfs.github.com/) if you host them elsewhere.

## Notebooks

Open the `.ipynb` files in Jupyter or VS Code to reproduce training, preprocessing, and evaluation.
