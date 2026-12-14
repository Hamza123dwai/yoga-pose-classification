# Yoga Pose Classification with MediaPipe Keypoints

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square) ![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square) ![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square)

> تقدير وضعية جسم الإنسان وتصنيف وضعيات اليوغا عبر استخراج 33 نقطة مفصلية بـ MediaPipe ثم شبكة MLP.

**Human pose estimation** applied to sport. MediaPipe Pose extracts **33 body landmarks** (x, y, z, visibility) from each image. A lightweight **MLP** then classifies the yoga pose from these 132 features. This is much faster than a CNN on raw pixels, and it does not depend on background or clothing.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hamza123dwai/yoga-pose-classification/blob/main/notebooks/yoga82_pose_classification.ipynb)

## Results

Test set of 1,561 images: **accuracy 0.83 · weighted F1 0.83 · macro F1 0.82**.

## Pipeline

```text
Yoga-82 images ─► MediaPipe Pose (33 landmarks × 4) ─► CSV of keypoints
                                                       │
            Gradio demo ◄─ saved model + scaler ◄─ MLP (StandardScaler, class weights, early stopping)
```

- Checks landmark quality (33 points, coordinates within [0, 1]) and skips images where no pose is detected.
- Optional top-K class subset, class weights against imbalance, and a seed for reproducibility.
- Saves the model, scaler, label encoder and confusion matrix so the pipeline can be deployed.

## Repository structure

```text
notebooks/yoga82_pose_classification.ipynb
```

## Data

[Yoga-82](https://www.kaggle.com/datasets/akashrayhan/yoga-82), downloaded automatically with `kagglehub`.

## How to run

The notebooks were developed on **Google Colab** (GPU runtime recommended).

1. Open a notebook with the Colab badge above, or clone the repo:
   ```bash
   git clone https://github.com/Hamza123dwai/yoga-pose-classification.git
   cd yoga-pose-classification
   pip install -r requirements.txt
   ```
2. In Colab choose **Runtime → Change runtime type → GPU**.
3. Update the Google Drive paths at the top of each notebook (`/content/drive/MyDrive/...`) to where you keep the data.
4. Run the cells from top to bottom.

> Datasets and trained weights are not stored in this repository because of their size. Each notebook downloads or loads them as described in the **Data** section.
