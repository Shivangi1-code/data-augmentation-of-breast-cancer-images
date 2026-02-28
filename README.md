# data-augmentation-of-breast-cancer-images
We utilize the Mammogram Mastery dataset for breast cancer detection, comprising 745 images from multiple centers in Sulaymaniyah, Iraq. To enhance model generalization and prevent overfitting, we apply data augmentation including flipping, rotation, brightness/contrast adjustments, Gaussian noise, and elastic transformations.
mport sys
import subprocess

def pip_install(packages):
    for pkg in packages:
        try:
            __import__(pkg)
        except Exception:
            print(f"Installing {pkg} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

# Required packages: mahotas, albumentations, tensorflow, scikit-image (hog, lbp), joblib, tqdm
pip_install(["mahotas","albumentations","tqdm","joblib","skimage","tensorflow"])
import os
import shutil
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib

# image / feature libs
import mahotas
import albumentations as A

augmentor = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.25),
    A.Rotate(limit=12, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.GaussNoise(var_limit=(10,40), p=0.4),
    A.ElasticTransform(p=0.25, alpha=20, sigma=5, alpha_affine=5),
])

print("Augmenting non-cancer images into:", noncancer_balanced_dir )
i = 0
for fname in tqdm(sorted(os.listdir(orig_non_cancer_path))):
    if not fname.lower().endswith(("jpg","jpeg","png","tif","tiff")):
        continue
    src = os.path.join(orig_non_cancer_path, fname)
    img = cv2.imread(src)
    if img is None:
        print("Failed to read:", src); continue
    # convert to RGB
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # save original copy
    cv2.imwrite(os.path.join(noncancer_balanced_dir , f"orig_{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    # generate augmentations
    for k in range(6):
        aug = augmentor(image=img)["image"]
        outpath = os.path.join(noncancer_balanced_dir, f"aug_{i}_{k}.jpg")
        cv2.imwrite(outpath, cv2.cvtColor(aug, cv2.COLOR_RGB2BGR))
    i += 1

print("non-Cancer augmentation done. Total files:", len(os.listdir(noncancer_balanced_dir )))
  A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.25),
    A.Rotate(limit=12, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.GaussNoise(var_limit=(10,40), p=0.4),
    A.ElasticTransform(p=0.25, alpha=20, sigma=5, alpha_affine=5),
])

print("Augmenting cancer images into:", cancer_balanced_dir)
i = 0
for fname in tqdm(sorted(os.listdir(orig_cancer_path))):
    if not fname.lower().endswith(("jpg","jpeg","png","tif","tiff")):
        continue
    src = os.path.join(orig_cancer_path, fname)
    img = cv2.imread(src)
    if img is None:
        print("Failed to read:", src); continue
    # convert to RGB
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # save original copy
    cv2.imwrite(os.path.join(cancer_balanced_dir, f"orig_{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    # generate augmentations
    for k in range(6):
        aug = augmentor(image=img)["image"]
        outpath = os.path.join(cancer_balanced_dir, f"aug_{i}_{k}.jpg")
        cv2.imwrite(outpath, cv2.cvtColor(aug, cv2.COLOR_RGB2BGR))
    i += 1

print("Cancer augmentation done. Total files:", len(os.listdir(cancer_balanced_dir)))
