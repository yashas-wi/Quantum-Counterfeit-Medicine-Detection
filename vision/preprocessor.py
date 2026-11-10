"""
vision/preprocessor.py
-----------------------------------------------------------------
Image Preprocessing Pipeline for Medicine Package Images.

Handles:
  - Image loading and normalization
  - Resizing and padding
  - Contrast enhancement (CLAHE)
  - Noise removal (Gaussian, Median, Bilateral)
  - Dataset augmentation (rotation, flip, brightness, etc.)
-----------------------------------------------------------------
"""

import numpy as np
import cv2
from PIL import Image, ImageEnhance
import os, glob
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


class MedicineImagePreprocessor:
    """
    Preprocessing pipeline for medicine package images.
    
    Args:
        target_size (tuple): Output image dimensions (H, W)
        normalize   (bool):  Normalize pixel values to [0,1]
        augment     (bool):  Apply data augmentation
    """

    def __init__(self, target_size: tuple = (64, 64),
                 normalize: bool = True,
                 augment: bool = False):
        self.target_size = target_size
        self.normalize   = normalize
        self.augment     = augment

    # --- Core Preprocessing -----------------------------------

    def load_image(self, path: str, mode: str = "RGB") -> np.ndarray:
        """Load image from disk as numpy array."""
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {path}")
        if mode == "RGB":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif mode == "GRAY":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def resize(self, image: np.ndarray) -> np.ndarray:
        """Resize with aspect ratio preservation + padding."""
        h, w  = image.shape[:2]
        th, tw = self.target_size

        # Scale factor maintaining aspect ratio
        scale = min(th / h, tw / w)
        new_h = int(h * scale)
        new_w = int(w * scale)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # Pad to target size (center)
        pad_h = (th - new_h) // 2
        pad_w = (tw - new_w) // 2

        if len(image.shape) == 3:
            padded = np.zeros((th, tw, image.shape[2]), dtype=np.uint8)
            padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
        else:
            padded = np.zeros((th, tw), dtype=np.uint8)
            padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized

        return padded

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            return clahe.apply(image)

    def denoise(self, image: np.ndarray, method: str = "bilateral") -> np.ndarray:
        """
        Remove noise from image.
        
        Methods:
          - bilateral: Preserves edges while smoothing
          - gaussian:  Simple Gaussian blur
          - median:    Effective for salt-and-pepper noise
        """
        if method == "bilateral":
            return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
        elif method == "gaussian":
            return cv2.GaussianBlur(image, (5, 5), 0)
        elif method == "median":
            return cv2.medianBlur(image, 5)
        return image

    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize pixel values to [0, 1] range."""
        return image.astype(np.float32) / 255.0

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline:
          load -> resize -> denoise -> enhance -> normalize
        """
        img = self.resize(image)
        img = self.denoise(img)
        img = self.enhance_contrast(img)
        if self.normalize:
            img = self.normalize_image(img)
        if self.augment:
            img = self.random_augment(img)
        return img

    def preprocess_from_path(self, path: str) -> np.ndarray:
        """Load and preprocess image from file path."""
        img = self.load_image(path, mode="RGB")
        return self.preprocess(img)

    # --- Data Augmentation ------------------------------------

    def random_augment(self, image: np.ndarray) -> np.ndarray:
        """Apply random augmentation for training data diversity."""
        img = image.copy()

        # Random horizontal flip
        if np.random.random() > 0.5:
            img = np.fliplr(img)

        # Random vertical flip
        if np.random.random() > 0.5:
            img = np.flipud(img)

        # Random rotation 15
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w  = img.shape[:2]
            M     = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            img   = cv2.warpAffine(img, M, (w, h),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT)

        # Random brightness adjustment
        if np.random.random() > 0.5:
            factor = np.random.uniform(0.7, 1.3)
            img    = np.clip(img * factor, 0, 1 if img.max() <= 1 else 255)

        # Random Gaussian noise
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 0.02, img.shape).astype(img.dtype)
            img   = np.clip(img + noise, 0, 1 if img.max() <= 1 else 255)

        return img.astype(np.float32)

    def augment_dataset(self, images: list, labels: list,
                         n_aug_per_sample: int = 5) -> tuple:
        """
        Augment a dataset by creating multiple copies per image.
        
        Useful when dataset is small (a common scenario in medicine
        counterfeit detection research).
        
        Args:
            images:            List of preprocessed image arrays
            labels:            Corresponding labels
            n_aug_per_sample:  Augmented copies per image
            
        Returns:
            tuple: (augmented_images, augmented_labels)
        """
        aug_images, aug_labels = list(images), list(labels)

        print(f"[Augment] Augmenting {len(images)} images "
              f" {n_aug_per_sample} -> {len(images) * (1 + n_aug_per_sample)} total")

        for img, lbl in tqdm(zip(images, labels), total=len(images),
                              desc="Augmenting"):
            for _ in range(n_aug_per_sample):
                aug_images.append(self.random_augment(img.copy()))
                aug_labels.append(lbl)

        return aug_images, aug_labels

    # --- Dataset Loading --------------------------------------

    def load_dataset(self, dataset_dir: str,
                     classes: list = ["genuine", "counterfeit"]) -> tuple:
        """
        Load all images from a dataset directory structure:
          dataset_dir/
            genuine/      -> label 0
            counterfeit/  -> label 1
        
        Returns:
            tuple: (images_array, labels_array, file_paths)
        """
        images, labels, paths = [], [], []

        for label_idx, class_name in enumerate(classes):
            class_dir = os.path.join(dataset_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"[Dataset] Warning: {class_dir} not found, skipping.")
                continue

            image_files = (glob.glob(os.path.join(class_dir, "*.jpg")) +
                           glob.glob(os.path.join(class_dir, "*.png")) +
                           glob.glob(os.path.join(class_dir, "*.jpeg")))

            print(f"[Dataset] Loading {len(image_files)} {class_name} images...")

            for fpath in tqdm(image_files, desc=f"  {class_name}"):
                try:
                    img = self.preprocess_from_path(fpath)
                    images.append(img)
                    labels.append(label_idx)
                    paths.append(fpath)
                except Exception as e:
                    print(f"[Dataset] Skip {fpath}: {e}")

        if not images:
            print("[Dataset] No images loaded. Check your dataset directory.")
            return np.array([]), np.array([]), []

        return np.array(images), np.array(labels), paths

    def generate_synthetic_dataset(self, n_per_class: int = 100,
                                    image_size: tuple = None) -> tuple:
        """
        Generate a synthetic dataset for testing when no real images exist.
        
        Genuine:     Smooth, regular textures (simulate clean packaging)
        Counterfeit: Noisy, irregular textures (simulate low-quality fakes)
        
        Returns:
            tuple: (images, labels)
        """
        if image_size is None:
            image_size = self.target_size

        images, labels = [], []
        print(f"[Synthetic] Generating {n_per_class*2} synthetic images...")

        np.random.seed(42)

        # Genuine: smooth gradient + mild noise
        for i in range(n_per_class):
            x = np.linspace(0, 1, image_size[1])
            y = np.linspace(0, 1, image_size[0])
            xx, yy = np.meshgrid(x, y)
            img = (0.5 + 0.3 * np.sin(4 * np.pi * xx) * np.cos(4 * np.pi * yy))
            img = np.clip(img + np.random.normal(0, 0.03, img.shape), 0, 1)
            img_rgb = np.stack([img * 0.9, img * 0.95, img], axis=-1)
            images.append(img_rgb.astype(np.float32))
            labels.append(0)

        # Counterfeit: heavy noise + irregular patterns
        for i in range(n_per_class):
            img = np.random.rand(*image_size)
            img = cv2.GaussianBlur(img.astype(np.float32), (3,3), 0)
            img = np.clip(img + np.random.normal(0, 0.15, img.shape), 0, 1)
            img_rgb = np.stack([img, img * 0.7, img * 0.6], axis=-1)
            images.append(img_rgb.astype(np.float32))
            labels.append(1)

        idx = np.random.permutation(len(images))
        return np.array(images)[idx], np.array(labels)[idx]


# ---------------------------------------------
# Quick test
# ---------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print("  Image Preprocessor - Demo")
    print("=" * 55)

    prep = MedicineImagePreprocessor(target_size=(64, 64), normalize=True, augment=True)

    # Generate synthetic data
    images, labels = prep.generate_synthetic_dataset(n_per_class=10)
    print(f"\nSynthetic dataset: {images.shape}, Labels: {np.unique(labels, return_counts=True)}")

    # Augment
    aug_imgs, aug_lbls = prep.augment_dataset(list(images), list(labels), n_aug_per_sample=3)
    print(f"After augmentation: {len(aug_imgs)} images")

    print("\n[[OK]] Preprocessor demo complete.")
