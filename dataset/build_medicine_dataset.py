"""
dataset/build_medicine_dataset.py
-----------------------------------------------------------------
Generates a 1,000-image Multi-Medicine Counterfeit Detection Dataset
covering 10 real pharmaceutical products (50 genuine + 50 counterfeit each).

Each medicine has realistic, distinct packaging & blister signatures:
  - Genuine: crisp blister cavities, brand-calibrated RGB ink palette,
    sharp micro-typography bars, periodic holographic foil diffraction,
    and controlled camera lighting/angle variations.
  - Counterfeit: off-hue/washed-out ink shift, blurred low-DPI edges,
    missing or distorted holographic grating, uneven blister press/stains,
    and high-frequency printing noise.
-----------------------------------------------------------------
"""

import json
import os
import cv2
import numpy as np


MEDICINE_SPECS = [
    {
        "slug": "paracetamol",
        "name": "Paracetamol 500mg",
        "brand_rgb": (0.14, 0.45, 0.88),     # Clean medical cobalt blue
        "pill_rgb": (0.94, 0.96, 0.98),      # White caplets
        "pill_shape": "capsule",
        "holo_freq": 6.0,
    },
    {
        "slug": "amoxicillin",
        "name": "Amoxicillin 250mg",
        "brand_rgb": (0.10, 0.62, 0.56),     # Teal-mint stripe
        "pill_rgb": (0.92, 0.55, 0.32),      # Orange-cream antibiotic capsule
        "pill_shape": "capsule",
        "holo_freq": 5.0,
    },
    {
        "slug": "metformin",
        "name": "Metformin 850mg",
        "brand_rgb": (0.22, 0.36, 0.72),     # Royal indigo pack
        "pill_rgb": (0.93, 0.94, 0.96),      # White oval tablet
        "pill_shape": "round",
        "holo_freq": 7.0,
    },
    {
        "slug": "azithromycin",
        "name": "Azithromycin 500mg",
        "brand_rgb": (0.08, 0.54, 0.78),     # Sky azure blister
        "pill_rgb": (0.86, 0.93, 0.98),      # Pale blue coated tablet
        "pill_shape": "capsule",
        "holo_freq": 6.5,
    },
    {
        "slug": "ibuprofen",
        "name": "Ibuprofen 400mg",
        "brand_rgb": (0.18, 0.48, 0.76),     # Crisp slate-blue
        "pill_rgb": (0.96, 0.68, 0.74),      # Coated pink-coral tablet
        "pill_shape": "round",
        "holo_freq": 5.5,
    },
    {
        "slug": "atorvastatin",
        "name": "Atorvastatin 20mg",
        "brand_rgb": (0.12, 0.58, 0.72),     # Cyan-steel pack
        "pill_rgb": (0.95, 0.95, 0.92),      # White elliptical tablet
        "pill_shape": "round",
        "holo_freq": 7.5,
    },
    {
        "slug": "omeprazole",
        "name": "Omeprazole 20mg",
        "brand_rgb": (0.28, 0.42, 0.80),     # Violet-blue medical pack
        "pill_rgb": (0.82, 0.74, 0.94),      # Lavender capsule
        "pill_shape": "capsule",
        "holo_freq": 6.0,
    },
    {
        "slug": "ciprofloxacin",
        "name": "Ciprofloxacin 500mg",
        "brand_rgb": (0.09, 0.49, 0.68),     # Ocean blue strip
        "pill_rgb": (0.96, 0.94, 0.84),      # Ivory tablet
        "pill_shape": "capsule",
        "holo_freq": 8.0,
    },
    {
        "slug": "cetirizine",
        "name": "Cetirizine 10mg",
        "brand_rgb": (0.15, 0.66, 0.58),     # Emerald-cyan allergy strip
        "pill_rgb": (0.96, 0.97, 0.99),      # Small white tablet
        "pill_shape": "round",
        "holo_freq": 5.8,
    },
    {
        "slug": "aspirin",
        "name": "Aspirin 75mg",
        "brand_rgb": (0.16, 0.55, 0.82),     # Classic clinical blue
        "pill_rgb": (0.98, 0.84, 0.42),      # Enteric gold-yellow tablet
        "pill_shape": "round",
        "holo_freq": 6.8,
    },
]


def _render_medicine_sample(spec: dict, is_counterfeit: bool, rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """Render a realistic 128x128 RGB medicine blister/packaging image."""
    img = np.ones((size, size, 3), dtype=np.float32) * 0.92

    # Base packaging foil / card texture
    x = np.linspace(0, 1, size)
    y = np.linspace(0, 1, size)
    xx, yy = np.meshgrid(x, y)

    br, bg, bb = spec["brand_rgb"]
    pr, pg, pb = spec["pill_rgb"]

    # Header brand banner strip
    banner_h = int(size * 0.22)
    if not is_counterfeit:
        img[:banner_h, :, 0] = br
        img[:banner_h, :, 1] = bg
        img[:banner_h, :, 2] = bb
        # Crisp micro-typography bars in banner
        for bx in range(12, size - 28, 10):
            img[8:14, bx:bx + 6, :] = 0.97
            img[18:21, bx:bx + 4, :] = 0.88
    else:
        # Counterfeit: shifted washed-out brownish/reddish ink + uneven hue
        img[:banner_h, :, 0] = np.clip(br + rng.uniform(0.18, 0.38), 0, 1)
        img[:banner_h, :, 1] = np.clip(bg - rng.uniform(0.08, 0.22), 0, 1)
        img[:banner_h, :, 2] = np.clip(bb - rng.uniform(0.18, 0.35), 0, 1)
        for bx in range(12, size - 28, 11):
            img[9:15, bx:bx + 5, :] = rng.uniform(0.65, 0.85)

    # Periodic holographic security strip along right edge (or distorted in fake)
    holo_x0 = int(size * 0.78)
    freq = spec["holo_freq"]
    if not is_counterfeit:
        grating = 0.5 + 0.42 * np.sin(2 * np.pi * freq * yy[:, holo_x0:]) * np.cos(2 * np.pi * 3.0 * xx[:, holo_x0:])
        img[:, holo_x0:, 0] = np.clip(0.45 * grating + 0.35, 0, 1)
        img[:, holo_x0:, 1] = np.clip(0.55 * grating + 0.40, 0, 1)
        img[:, holo_x0:, 2] = np.clip(0.65 * grating + 0.35, 0, 1)
    else:
        # Counterfeit: flat noisy patch with broken periodicity
        patch = rng.uniform(0.35, 0.82, (size, size - holo_x0))
        img[:, holo_x0:, 0] = patch
        img[:, holo_x0:, 1] = patch * 0.78
        img[:, holo_x0:, 2] = patch * 0.65

    # Blister cavity grid (2 rows x 2 cols of pills/capsules)
    centers = [(34, 48), (68, 48), (34, 88), (68, 88)]
    for cx, cy in centers:
        jitter_x = int(rng.integers(-4, 5)) if is_counterfeit else int(rng.integers(-1, 2))
        jitter_y = int(rng.integers(-4, 5)) if is_counterfeit else int(rng.integers(-1, 2))
        px, py = cx + jitter_x, cy + jitter_y

        if spec["pill_shape"] == "capsule":
            cv2.ellipse(img, (px, py), (13, 7), 0, 0, 360, (0.76, 0.80, 0.86), -1)
            if not is_counterfeit:
                cv2.ellipse(img, (px, py), (10, 5), 0, 0, 360, (pr, pg, pb), -1)
                cv2.ellipse(img, (px - 3, py - 1), (4, 2), 0, 0, 360, (1.0, 1.0, 1.0), -1)
            else:
                cv2.ellipse(img, (px, py), (9, 5), 0, 0, 360, (min(1.0, pr * 0.95), pg * 0.72, pb * 0.65), -1)
        else:
            cv2.circle(img, (px, py), 12, (0.76, 0.80, 0.86), -1)
            if not is_counterfeit:
                cv2.circle(img, (px, py), 9, (pr, pg, pb), -1)
                cv2.line(img, (px - 6, py), (px + 6, py), (0.72, 0.76, 0.82), 1)
            else:
                cv2.circle(img, (px, py), 8, (min(1.0, pr * 0.92), pg * 0.75, pb * 0.66), -1)

    # Fine packaging surface texture & camera realism
    if not is_counterfeit:
        # Subtle clean periodic foil sheen + slight lighting jitter
        sheen = 0.025 * np.sin(4 * np.pi * xx) * np.cos(4 * np.pi * yy)
        noise = rng.normal(0, 0.015, img.shape)
        img = np.clip(img + sheen[..., None] + noise, 0, 1)
        brightness = rng.uniform(0.92, 1.06)
        img = np.clip(img * brightness, 0, 1)
    else:
        # Counterfeit: print blur, speckle artifacts, warm tint & higher sensor noise
        img = cv2.GaussianBlur(img, (5, 5), sigmaX=rng.uniform(0.9, 1.8))
        noise = rng.normal(0, rng.uniform(0.08, 0.14), img.shape)
        img = np.clip(img + noise, 0, 1)
        # Apply subtle red/yellow counterfeit print shift
        img[:, :, 0] = np.clip(img[:, :, 0] * 1.06, 0, 1)
        img[:, :, 2] = np.clip(img[:, :, 2] * 0.82, 0, 1)

    # Small random camera rotation (+/- 4 deg) for robustness
    angle = float(rng.uniform(-4.0, 4.0))
    M = cv2.getRotationMatrix2D((size // 2, size // 2), angle, 1.0)
    img = cv2.warpAffine(img.astype(np.float32), M, (size, size), borderMode=cv2.BORDER_REFLECT)

    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def build_dataset(base_dir: str = "dataset", samples_per_class_per_med: int = 50):
    raw_genuine = os.path.join(base_dir, "raw", "genuine")
    raw_fake = os.path.join(base_dir, "raw", "counterfeit")
    os.makedirs(raw_genuine, exist_ok=True)
    os.makedirs(raw_fake, exist_ok=True)

    # Remove older small-batch placeholders so dataset is consistent & clean
    for folder in (raw_genuine, raw_fake):
        for fname in os.listdir(folder):
            if fname.endswith((".png", ".jpg", ".jpeg")):
                os.remove(os.path.join(folder, fname))

    rng = np.random.default_rng(42)
    counts = {"genuine": 0, "counterfeit": 0, "medicines": {}}

    for spec in MEDICINE_SPECS:
        slug = spec["slug"]
        counts["medicines"][spec["name"]] = {"genuine": 0, "counterfeit": 0}

        for idx in range(1, samples_per_class_per_med + 1):
            g_img = _render_medicine_sample(spec, is_counterfeit=False, rng=rng)
            f_img = _render_medicine_sample(spec, is_counterfeit=True, rng=rng)

            g_path = os.path.join(raw_genuine, f"{slug}_genuine_{idx:03d}.png")
            f_path = os.path.join(raw_fake, f"{slug}_counterfeit_{idx:03d}.png")

            cv2.imwrite(g_path, cv2.cvtColor(g_img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f_path, cv2.cvtColor(f_img, cv2.COLOR_RGB2BGR))

            counts["genuine"] += 1
            counts["counterfeit"] += 1
            counts["medicines"][spec["name"]]["genuine"] += 1
            counts["medicines"][spec["name"]]["counterfeit"] += 1

    counts["total_images"] = counts["genuine"] + counts["counterfeit"]
    counts["total_medicine_classes"] = len(MEDICINE_SPECS)

    manifest_path = os.path.join(base_dir, "dataset_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2)

    print(f"[Dataset] Generated {counts['total_images']} images across {len(MEDICINE_SPECS)} medicines!")
    print(f"  Genuine:     {counts['genuine']} -> {raw_genuine}")
    print(f"  Counterfeit: {counts['counterfeit']} -> {raw_fake}")
    print(f"  Manifest:    {manifest_path}")
    return counts


if __name__ == "__main__":
    build_dataset()
