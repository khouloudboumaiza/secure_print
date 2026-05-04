# preprocessor.py — v2
"""
Module 1 : Acquisition et Prétraitement
Corrections :
  - Nettoyage morphologique avant squelettisation (supprime artefacts)
  - Orientation estimée sur image normalisée (pas le squelette)
  - Lissage gaussien avant binarisation
"""

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image introuvable : {path}")
    return img


def normalize_contrast(img: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def binarize(img: np.ndarray) -> np.ndarray:
    # Léger flou avant Otsu pour réduire le bruit
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Nettoyage morphologique : supprime petits artefacts isolés
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return binary


def skeletonize(binary: np.ndarray) -> np.ndarray:
    skel    = np.zeros_like(binary)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    temp    = binary.copy()
    while True:
        eroded = cv2.erode(temp, element)
        temp2  = cv2.dilate(eroded, element)
        temp2  = cv2.subtract(temp, temp2)
        skel   = cv2.bitwise_or(skel, temp2)
        temp   = eroded.copy()
        if cv2.countNonZero(temp) == 0:
            break
    return skel


def compute_orientation_map(normalized: np.ndarray,
                             block_size: int = 16) -> np.ndarray:
    """
    Calcule la carte d'orientation des crêtes (en degrés)
    sur l'image normalisée — beaucoup plus fiable que Sobel sur squelette.
    Retourne un tableau float32 de même taille que l'image.
    """
    h, w   = normalized.shape
    gx     = cv2.Sobel(normalized.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy     = cv2.Sobel(normalized.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    # Double-angle pour éviter l'ambiguïté 0°/180°
    gxx    = cv2.GaussianBlur(gx * gx,   (block_size+1, block_size+1), 0)
    gyy    = cv2.GaussianBlur(gy * gy,   (block_size+1, block_size+1), 0)
    gxy    = cv2.GaussianBlur(gx * gy,   (block_size+1, block_size+1), 0)
    angle  = 0.5 * np.arctan2(2 * gxy, gxx - gyy)   # radians, [-π/2, π/2]
    angle_deg = (np.degrees(angle) % 180).astype(np.float32)
    return angle_deg


def preprocess(path: str) -> dict:
    original    = load_image(path)
    normalized  = normalize_contrast(original)
    binary      = binarize(normalized)
    skeleton    = skeletonize(binary)
    orient_map  = compute_orientation_map(normalized)
    return {
        "original"   : original,
        "normalized" : normalized,
        "binary"     : binary,
        "skeleton"   : skeleton,
        "orient_map" : orient_map,   # ← nouveau
    }


if __name__ == "__main__":
    import sys
    path   = sys.argv[1] if len(sys.argv) > 1 else "data/fvc2000/sample.bmp"
    result = preprocess(path)
    for name, img in result.items():
        cv2.imwrite(f"debug_{name}.png", img)
    print("[OK] Prétraitement terminé — fichiers debug_*.png générés")