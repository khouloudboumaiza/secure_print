"""
diagnostic.py — Lance dans le dossier secureprint/
Confirme si le pipeline est déterministe ou non.
Usage : python diagnostic.py
"""
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / "modules"))

import numpy as np
from preprocessor import preprocess
from minutiae     import extract_minutiae, filter_minutiae
from template     import generate_template

def pipeline(path: str) -> np.ndarray:
    s = preprocess(path)
    m = filter_minutiae(extract_minutiae(s["skeleton"]))
    return generate_template(m), len(m)

# Cherche 101_1.tif automatiquement
candidates = list(Path(SCRIPT_DIR / "data" / "fvc2000").rglob("101_1.*"))
if not candidates:
    candidates = list(Path(SCRIPT_DIR).rglob("101_1.*"))

if not candidates:
    print("[ERREUR] Impossible de trouver 101_1.tif")
    sys.exit(1)

img = str(candidates[0])
print(f"Image testée : {img}\n")

print("Test 1 : déterminisme (même image, 5 runs)")
print("─" * 50)
templates = []
for i in range(5):
    t, n = pipeline(img)
    templates.append(t)
    print(f"  Run {i+1} : {n} minuties  norme={np.linalg.norm(t):.6f}")

dists = []
for i in range(1, 5):
    d = float(np.linalg.norm(templates[0] - templates[i]))
    dists.append(d)
    print(f"  dist(run1, run{i+1}) = {d:.6f}  {'✓ identique' if d < 1e-5 else '✗ DIFFÉRENT — pipeline NON déterministe!'}")

print()
if max(dists) < 1e-5:
    print("✓ Pipeline DÉTERMINISTE — le problème vient du seuil uniquement.")
    print("  → Remplacez matcher.py (DEFAULT_THRESHOLD = 0.65) et ré-enrôlez.")
else:
    print("✗ Pipeline NON DÉTERMINISTE — c'est la vraie cause du bug!")
    print(f"  Distance max entre runs : {max(dists):.4f}")
    print("  → Votre preprocessor.py ou minutiae.py contient une source aléatoire.")
    print("  → Partagez preprocessor.py et minutiae.py pour corriger.")

# Bonus : test 101_1 vs 101_2
candidates2 = list(Path(SCRIPT_DIR / "data" / "fvc2000").rglob("101_2.*"))
if not candidates2:
    candidates2 = list(Path(SCRIPT_DIR).rglob("101_2.*"))

if candidates2:
    print()
    print("Test 2 : genuine distance (101_1 vs 101_2)")
    print("─" * 50)
    t2, n2 = pipeline(str(candidates2[0]))
    d_genuine = float(np.linalg.norm(templates[0] - t2))
    print(f"  dist = {d_genuine:.5f}  {'✓ ACCEPTÉ (< 0.65)' if d_genuine < 0.65 else '✗ REFUSÉ — seuil trop bas ou extraction instable'}")