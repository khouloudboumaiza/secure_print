"""
calibrate.py — Calibration du seuil sur vos vraies images FVC2000.
Usage : python calibrate.py
"""
import sys
from pathlib import Path
from collections import defaultdict

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / "modules"))

import numpy as np
from preprocessor import preprocess
from minutiae     import extract_minutiae, filter_minutiae
from template     import generate_template, TEMPLATE_DIM

def find_db():
    base = SCRIPT_DIR / "data" / "fvc2000"
    for sub in ["db1-B", "db1_B", "DB1_B", "DB2_B", "DB3_B", "DB4_B"]:
        p = base / sub
        if p.exists() and any(p.glob("*.[bt][im][pf]*")):
            return p
    raise FileNotFoundError("Dossier FVC2000 introuvable")

def pipe(path):
    try:
        s = preprocess(str(path))
        m = filter_minutiae(extract_minutiae(s["skeleton"]))
        return generate_template(m) if len(m) >= 5 else None
    except Exception as e:
        print(f"  [ERR] {Path(path).name}: {e}")
        return None

db     = find_db()
files  = []
for ext in ("*.bmp", "*.tif", "*.tiff", "*.png"):
    files.extend(db.glob(ext))
grps = defaultdict(list)
for f in sorted(files):
    grps[f.stem.split("_")[0]].append(f)
sids = [s for s, imgs in grps.items() if len(imgs) >= 2]

print(f"Base           : {db}")
print(f"Sujets ≥2 imgs : {len(sids)}")
print(f"Template dim   : {TEMPLATE_DIM}\n")

print("Calcul des templates de référence...")
refs = {}
for sid in sids:
    t = pipe(grps[sid][0])
    if t is not None:
        refs[sid] = t
        sys.stdout.write(f"\r  {len(refs)}/{len(sids)}")
        sys.stdout.flush()
print(f"\n  {len(refs)} templates OK\n")

g_dists, i_dists = [], []
for sid, ref in refs.items():
    for img in grps[sid][1:]:
        t = pipe(img)
        if t is not None:
            g_dists.append(float(np.linalg.norm(ref - t)))
    for other in refs:
        if other != sid:
            i_dists.append(float(np.linalg.norm(ref - refs[other])))
            break

g, i = np.array(g_dists), np.array(i_dists)
print(f"Paires genuines  : {len(g)}")
print(f"Paires imposteurs: {len(i)}\n")
print("═"*55)
print("  STATISTIQUES")
print("═"*55)
print(f"  Genuines  : min={g.min():.4f}  mean={g.mean():.4f}  max={g.max():.4f}")
print(f"  Imposteurs: min={i.min():.4f}  mean={i.mean():.4f}  max={i.max():.4f}")
gap = i.min() - g.max()
print(f"  GAP       : {gap:.4f}  {'✓ séparable' if gap > 0 else '✗ overlap'}\n")

# Seuil EER
thresholds = np.linspace(min(g.min(), i.min()), max(g.max(), i.max()), 500)
best_thr, best_diff = thresholds[0], 1.0
for thr in thresholds:
    diff = abs((i < thr).mean() - (g >= thr).mean())
    if diff < best_diff:
        best_diff = diff
        best_thr  = thr

far = float((i < best_thr).mean()) * 100
frr = float((g >= best_thr).mean()) * 100

print("═"*55)
print("  RÉSULTATS")
print("═"*55)
print(f"  Seuil EER optimal : {best_thr:.4f}")
print(f"  FAR={far:.1f}%  FRR={frr:.1f}%  EER≈{(far+frr)/2:.1f}%")
print()
if gap > 0:
    mid = (g.max() + i.min()) / 2
    print(f"  → Dans matcher.py : DEFAULT_THRESHOLD = {mid:.3f}")
else:
    print(f"  → Dans matcher.py : DEFAULT_THRESHOLD = {best_thr:.3f}")
    print(f"  ⚠ Overlap détecté — FAR sera non nul")
print()
print("  Supprimez tous les utilisateurs, ré-enrôlez, testez.")