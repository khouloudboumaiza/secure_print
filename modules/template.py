"""
Module 3 : Génération de Templates (template.py) — v8

CHANGEMENTS vs v7 :
  - Descripteur enrichi : poids gaussien par distance (au lieu de count brut)
  - Séparation ending/bifurcation dans le descripteur (double les bins type)
  - Angle relatif encodé sur 360° (pas 180°) — double la résolution angulaire
  - Second niveau : histogramme global des angles absolus (signature de la crête)
  - Average pooling conservé mais sur descripteur plus riche (dim = N_LOCAL2)
"""

import numpy as np
from typing import List, Tuple

Minutia = Tuple[int, int, float, str]  # (x, y, angle_deg, type)

# ── Paramètres ────────────────────────────────────────────────────────────────
R       = 50     # rayon de voisinage
NS      = 8      # bins direction spatiale
ND      = 4      # bins distance radiale
NA      = 8      # bins différence d'angle (360°)
NT      = 2      # bins type (ending / bifurcation)
NG      = 12     # bins histogramme global des angles absolus

N_LOCAL = NS * ND * NT + NA + NG   # 64 + 8 + 12 = 84
TEMPLATE_DIM = N_LOCAL
MAX_MIN = 40


def _gauss_weight(dist: float, sigma: float) -> float:
    return float(np.exp(-0.5 * (dist / sigma) ** 2))


def _select_minutiae(minutiae: List[Minutia], n: int) -> List[Minutia]:
    if len(minutiae) <= n:
        return list(minutiae)
    arr = np.array([[m[0], m[1]] for m in minutiae], dtype=np.float32)
    scores = [(np.linalg.norm(arr - arr[i], axis=1) < R).sum()
              for i in range(len(arr))]
    idx = np.argsort(scores)[-n:]
    return [minutiae[i] for i in sorted(idx)]


def _local_desc(ref: Minutia, others: List[Minutia]) -> np.ndarray:
    """
    Descripteur local enrichi :
      - spatial: NS×ND×NT bins, poids gaussien par distance
      - angle:   NA bins sur 360° (différence d'angle plein cercle)
      - global:  NG bins histogramme angles absolus des voisins
    """
    rx, ry, ra_deg, rtype = ref
    ra    = np.radians(ra_deg)          # angle plein 360°
    cos_a = np.cos(-ra)
    sin_a = np.sin(-ra)
    sigma = R * 0.5

    spatial = np.zeros(NS * ND * NT, dtype=np.float64)
    angles  = np.zeros(NA,           dtype=np.float64)
    global_ = np.zeros(NG,           dtype=np.float64)

    for nx, ny, na_deg, ntype in others:
        dx, dy = float(nx - rx), float(ny - ry)
        lx =  dx * cos_a - dy * sin_a
        ly =  dx * sin_a + dy * cos_a
        dist = np.sqrt(lx * lx + ly * ly)
        if dist < 1.0 or dist > R:
            continue

        w  = _gauss_weight(dist, sigma)
        db = min(int(dist / R * ND), ND - 1)
        theta = np.arctan2(ly, lx) % (2 * np.pi)
        sb    = min(int(theta / (2 * np.pi) * NS), NS - 1)

        # type bin : 0=ending, 1=bifurcation (ou autre)
        tb = 0 if str(ntype).lower() in ("ending", "end", "e", "0") else 1

        spatial[tb * NS * ND + db * NS + sb] += w

        # différence d'angle sur 360° (plein cercle, pas 180°)
        da = (na_deg - ra_deg + 360) % 360
        ab = min(int(da / 360.0 * NA), NA - 1)
        angles[ab] += w

        # histogramme global : angle absolu du voisin
        ga = (na_deg + 360) % 360
        gb = min(int(ga / 360.0 * NG), NG - 1)
        global_[gb] += w

    desc = np.concatenate([spatial, angles, global_])
    norm = np.linalg.norm(desc)
    if norm > 1e-9:
        desc /= norm
    return desc.astype(np.float32)


def generate_template(minutiae: List[Minutia]) -> np.ndarray:
    """
    Average pooling sur descripteurs locaux enrichis.
    dim = N_LOCAL = 84
    """
    if not minutiae:
        return np.zeros(TEMPLATE_DIM, dtype=np.float32)

    sel   = _select_minutiae(minutiae, MAX_MIN)
    descs = [
        _local_desc(sel[i], [sel[j] for j in range(len(sel)) if j != i])
        for i in range(len(sel))
    ]

    tmpl = np.mean(descs, axis=0).astype(np.float32)
    norm = np.linalg.norm(tmpl)
    if norm > 1e-9:
        tmpl /= norm
    return tmpl


def template_to_bytes(t: np.ndarray) -> bytes:
    return t.tobytes()


def template_from_bytes(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32).copy()