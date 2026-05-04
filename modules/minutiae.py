# minutiae.py — v3
"""
Module 2 : Extraction des Minutiae
Corrections :
  - Orientation lue depuis orient_map (calculée sur image normalisée)
  - min_dist relevé à 15px (standard FVC2000)
  - Angle en 360° conservé (plein cercle pour le descripteur v8)
  - FIX : h, w forcés en int (évite OverflowError uint8)
  - AJOUT : compare_two_images() — compare les minuties de 2 images
"""

import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional

Minutia = Tuple[int, int, float, str]  # (x, y, angle_deg, type)


def _crossing_number(patch: np.ndarray) -> int:
    p = [
        patch[0, 1], patch[0, 2], patch[1, 2], patch[2, 2],
        patch[2, 1], patch[2, 0], patch[1, 0], patch[0, 0],
    ]
    p  = [1 if v > 0 else 0 for v in p]
    cn = 0
    for i in range(8):
        cn += abs(p[i] - p[(i + 1) % 8])
    return cn // 2


def extract_minutiae(skeleton: np.ndarray,
                     orient_map: Optional[np.ndarray] = None,
                     border: int = 12) -> List[Minutia]:
    """
    Détecte les minuties via Crossing Number.
    L'orientation est lue depuis orient_map si fourni,
    sinon estimée par Sobel local (fallback moins fiable).
    """
    skel = (skeleton > 0).astype(np.uint8)
    # FIX : forcer int pour éviter OverflowError sur uint8
    h = int(skel.shape[0])
    w = int(skel.shape[1])
    minutiae: List[Minutia] = []

    for y in range(border, h - border):
        for x in range(border, w - border):
            if skel[y, x] == 0:
                continue
            patch = skel[y - 1:y + 2, x - 1:x + 2]
            if patch.shape != (3, 3):
                continue
            cn = _crossing_number(patch)
            if cn not in (1, 3):
                continue

            if orient_map is not None:
                angle = float(orient_map[y, x])
            else:
                angle = _sobel_orientation(skel, x, y)

            mtype = "ending" if cn == 1 else "bifurcation"
            minutiae.append((x, y, angle, mtype))

    return minutiae


def _sobel_orientation(skel: np.ndarray, x: int, y: int,
                        radius: int = 8) -> float:
    h = int(skel.shape[0])
    w = int(skel.shape[1])
    x0, x1 = max(0, x - radius), min(w, x + radius)
    y0, y1 = max(0, y - radius), min(h, y + radius)
    patch = skel[y0:y1, x0:x1].astype(np.float32)
    gx    = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy    = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.degrees(np.arctan2(gy.mean(), gx.mean())) % 180)


def filter_minutiae(minutiae: List[Minutia],
                    min_dist: float = 15.0) -> List[Minutia]:
    if not minutiae:
        return []
    kept = [minutiae[0]]
    for m in minutiae[1:]:
        too_close = any(
            np.hypot(m[0] - k[0], m[1] - k[1]) < min_dist
            for k in kept
        )
        if not too_close:
            kept.append(m)
    return kept


def visualize_minutiae(image: np.ndarray,
                       minutiae: List[Minutia]) -> np.ndarray:
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for x, y, angle, mtype in minutiae:
        color = (0, 255, 0) if mtype == "ending" else (0, 0, 255)
        cv2.circle(vis, (x, y), 3, color, -1)
        rad = np.radians(angle)
        ex  = int(x + 8 * np.cos(rad))
        ey  = int(y + 8 * np.sin(rad))
        cv2.line(vis, (x, y), (ex, ey), color, 1)
    return vis


def print_minutiae_stats(raw: List[Minutia],
                         filtered: List[Minutia]) -> None:
    """Affiche les statistiques des minuties détectées."""
    n_endings_raw  = sum(1 for m in raw      if m[3] == "ending")
    n_bifurc_raw   = sum(1 for m in raw      if m[3] == "bifurcation")
    n_endings_filt = sum(1 for m in filtered if m[3] == "ending")
    n_bifurc_filt  = sum(1 for m in filtered if m[3] == "bifurcation")

    print("=" * 45)
    print("  STATISTIQUES MINUTIES")
    print("=" * 45)
    print(f"  Minuties brutes      : {len(raw):>5}")
    print(f"    dont endings       : {n_endings_raw:>5}")
    print(f"    dont bifurcations  : {n_bifurc_raw:>5}")
    print("-" * 45)
    print(f"  Minuties filtrées    : {len(filtered):>5}  (dist min 15px)")
    print(f"    dont endings       : {n_endings_filt:>5}")
    print(f"    dont bifurcations  : {n_bifurc_filt:>5}")
    print(f"  Taux de réduction    : {(1 - len(filtered)/max(len(raw),1))*100:>4.1f}%")
    print("=" * 45)


# ═══════════════════════════════════════════════════════════════
# COMPARAISON DE DEUX IMAGES — extraction + matching + affichage
# ═══════════════════════════════════════════════════════════════

def _find_correspondences(m1: List[Minutia], m2: List[Minutia],
                           dist_thresh : float = 25.0,
                           angle_thresh: float = 20.0) -> list:
    """
    Trouve les paires de minuties correspondantes entre deux images.
    Deux minuties matchent si :
      - Distance (x,y) < dist_thresh pixels
      - Différence d'angle < angle_thresh degrés
      - Même type (ending / bifurcation)
    """
    used2 = set()
    pairs = []
    for i, a in enumerate(m1):
        best_score, best_j = float("inf"), -1
        for j, b in enumerate(m2):
            if j in used2 or a[3] != b[3]:
                continue
            d_xy  = float(np.hypot(a[0]-b[0], a[1]-b[1]))
            d_ang = abs(a[2]-b[2]) % 180
            d_ang = min(d_ang, 180 - d_ang)
            if d_xy < dist_thresh and d_ang < angle_thresh:
                score = d_xy + d_ang * 0.5
                if score < best_score:
                    best_score, best_j = score, j
        if best_j >= 0:
            pairs.append((i, best_j, best_score))
            used2.add(best_j)
    return sorted(pairs, key=lambda p: p[2])


def _draw_on_image(image: np.ndarray,
                   minutiae: List[Minutia],
                   matched_idx: set) -> np.ndarray:
    """Dessine les minuties : cyan/orange si matchées, vert/rouge sinon."""
    vis = (cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
           if len(image.shape) == 2 else image.copy())
    for idx, (x, y, angle, mtype) in enumerate(minutiae):
        if idx in matched_idx:
            color  = (0, 220, 220) if mtype == "ending" else (0, 160, 255)
            radius, thick = 6, 2
        else:
            color  = (0, 160, 0) if mtype == "ending" else (0, 0, 180)
            radius, thick = 4, 1
        cv2.circle(vis, (x, y), radius, color, thick)
        rad = np.radians(angle)
        cv2.line(vis, (x, y),
                 (int(x + 10*np.cos(rad)), int(y + 10*np.sin(rad))),
                 color, 1)
    return vis


def compare_two_images(image_path1: str,
                       image_path2: str,
                       save_path: str = "comparison_result.png",
                       threshold: float = 0.79) -> dict:
    """
    Extrait les minuties de deux images, les compare et affiche les résultats.

    Args:
        image_path1 : première image (.tif / .bmp / .png)
        image_path2 : deuxième image
        save_path   : fichier image de sortie avec visualisation
        threshold   : seuil de décision (distance HOG)

    Returns:
        dict { accepted, distance, similarity, n_matches, ... }
    """
    import sys as _sys
    _HERE = Path(__file__).resolve().parent
    _sys.path.insert(0, str(_HERE))

    from preprocessor import preprocess
    from template     import generate_template
    from matcher      import euclidean_distance, cosine_similarity

    # ── Extraction ──────────────────────────────────────────────
    def _extract(path):
        print(f"  Traitement : {Path(path).name}")
        stages   = preprocess(path)
        raw_m    = extract_minutiae(stages["skeleton"],
                                    stages.get("orient_map"))
        filtered = filter_minutiae(raw_m)
        # Appel compatible avec toutes les versions de template.py
        try:
            tmpl = generate_template(image_path=path)
        except TypeError:
            try:
                tmpl = generate_template(image=stages["original"])
            except TypeError:
                tmpl = generate_template(filtered)
        return {
            "path"    : path,
            "name"    : Path(path).name,
            "original": stages["original"],
            "minutiae": filtered,
            "template": tmpl,
            "n_raw"   : len(raw_m),
            "n_filt"  : len(filtered),
            "n_end"   : sum(1 for m in filtered if m[3] == "ending"),
            "n_bif"   : sum(1 for m in filtered if m[3] == "bifurcation"),
        }

    d1 = _extract(image_path1)
    d2 = _extract(image_path2)

    # ── Correspondances minuties ────────────────────────────────
    pairs = _find_correspondences(d1["minutiae"], d2["minutiae"])

    # ── Score template HOG ──────────────────────────────────────
    dist     = euclidean_distance(d1["template"], d2["template"])
    sim      = cosine_similarity(d1["template"],  d2["template"])
    accepted = dist < threshold

    # ── Affichage terminal ──────────────────────────────────────
    print()
    print("=" * 55)
    print("  COMPARAISON DE MINUTIES")
    print("=" * 55)
    print(f"\n  Image 1 : {d1['name']}")
    print(f"    Minuties : {d1['n_filt']}  "
          f"({d1['n_end']} endings, {d1['n_bif']} bifurcations)")
    print(f"\n  Image 2 : {d2['name']}")
    print(f"    Minuties : {d2['n_filt']}  "
          f"({d2['n_end']} endings, {d2['n_bif']} bifurcations)")

    r1 = len(pairs) / max(d1["n_filt"], 1) * 100
    r2 = len(pairs) / max(d2["n_filt"], 1) * 100
    print(f"\n  Correspondances : {len(pairs)} paires")
    print(f"    {r1:.1f}% des minuties image 1  |  {r2:.1f}% image 2")

    if pairs:
        print(f"\n  Top 5 meilleures correspondances :")
        for i1, i2, score in pairs[:5]:
            a = d1["minutiae"][i1]
            b = d2["minutiae"][i2]
            print(f"    [{a[3]:<14}]  ({a[0]:3d},{a[1]:3d}) "
                  f"<-> ({b[0]:3d},{b[1]:3d})  score={score:.1f}")

    print(f"\n  Distance template HOG : {dist:.5f}  (seuil={threshold})")
    print(f"  Similarité cosinus    : {sim:.5f}")
    print()
    if accepted:
        print("  ✅  MEME PERSONNE")
    else:
        print("  ❌  PERSONNES DIFFERENTES")
    print("=" * 55)

    # ── Image de visualisation ──────────────────────────────────
    TARGET_H = 400
    h1, w1   = d1["original"].shape[:2]
    h2, w2   = d2["original"].shape[:2]
    s1, s2   = TARGET_H / h1, TARGET_H / h2
    w1s, w2s = int(w1*s1), int(w2*s2)

    img1 = cv2.resize(d1["original"], (w1s, TARGET_H))
    img2 = cv2.resize(d2["original"], (w2s, TARGET_H))

    m1s = [(int(m[0]*s1), int(m[1]*s1), m[2], m[3]) for m in d1["minutiae"]]
    m2s = [(int(m[0]*s2), int(m[1]*s2), m[2], m[3]) for m in d2["minutiae"]]

    vis1 = _draw_on_image(img1, m1s, {p[0] for p in pairs})
    vis2 = _draw_on_image(img2, m2s, {p[1] for p in pairs})

    GAP     = 40
    STATS_H = 100
    total_w = w1s + GAP + w2s
    canvas  = np.full((TARGET_H + STATS_H, total_w, 3), 30, dtype=np.uint8)
    canvas[:TARGET_H, :w1s]                 = vis1
    canvas[:TARGET_H, w1s+GAP:w1s+GAP+w2s] = vis2

    # Lignes de correspondance (en vert)
    for i1, i2, _ in pairs:
        cv2.line(canvas,
                 (m1s[i1][0], m1s[i1][1]),
                 (m2s[i2][0] + w1s + GAP, m2s[i2][1]),
                 (0, 255, 150), 1, cv2.LINE_AA)

    # Noms fichiers
    cv2.putText(canvas, d1["name"], (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.putText(canvas, d2["name"], (w1s+GAP+10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

    # Stats
    sy = TARGET_H + 12
    for i, line in enumerate([
        f"Image 1: {d1['n_filt']} minuties ({d1['n_end']} end, {d1['n_bif']} bif)",
        f"Image 2: {d2['n_filt']} minuties ({d2['n_end']} end, {d2['n_bif']} bif)",
        f"Correspondances: {len(pairs)}  |  Distance HOG: {dist:.4f}  |  Seuil: {threshold}",
    ]):
        cv2.putText(canvas, line, (10, sy + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    color_r = (0, 220, 80) if accepted else (0, 60, 220)
    cv2.putText(canvas,
                f"DECISION: {'MEME PERSONNE' if accepted else 'PERSONNES DIFFERENTES'}",
                (10, sy + 3*22 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_r, 2)

    cv2.imwrite(save_path, canvas)
    print(f"\n  Visualisation sauvegardee : {save_path}\n")

    return {
        "accepted"    : accepted,
        "distance"    : round(dist, 5),
        "similarity"  : round(sim,  5),
        "n_matches"   : len(pairs),
        "n_minutiae_1": d1["n_filt"],
        "n_minutiae_2": d2["n_filt"],
        "threshold"   : threshold,
    }


# ═══════════════════════════════════════════════════════════════
# LANCEMENT DIRECT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2:
        # Mode stats sur une seule image
        from preprocessor import preprocess
        result   = preprocess(sys.argv[1])
        raw_m    = extract_minutiae(result["skeleton"], result.get("orient_map"))
        filtered = filter_minutiae(raw_m)
        print_minutiae_stats(raw_m, filtered)
        vis = visualize_minutiae(result["original"], filtered)
        cv2.imwrite("debug_minutiae.png", vis)
        print("  Visualisation → debug_minutiae.png")

    elif len(sys.argv) == 3:
        # Mode comparaison de deux images
        compare_two_images(sys.argv[1], sys.argv[2])

    else:
        print("Usage :")
        print("  python minutiae.py image.tif               (stats)")
        print("  python minutiae.py image1.tif image2.tif   (comparaison)")