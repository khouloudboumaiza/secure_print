"""
test_fvc2000.py — Script de test complet avec le dataset FVC2000
═══════════════════════════════════════════════════════════════════

Structure attendue du dataset FVC2000 :
  data/fvc2000/
    DB1_B/  (ou DB2_B / DB3_B / DB4_B)
      101_1.bmp  101_2.bmp  ... 101_8.bmp   ← sujet 1, 8 acquisitions
      102_1.bmp  102_2.bmp  ...
      ...
      110_1.bmp  110_2.bmp  ...              ← sujet 10 (DB_B = sous-ensemble)

Usage :
  python test_fvc2000.py                          # détection auto du dossier
  python test_fvc2000.py --db data/fvc2000/DB1_B  # dossier explicite
  python test_fvc2000.py --enroll-only             # enrôle sans évaluer EER
"""

import sys
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "modules"))

from preprocessor    import preprocess
from minutiae        import extract_minutiae, filter_minutiae
from template        import generate_template, template_to_bytes
from encryption      import encrypt_template, decrypt_template
from storage_manager import init_db, enroll_user, get_template, delete_user
from matcher         import match, DEFAULT_THRESHOLD
from template        import template_from_bytes


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires
# ─────────────────────────────────────────────────────────────────────────────

def find_db_folder() -> Path:
    """Détecte automatiquement un dossier DB*_B dans data/fvc2000/."""
    base = Path("data/fvc2000")
    for sub in ["db1-B", "DB2_B", "DB3_B", "DB4_B"]:
        p = base / sub
        if p.exists() and any(p.glob("*.tif")):
            return p
    # Tenter directement dans data/fvc2000/
    if base.exists() and any(base.glob("*.tif")):
        return base
    raise FileNotFoundError(
        "Aucun dossier FVC2000 trouvé.\n"
        "Placez les .bmp dans : data/fvc2000/DB1_B/ (ou DB2_B / DB3_B / DB4_B)"
    )


def extract_subject_id(filename: str) -> str:
    """Extrait l'ID sujet depuis le nom de fichier FVC2000 (ex: '101_3.bmp' → '101')."""
    return filename.split("_")[0]


from pathlib import Path

def load_all_images(db_path: Path) -> dict:
    """
    Charge et groupe toutes les images par sujet.
    Retourne : { subject_id: [Path, ...] }
    """

    # Extensions supportées (FVC utilise surtout .tif)
    image_files = []
    for ext in ("*.bmp", "*.tif", "*.tiff", "*.png"):
        image_files.extend(db_path.glob(ext))

    image_files = sorted(image_files)

    if not image_files:
        raise FileNotFoundError(
            f"Aucune image (.bmp/.tif/.png) trouvée dans {db_path}"
        )

    subjects: dict = {}

    for f in image_files:
        sid = extract_subject_id(f.name)
        subjects.setdefault(sid, []).append(f)

    return subjects


def img_to_tmpl(path: Path) -> np.ndarray | None:
    """Pipeline image → template. Retourne None en cas d'échec."""
    try:
        stages   = preprocess(str(path))
        raw_m    = extract_minutiae(stages["skeleton"])
        filtered = filter_minutiae(raw_m)
        if len(filtered) < 5:
            print(f"  [SKIP] {path.name} — trop peu de minuties ({len(filtered)})")
            return None
        return generate_template(filtered)
    except Exception as e:
        print(f"  [ERREUR] {path.name} — {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 : Enrôlement
# ─────────────────────────────────────────────────────────────────────────────

def phase_enroll(subjects: dict) -> dict:
    """
    Enrôle chaque sujet avec sa PREMIÈRE image (acquisition _1).
    Stocke le template chiffré en base SQLite.

    Retourne : { subject_id: template_np }
    """
    print("\n" + "═"*60)
    print("  PHASE 1 : ENRÔLEMENT (première acquisition par sujet)")
    print("═"*60)
    enrolled = {}

    for sid, images in subjects.items():
        ref_img = images[0]    # La première image = référence
        username = f"subject_{sid}"
        tmpl = img_to_tmpl(ref_img)
        if tmpl is None:
            continue

        raw = template_to_bytes(tmpl)
        enc = encrypt_template(raw, username)
        enroll_user(username, enc["ciphertext"], enc["salt"])
        enrolled[sid] = tmpl
        print(f"  ✓ Sujet {sid} enrôlé  ({ref_img.name})")

    print(f"\n  Total enrôlés : {len(enrolled)} / {len(subjects)} sujets\n")
    return enrolled


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 : Évaluation (EER approximatif)
# ─────────────────────────────────────────────────────────────────────────────

def phase_evaluate(subjects: dict, enrolled: dict,
                   threshold: float = DEFAULT_THRESHOLD) -> dict:
    """
    Calcule les métriques FAR / FRR / EER sur l'ensemble du dataset.

    Genuine scores  : même sujet, images ≠ de la référence
    Impostor scores : sujet différent, image aléatoire
    """
    print("═"*60)
    print("  PHASE 2 : ÉVALUATION — FAR / FRR / EER")
    print("═"*60)

    genuine_dists  = []
    impostor_dists = []
    subject_ids    = list(enrolled.keys())

    for sid, images in subjects.items():
        if sid not in enrolled:
            continue
        stored_tmpl = enrolled[sid]

        # ── Genuine (même sujet, autres acquisitions) ──
        for img in images[1:]:      # On saute la référence (images[0])
            q_tmpl = img_to_tmpl(img)
            if q_tmpl is None:
                continue
            dist = np.linalg.norm(stored_tmpl - q_tmpl) / np.sqrt(len(stored_tmpl))
            genuine_dists.append(dist)

        # ── Impostor (sujet différent, 1 image) ──
        for other_sid in subject_ids:
            if other_sid == sid:
                continue
            other_images = subjects[other_sid]
            q_tmpl = img_to_tmpl(other_images[0])
            if q_tmpl is None:
                continue
            dist = np.linalg.norm(stored_tmpl - q_tmpl) / np.sqrt(len(stored_tmpl))
            impostor_dists.append(dist)
            break   # 1 imposteur par sujet (pour la rapidité)

    g = np.array(genuine_dists)
    i = np.array(impostor_dists)

    # FAR et FRR à différents seuils
    thresholds = np.linspace(0.05, 0.80, 200)
    best_eer   = 1.0
    best_thr   = threshold

    results = []
    for thr in thresholds:
        far = (i < thr).mean()      # Imposteurs acceptés
        frr = (g >= thr).mean()     # Genuins refusés
        eer_approx = abs(far - frr)
        results.append((thr, far, frr, eer_approx))
        if eer_approx < abs(best_eer - 0):
            best_eer = (far + frr) / 2
            best_thr = thr

    # Résultats au seuil choisi
    far_at_thr = (i < threshold).mean()
    frr_at_thr = (g >= threshold).mean()

    print(f"\n  Genuine scores  : {len(g)} comparaisons")
    print(f"    Moyenne : {g.mean():.4f}  Std : {g.std():.4f}")
    print(f"  Impostor scores : {len(i)} comparaisons")
    print(f"    Moyenne : {i.mean():.4f}  Std : {i.std():.4f}")
    print(f"\n  Seuil utilisé   : {threshold:.2f}")
    print(f"  FAR             : {far_at_thr*100:.2f}%  (faux positifs)")
    print(f"  FRR             : {frr_at_thr*100:.2f}%  (faux négatifs)")
    print(f"\n  Seuil EER optimal : {best_thr:.3f}")
    print(f"  EER approximatif  : {best_eer*100:.2f}%\n")

    return {
        "genuine_dists" : g,
        "impostor_dists": i,
        "FAR"           : far_at_thr,
        "FRR"           : frr_at_thr,
        "EER"           : best_eer,
        "best_threshold": best_thr,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 : Rapport
# ─────────────────────────────────────────────────────────────────────────────

def print_report(metrics: dict) -> None:
    print("═"*60)
    print("  RAPPORT FINAL SecurePrint × FVC2000")
    print("═"*60)
    print(f"  FAR  (False Acceptance Rate) : {metrics['FAR']*100:.2f}%")
    print(f"  FRR  (False Rejection Rate)  : {metrics['FRR']*100:.2f}%")
    print(f"  EER  (Equal Error Rate)      : {metrics['EER']*100:.2f}%")
    print(f"  Seuil EER optimal            : {metrics['best_threshold']:.3f}")
    print()
    print("  Qualité biométrique :")
    eer = metrics["EER"] * 100
    if eer < 5:
        print("  ✅ Excellent  (EER < 5%)")
    elif eer < 10:
        print("  ✓  Bon        (EER < 10%)")
    elif eer < 20:
        print("  ⚠  Acceptable (EER < 20%)")
    else:
        print("  ✗  À améliorer (EER ≥ 20%) — vérifiez la qualité des images")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Test SecurePrint × FVC2000")
    parser.add_argument("--db",          default=None, help="Chemin du dossier DB*_B")
    parser.add_argument("--threshold",   type=float,   default=DEFAULT_THRESHOLD)
    parser.add_argument("--enroll-only", action="store_true")
    args = parser.parse_args()

    print("\n" + "╔"+"═"*58+"╗")
    print("║" + "  SecurePrint — Test complet FVC2000".center(58) + "║")
    print("╚"+"═"*58+"╝")

    # Initialisation
    init_db()

    # Localiser le dataset
    db_path = Path(args.db) if args.db else find_db_folder()
    print(f"\n  Dataset : {db_path}")

    # Charger les images
    subjects = load_all_images(db_path)
    print(f"  Sujets trouvés : {len(subjects)}")

    # Phase 1 : Enrôlement
    enrolled = phase_enroll(subjects)

    if args.enroll_only:
        print("  Mode --enroll-only : évaluation ignorée.\n")
        return

    if len(enrolled) < 2:
        print("  [ATTENTION] Pas assez de sujets pour évaluer FAR/EER.")
        print("  Vérifiez que le dossier contient bien plusieurs sujets.\n")
        return

    # Phase 2 : Évaluation
    metrics = phase_evaluate(subjects, enrolled, threshold=args.threshold)

    # Phase 3 : Rapport
    print_report(metrics)

    # Nettoyage optionnel
    cleanup = input("  Supprimer les données de test de la DB ? [o/N] ").strip().lower()
    if cleanup == "o":
        for sid in enrolled:
            delete_user(f"subject_{sid}")
        print("  ✓ DB nettoyée (droit à l'oubli RGPD)\n")


if __name__ == "__main__":
    main()
