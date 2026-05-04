"""
demo_enroll_verify.py
─────────────────────
Script de démonstration complet :
  1. Enrôle tous les sujets avec leur première image
  2. Teste l'authentification avec toutes les autres images
  3. Affiche un tableau récapitulatif

Usage :
  python demo_enroll_verify.py --db data/fvc2000/db1-B
  python demo_enroll_verify.py --db data/fvc2000/db1-B --threshold 0.75
"""
import sys, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent / "modules"))
from preprocessor    import preprocess
from minutiae        import extract_minutiae, filter_minutiae
from template        import generate_template, template_to_bytes
from encryption      import encrypt_template
from storage_manager import init_db, enroll_user, delete_user
from matcher         import authenticate_user, DEFAULT_THRESHOLD


def load_template(path: Path):
    try:
        return generate_template(image_path=str(path))
    except Exception as e:
        print(f"    [ERREUR] {path.name} — {e}")
        return None


def load_groups(db_path: Path) -> dict:
    files = []
    for ext in ("*.bmp","*.BMP","*.tif","*.TIF","*.png"):
        files.extend(db_path.glob(ext))
    groups = defaultdict(list)
    for f in sorted(files):
        groups[f.stem.split("_")[0]].append(f)
    return dict(sorted(groups.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",        required=True, help="Dossier .bmp FVC2000")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    db = Path(args.db)
    thr = args.threshold

    print("\n╔══════════════════════════════════════════════════╗")
    print("║   SecurePrint — Démo Enrôlement & Vérification  ║")
    print("╚══════════════════════════════════════════════════╝\n")
    print(f"  Dataset   : {db}")
    print(f"  Seuil     : {thr}\n")

    init_db()
    groups = load_groups(db)
    sids   = list(groups.keys())
    print(f"  Sujets    : {len(sids)} ({', '.join(sids)})\n")

    # ── Nettoyage DB avant démo ──────────────────────────────────────────────
    for sid in sids:
        delete_user(f"user_{sid}")

    # ────────────────────────────────────────────────────────────────────────
    # PHASE 1 : ENRÔLEMENT (première image de chaque sujet)
    # ────────────────────────────────────────────────────────────────────────
    print("─"*52)
    print("  PHASE 1 : ENRÔLEMENT")
    print("─"*52)

    enrolled = {}   # sid → template
    for sid, imgs in groups.items():
        ref_img = imgs[0]
        username = f"user_{sid}"
        print(f"  Enrôlement {username} ← {ref_img.name}")
        tmpl = load_template(ref_img)
        if tmpl is None:
            print(f"    ✗ Échec\n")
            continue
        raw = template_to_bytes(tmpl)
        enc = encrypt_template(raw, username)
        enroll_user(username, enc["ciphertext"], enc["salt"])
        enrolled[sid] = tmpl
        print(f"    ✓ Template chiffré stocké\n")

    # ────────────────────────────────────────────────────────────────────────
    # PHASE 2 : VÉRIFICATION
    # ────────────────────────────────────────────────────────────────────────
    print("─"*52)
    print("  PHASE 2 : VÉRIFICATION")
    print("─"*52)

    TP = FP = TN = FN = 0   # vrais/faux positifs/négatifs
    results = []

    for sid_query, imgs in groups.items():
        if sid_query not in enrolled:
            continue

        # Test avec TOUTES les images sauf la 1ère (déjà enrôlée)
        for img in imgs[1:]:
            tmpl_q = load_template(img)
            if tmpl_q is None:
                continue

            # Test 1 : vérification avec le BON utilisateur (doit ACCEPTER)
            username_correct = f"user_{sid_query}"
            res_genuine = authenticate_user(username_correct, tmpl_q, thr)
            label_g = "✓ ACCEPTÉ" if res_genuine["accepted"] else "✗ REFUSÉ "
            status_g = "OK" if res_genuine["accepted"] else "FRR"
            if res_genuine["accepted"]: TP += 1
            else:                       FN += 1

            print(f"  [GENUINE ] {img.name} → {username_correct}")
            print(f"             {label_g}  dist={res_genuine['distance']}  [{status_g}]")

            # Test 2 : vérification avec un AUTRE utilisateur (doit REFUSER)
            other_sids = [s for s in enrolled if s != sid_query]
            if other_sids:
                sid_other  = other_sids[0]
                username_wrong = f"user_{sid_other}"
                res_imp = authenticate_user(username_wrong, tmpl_q, thr)
                label_i = "✓ REFUSÉ " if not res_imp["accepted"] else "✗ ACCEPTÉ"
                status_i = "OK" if not res_imp["accepted"] else "FAR"
                if not res_imp["accepted"]: TN += 1
                else:                       FP += 1

                print(f"  [IMPOSTEUR] {img.name} → {username_wrong}")
                print(f"             {label_i}  dist={res_imp['distance']}  [{status_i}]")
            print()

    # ────────────────────────────────────────────────────────────────────────
    # BILAN
    # ────────────────────────────────────────────────────────────────────────
    total_g = TP + FN
    total_i = TN + FP

    print("═"*52)
    print("  BILAN")
    print("═"*52)
    print(f"  Genuine  : {TP}/{total_g} acceptés correctement")
    print(f"  Imposteur: {TN}/{total_i} refusés correctement")

    if total_g > 0 and total_i > 0:
        far = FP / total_i * 100
        frr = FN / total_g * 100
        print(f"\n  FAR (faux positifs) : {far:.1f}%  ← doit être proche de 0%")
        print(f"  FRR (faux négatifs) : {frr:.1f}%  ← doit être proche de 0%")

        if far == 0 and frr == 0:
            print("\n  ✅ PARFAIT — le système fonctionne correctement !")
        elif far > 10:
            print(f"\n  ⚠ FAR trop élevé → abaissez le seuil")
            print(f"    Essayez : python demo_enroll_verify.py --db {db} --threshold {thr-0.05:.2f}")
        elif frr > 20:
            print(f"\n  ⚠ FRR trop élevé → augmentez le seuil")
            print(f"    Essayez : python demo_enroll_verify.py --db {db} --threshold {thr+0.05:.2f}")

    # Nettoyage
    for sid in enrolled:
        delete_user(f"user_{sid}")
    print()

if __name__ == "__main__":
    main()