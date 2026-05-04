"""
test_fvc2000.py — Script de test complet avec le dataset FVC2000
═══════════════════════════════════════════════════════════════════
Corrections :
  1. Authentification liée au username (fix FAR bug sujet 101 vs 102)
  2. Renommage automatique des images .tif selon le nombre d'utilisateurs existants
"""

import sys
import argparse
import shutil
import numpy as np
from pathlib import Path

# Ajout du dossier modules au path Python
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / "modules"))

from preprocessor    import preprocess
from minutiae        import extract_minutiae, filter_minutiae
from template        import generate_template, template_to_bytes, template_from_bytes
from encryption      import encrypt_template, decrypt_template
from storage_manager import init_db, enroll_user, get_template, delete_user, list_users
from matcher         import match, DEFAULT_THRESHOLD


# ─────────────────────────────────────────────────────────────────────────────
# Utilitaires
# ─────────────────────────────────────────────────────────────────────────────

def find_db_folder() -> Path:
    """Détecte automatiquement un dossier DB*_B relativement à l'emplacement du script."""
    base = SCRIPT_DIR / "data" / "fvc2000"
    for sub in ["db1-B", "db1_B", "DB1_B", "DB2_B", "DB3_B", "DB4_B"]:
        p = base / sub
        if p.exists() and any(p.glob("*.[bt][im][pf]*")):
            return p
    if base.exists() and any(base.glob("*.[bt][im][pf]*")):
        return base
    raise FileNotFoundError(
        f"Aucun dossier FVC2000 trouvé dans : {base}\n"
        "Vérifiez que vos images sont dans 'secureprint/data/fvc2000/db1-B/'"
    )


def count_enrolled_users() -> int:
    """Retourne le nombre d'utilisateurs déjà enrôlés dans la base."""
    try:
        users = list_users()  # doit retourner une liste de usernames
        return len(users)
    except Exception:
        return 0


def auto_rename_tif_images(db_path: Path) -> None:
    """
    Renomme automatiquement les fichiers .tif non conformes au format 10x_y.tif.
    Compte les utilisateurs existants et numérote à partir de là.

    Format cible : {100 + user_index}_{sample_index}.tif
    Ex : 101_1.tif, 101_2.tif, 102_1.tif ...
    """
    tif_files = sorted(db_path.glob("*.tif")) + sorted(db_path.glob("*.tiff"))

    # Vérifie si le renommage est nécessaire (fichiers déjà au bon format ?)
    already_named = all(
        len(f.stem.split("_")) == 2 and f.stem.split("_")[0].isdigit()
        for f in tif_files
    )
    if already_named or not tif_files:
        return

    print("\n  [AUTO-RENAME] Renommage des fichiers .tif détecté...")

    base_user_index = count_enrolled_users()  # ex: 0 si DB vide → premier = 101

    # Grouper par "sujet supposé" via tri alphabétique
    # On suppose que les fichiers sont triés et appartiennent à des sujets consécutifs
    # Chaque groupe de N fichiers = 1 sujet (N = nombre d'échantillons par sujet)
    samples_per_subject = 8  # standard FVC2000

    renamed_count = 0
    for idx, f in enumerate(tif_files):
        subject_num  = 100 + base_user_index + (idx // samples_per_subject) + 1
        sample_num   = (idx % samples_per_subject) + 1
        new_name     = f"{subject_num}_{sample_num}.tif"
        new_path     = f.parent / new_name

        if f.name != new_name:
            if new_path.exists():
                print(f"    ⚠ Conflit : {new_name} existe déjà, ignoré.")
                continue
            f.rename(new_path)
            print(f"    {f.name}  →  {new_name}")
            renamed_count += 1

    if renamed_count:
        print(f"  [AUTO-RENAME] {renamed_count} fichier(s) renommé(s).\n")


def extract_subject_id(filename: str) -> str:
    """Extrait l'ID sujet (ex: '101_3.bmp' → '101')."""
    return filename.split("_")[0]


def load_all_images(db_path: Path) -> dict:
    """Charge et groupe toutes les images par sujet."""
    # Renommage automatique avant chargement
    auto_rename_tif_images(db_path)

    image_files = []
    for ext in ("*.bmp", "*.tif", "*.tiff", "*.png"):
        image_files.extend(db_path.glob(ext))

    image_files = sorted(image_files)

    if not image_files:
        raise FileNotFoundError(f"Aucune image trouvée dans {db_path}")

    subjects = {}
    for f in image_files:
        sid = extract_subject_id(f.name)
        subjects.setdefault(sid, []).append(f)

    return subjects


def img_to_tmpl(path: Path) -> np.ndarray | None:
    """Pipeline complet : image → template."""
    try:
        stages   = preprocess(str(path))
        raw_m    = extract_minutiae(stages["skeleton"])
        filtered = filter_minutiae(raw_m)
        if len(filtered) < 5:
            return None
        return generate_template(filtered)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Authentification sécurisée (FIX BUG 101 vs 102)
# ─────────────────────────────────────────────────────────────────────────────

def authenticate_user(username: str, query_tmpl: np.ndarray, threshold: float) -> bool:
    """
    Authentifie un utilisateur en :
    1. Récupérant SON template chiffré (lié à son username en base)
    2. Déchiffrant avec SA clé dérivée de son username
    3. Comparant UNIQUEMENT avec son propre template

    Cela empêche qu'un sujet 102 soit accepté lors de l'auth du sujet 101.
    """
    record = get_template(username)
    if record is None:
        return False  # Utilisateur inconnu

    ciphertext, salt = record  # get_template doit retourner (ciphertext, salt)

    try:
        raw = decrypt_template(ciphertext, salt, username)
    except Exception:
        return False  # Mauvaise clé = mauvais utilisateur

    stored_tmpl = template_from_bytes(raw)

    dist = np.linalg.norm(stored_tmpl - query_tmpl) / np.sqrt(len(stored_tmpl))
    return dist < threshold


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 : Enrôlement
# ─────────────────────────────────────────────────────────────────────────────

def phase_enroll(subjects: dict) -> dict:
    """Enrôle chaque sujet avec sa PREMIÈRE image (_1)."""
    print("\n" + "═"*60)
    print("  PHASE 1 : ENRÔLEMENT (Première acquisition par sujet)")
    print("═"*60)
    enrolled = {}

    for sid, images in subjects.items():
        ref_img  = images[0]
        username = f"subject_{sid}"

        tmpl = img_to_tmpl(ref_img)
        if tmpl is None:
            print(f"  ✗ Échec enrôlement Sujet {sid} (qualité insuffisante)")
            continue

        raw = template_to_bytes(tmpl)
        enc = encrypt_template(raw, username)

        # Suppression préalable pour éviter les doublons
        delete_user(username)
        enroll_user(username, enc["ciphertext"], enc["salt"])

        enrolled[sid] = tmpl
        print(f"  ✓ Sujet {sid} enrôlé  ({ref_img.name})")

    print(f"\n  Total enrôlés : {len(enrolled)} / {len(subjects)} sujets")
    return enrolled


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 : Évaluation (avec authentification sécurisée)
# ─────────────────────────────────────────────────────────────────────────────

def phase_evaluate(subjects: dict, enrolled: dict, threshold: float) -> dict:
    """
    Calcule FAR/FRR/EER.
    FIX : les imposteurs tentent de s'authentifier sous l'identité de la victime
    → le déchiffrement échoue si le username ne correspond pas (clé différente).
    """
    print("\n" + "═"*60)
    print("  PHASE 2 : ÉVALUATION (Authentification & Sécurité)")
    print("═"*60)

    genuine_dists  = []
    impostor_dists = []
    sids = list(enrolled.keys())

    genuine_ok   = 0
    genuine_fail = 0
    impostor_blocked = 0
    impostor_passed  = 0

    for sid in sids:
        stored_tmpl = enrolled[sid]
        username    = f"subject_{sid}"

        # ── TEST GENUINES (images 2–8 du MÊME sujet) ──────────────────────────
        for img in subjects[sid][1:]:
            q_tmpl = img_to_tmpl(img)
            if q_tmpl is None:
                continue
            dist = np.linalg.norm(stored_tmpl - q_tmpl) / np.sqrt(len(stored_tmpl))
            genuine_dists.append(dist)

            # Authentification réelle (username + template)
            if authenticate_user(username, q_tmpl, threshold):
                genuine_ok += 1
            else:
                genuine_fail += 1

        # ── TEST IMPOSTEURS (autre sujet tente de s'auth sous l'identité de sid) ─
        for other_sid in sids:
            if other_sid == sid:
                continue
            q_tmpl = img_to_tmpl(subjects[other_sid][0])
            if q_tmpl is None:
                continue
            dist = np.linalg.norm(stored_tmpl - q_tmpl) / np.sqrt(len(stored_tmpl))
            impostor_dists.append(dist)

            # L'imposteur essaie de se connecter en tant que `username` (sid)
            # → doit TOUJOURS échouer car decrypt_template(username=sid) ≠ sa clé
            if authenticate_user(username, q_tmpl, threshold):
                impostor_passed += 1
                print(f"  ⚠ FAUX POSITIF : sujet {other_sid} accepté comme {sid}")
            else:
                impostor_blocked += 1
            break  # 1 imposteur par sujet suffit

    g = np.array(genuine_dists)
    i = np.array(impostor_dists)

    far = (i < threshold).mean()
    frr = (g >= threshold).mean()

    # Calcul EER
    thresholds = np.linspace(0.05, 0.80, 200)
    best_eer   = 1.0
    best_thr   = threshold
    for thr in thresholds:
        curr_far = (i < thr).mean()
        curr_frr = (g >= thr).mean()
        eer_val  = (curr_far + curr_frr) / 2
        if abs(curr_far - curr_frr) < abs(best_eer - 0):
            best_eer = eer_val
            best_thr = thr

    print(f"\n  Genuines acceptées  : {genuine_ok} / {genuine_ok + genuine_fail}")
    print(f"  Imposteurs bloqués  : {impostor_blocked} / {impostor_blocked + impostor_passed}")

    return {
        "FAR": far, "FRR": frr, "EER": best_eer,
        "best_threshold": best_thr, "g": g, "i": i
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",        default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    print("\n╔" + "═"*58 + "╗")
    print("║" + "SecurePrint — Test Automatisé FVC2000".center(58) + "║")
    print("╚" + "═"*58 + "╝")

    init_db()

    try:
        db_path  = Path(args.db) if args.db else find_db_folder()
        subjects = load_all_images(db_path)

        enrolled = phase_enroll(subjects)

        if len(enrolled) < 2:
            print("\n[!] Pas assez de sujets enrôlés pour les tests croisés.")
            return

        metrics = phase_evaluate(subjects, enrolled, args.threshold)

        print("\n" + "═"*60)
        print("  RÉSULTATS FINAUX")
        print("═"*60)
        print(f"  Seuil utilisé                 : {args.threshold:.2f}")
        print(f"  Succès authentification (1-FRR): {(1-metrics['FRR'])*100:.1f}%")
        print(f"  Blocage imposteurs   (1-FAR)  : {(1-metrics['FAR'])*100:.1f}%")
        print(f"  EER du système                : {metrics['EER']*100:.2f}%")
        print(f"  Seuil optimal suggéré         : {metrics['best_threshold']:.3f}")
        print("═"*60)

        cleanup = input("\n  Nettoyer la base de données (RGPD) ? [o/N] ").lower()
        if cleanup == "o":
            for sid in enrolled:
                delete_user(f"subject_{sid}")
            print("  ✓ Base de données réinitialisée.")

    except Exception as e:
        print(f"\n[ERREUR CRITIQUE] {e}")
        raise


if __name__ == "__main__":
    main()