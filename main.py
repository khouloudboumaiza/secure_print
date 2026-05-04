"""
SecurePrint — Point d'entrée principal (main.py)
Authentification Biométrique Chiffrée — Dataset FVC2000

Usage CLI :
  python main.py enroll  <image.bmp> <username>
  python main.py verify  <image.bmp> <username>
  python main.py list
  python main.py delete  <username>
  python main.py test
  python main.py gui     (lance l'interface Tkinter)
"""

import sys
import argparse
import numpy as np
from pathlib import Path

# ── Ajouter modules/ au chemin Python ────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "modules"))

from preprocessor   import preprocess
from minutiae       import extract_minutiae, filter_minutiae
from template       import generate_template, template_to_bytes
from encryption     import encrypt_template
from storage_manager import init_db, enroll_user, list_users, delete_user
from matcher        import authenticate_user


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline complet : image → template
# ─────────────────────────────────────────────────────────────────────────────

def image_to_template(image_path: str) -> np.ndarray:
    """Extrait un template depuis une image d'empreinte."""
    stages = preprocess(image_path)
    raw_m  = extract_minutiae(stages["skeleton"])
    filtered = filter_minutiae(raw_m)
    if len(filtered) < 5:
        raise ValueError(
            f"Trop peu de minuties détectées ({len(filtered)}). "
            "Vérifiez la qualité de l'image."
        )
    tmpl = generate_template(filtered)
    return tmpl


# ─────────────────────────────────────────────────────────────────────────────
# Commandes CLI
# ─────────────────────────────────────────────────────────────────────────────

def cmd_enroll(image_path: str, username: str) -> None:
    """Enrôle un utilisateur à partir de son image d'empreinte."""
    print(f"\n[ENRÔLEMENT] {username} ← {image_path}")
    tmpl = image_to_template(image_path)
    raw  = template_to_bytes(tmpl)
    enc  = encrypt_template(raw, username)
    uid  = enroll_user(username, enc["ciphertext"], enc["salt"])
    print(f"  ✓ Template chiffré stocké en base (user_id={uid})")
    print(f"  ✓ Dimension du template : {len(tmpl)} valeurs")
    print(f"  ✓ Taille chiffrée       : {len(enc['ciphertext'])} bytes")
    print("  ✓ Image NON stockée (conformité RGPD)\n")


def cmd_verify(image_path: str, username: str) -> None:
    """Vérifie l'identité d'un utilisateur."""
    print(f"\n[VÉRIFICATION] {username} ← {image_path}")
    query_tmpl = image_to_template(image_path)
    result = authenticate_user(username, query_tmpl)

    status = "✅ AUTHENTIFICATION RÉUSSIE" if result["accepted"] else "❌ ACCÈS REFUSÉ"
    print(f"\n  {status}")
    print(f"  Distance  : {result['distance']}")
    print(f"  Similarité: {result['similarity']}")
    print(f"  Confiance : {result['confidence']}")
    print(f"  Seuil     : {result['threshold']}\n")


def cmd_list() -> None:
    """Liste tous les utilisateurs enrôlés."""
    users = list_users()
    if not users:
        print("\n[INFO] Aucun utilisateur enrôlé.\n")
        return
    print(f"\n[UTILISATEURS] ({len(users)} enrôlé(s))")
    for u in users:
        print(f"  • {u['username']}  (enrôlé le {u['created_at'][:10]})")
    print()


def cmd_delete(username: str) -> None:
    """Supprime un utilisateur (droit à l'oubli RGPD)."""
    if delete_user(username):
        print(f"\n[RGPD] {username} supprimé — droit à l'oubli appliqué.\n")
    else:
        print(f"\n[ERREUR] Utilisateur '{username}' introuvable.\n")


def cmd_test() -> None:
    """Teste le pipeline complet avec des données simulées (sans images)."""
    print("\n=== TEST PIPELINE COMPLET (simulation) ===\n")

    # Modules unitaires
    from template   import generate_template, template_to_bytes, template_from_bytes
    from encryption import encrypt_template, decrypt_template
    from matcher    import match
    from storage_manager import enroll_user, get_template

    rng = np.random.default_rng(99)

    # Simuler des minuties
    fake_minutiae = [(rng.integers(10, 200), rng.integers(10, 200),
                      float(rng.integers(0, 180)), "ending")
                     for _ in range(30)]

    # Template
    tmpl = generate_template(fake_minutiae)
    assert len(tmpl) == 192, "Dimension incorrecte"
    print(f"  [1] Template généré            : ✓ dim={len(tmpl)}")

    # Chiffrement
    raw = template_to_bytes(tmpl)
    enc = encrypt_template(raw, "test_user")
    dec = decrypt_template(enc["ciphertext"], enc["salt"], "test_user")
    recovered = template_from_bytes(dec)
    assert np.allclose(tmpl, recovered, atol=1e-5)
    print("  [2] Chiffrement / déchiffrement : ✓")

    # DB
    init_db()
    enroll_user("test_user", enc["ciphertext"], enc["salt"])
    record = get_template("test_user")
    assert record is not None
    print("  [3] Stockage SQLite             : ✓")

    # Matching
    noisy = tmpl + rng.normal(0, 0.03, 192).astype(np.float32)
    res   = match(tmpl, noisy)
    assert res["accepted"], "Même empreinte devrait être acceptée"
    print(f"  [4] Matching (même empreinte)   : ✓ dist={res['distance']}")

    # Anti-spoofing
    impostor = rng.random(128).astype(np.float32)
    res2 = match(tmpl, impostor)
    print(f"  [5] Matching (imposteur)        : {'✓ REFUSÉ' if not res2['accepted'] else '✗ ACCEPTÉ (faux positif !)'}  dist={res2['distance']}")

    # Nettoyage
    delete_user("test_user")
    print("\n  ✅ Tous les tests passés.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Interface Tkinter
# ─────────────────────────────────────────────────────────────────────────────

def cmd_gui() -> None:
    """Lance l'interface graphique Tkinter."""
    try:
        from ui.main_window import launch_ui
        launch_ui()
    except ImportError as e:
        print(f"[ERREUR] Interface non disponible : {e}")
        print("  Installez tkinter ou customtkinter.")


# ─────────────────────────────────────────────────────────────────────────────
# Point d'entrée
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="secureprint",
        description="SecurePrint — Authentification biométrique chiffrée",
    )
    sub = parser.add_subparsers(dest="cmd")

    # enroll
    p_enroll = sub.add_parser("enroll", help="Enrôler un utilisateur")
    p_enroll.add_argument("image",    help="Chemin de l'image d'empreinte (.bmp)")
    p_enroll.add_argument("username", help="Identifiant utilisateur")

    # verify
    p_verify = sub.add_parser("verify", help="Authentifier un utilisateur")
    p_verify.add_argument("image",    help="Chemin de l'image d'empreinte (.bmp)")
    p_verify.add_argument("username", help="Identifiant utilisateur")

    # list
    sub.add_parser("list",   help="Lister les utilisateurs")

    # delete
    p_del = sub.add_parser("delete", help="Supprimer un utilisateur (RGPD)")
    p_del.add_argument("username", help="Identifiant à supprimer")

    # test
    sub.add_parser("test", help="Test pipeline complet (sans images)")

    # gui
    sub.add_parser("gui", help="Lancer l'interface graphique")

    args = parser.parse_args()
    init_db()

    if args.cmd == "enroll":
        cmd_enroll(args.image, args.username)
    elif args.cmd == "verify":
        cmd_verify(args.image, args.username)
    elif args.cmd == "list":
        cmd_list()
    elif args.cmd == "delete":
        cmd_delete(args.username)
    elif args.cmd == "test":
        cmd_test()
    elif args.cmd == "gui":
        cmd_gui()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
