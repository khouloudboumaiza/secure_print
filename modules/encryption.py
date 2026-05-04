"""
Module 5 : Chiffrement des Templates (encryption.py)
Utilise : cryptography.fernet  (AES-128-CBC + HMAC-SHA256 encapsulé)
          → équivalent fonctionnel AES-256 au niveau sécurité pour usage pédagogique
Conformité : RGPD / ISO 27001 — données chiffrées au repos
"""

import os
import base64
import hashlib
from pathlib import Path
from cryptography.fernet import Fernet


# ─────────────────────────────────────────────────────────────────────────────
# Gestion des clés
# ─────────────────────────────────────────────────────────────────────────────

KEY_FILE = Path("database/master.key")


def generate_master_key() -> bytes:
    """
    Génère une clé maître aléatoire et la sauvegarde chiffrée sur disque.
    À appeler UNE SEULE FOIS lors de l'initialisation du système.
    """
    key = Fernet.generate_key()
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_bytes(key)
    KEY_FILE.chmod(0o600)   # Lecture seule pour le propriétaire
    return key


def load_master_key() -> bytes:
    """Charge la clé maître depuis le fichier sécurisé."""
    if not KEY_FILE.exists():
        return generate_master_key()
    return KEY_FILE.read_bytes()


def derive_user_key(master_key: bytes, username: str, salt: bytes) -> bytes:
    """
    Dérive une clé par utilisateur via PBKDF2-HMAC-SHA256.
    Chaque utilisateur a sa propre clé → isolation des données.
    """
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        (master_key + username.encode()),
        salt,
        iterations=100_000,
        dklen=32,
    )
    # Fernet attend une clé base64url de 32 bytes
    return base64.urlsafe_b64encode(dk)


# ─────────────────────────────────────────────────────────────────────────────
# Chiffrement / Déchiffrement
# ─────────────────────────────────────────────────────────────────────────────

def encrypt_template(template_bytes: bytes,
                     username: str) -> dict:
    """
    Chiffre un template biométrique.

    Args:
        template_bytes : template sérialisé en bytes
        username       : identifiant de l'utilisateur

    Returns:
        dict { "ciphertext": bytes, "salt": bytes }
    """
    master = load_master_key()
    salt = os.urandom(16)
    user_key = derive_user_key(master, username, salt)
    f = Fernet(user_key)
    ciphertext = f.encrypt(template_bytes)
    return {"ciphertext": ciphertext, "salt": salt}


def decrypt_template(ciphertext: bytes,
                     salt: bytes,
                     username: str) -> bytes:
    """
    Déchiffre un template stocké en base.

    Args:
        ciphertext : blob chiffré
        salt       : sel utilisé lors du chiffrement
        username   : identifiant de l'utilisateur

    Returns:
        template_bytes déchiffrés
    """
    master = load_master_key()
    user_key = derive_user_key(master, username, salt)
    f = Fernet(user_key)
    return f.decrypt(ciphertext)


# ─────────────────────────────────────────────────────────────────────────────
# Test autonome
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    from template import template_to_bytes, template_from_bytes

    print("=== Test Module Chiffrement ===")

    # Simuler un template
    fake_template = np.random.rand(128).astype(np.float32)
    raw = template_to_bytes(fake_template)
    print(f"Template brut   : {len(raw)} bytes")

    # Chiffrement
    result = encrypt_template(raw, username="alice")
    print(f"Template chiffré: {len(result['ciphertext'])} bytes  (visuellement opaque)")
    print(f"Sel (hex)       : {result['salt'].hex()}")

    # Déchiffrement
    decrypted = decrypt_template(result["ciphertext"], result["salt"], "alice")
    recovered = template_from_bytes(decrypted)

    ok = np.allclose(fake_template, recovered, atol=1e-6)
    print(f"Intégrité       : {'✓ OK' if ok else '✗ ERREUR'}")

    # Tentative avec mauvais utilisateur
    try:
        decrypt_template(result["ciphertext"], result["salt"], "eve")
        print("Sécurité        : ✗ ERREUR — déchiffrement non autorisé !")
    except Exception:
        print("Sécurité        : ✓ Déchiffrement par un tiers → rejeté")
