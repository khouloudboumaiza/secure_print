"""
Module 4 : Coffre-fort Flou — Fuzzy Vault (fuzzy_vault.py)
Basé sur : Juels & Sudan (2002) "A Fuzzy Vault Scheme"
Implémentation pédagogique simplifiée.
"""

import numpy as np
import hashlib
from typing import List, Tuple

VaultPoint = Tuple[float, float]   # (x, y) sur le polynôme ou chaff


# ─────────────────────────────────────────────────────────────────────────────
# Polynôme secret
# ─────────────────────────────────────────────────────────────────────────────

def _secret_to_coefficients(secret: str, degree: int = 6) -> np.ndarray:
    """
    Dérive les coefficients d'un polynôme secret à partir d'une clé string.
    Utilise SHA-256 pour obtenir des valeurs déterministes.
    """
    seed = int(hashlib.sha256(secret.encode()).hexdigest(), 16) % (2**31)
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, degree + 1).astype(np.float32)


def _eval_poly(coeffs: np.ndarray, x: float) -> float:
    """Évalue P(x) = sum(c_i * x^i)."""
    result = 0.0
    for i, c in enumerate(coeffs):
        result += c * (x ** i)
    return float(result)


# ─────────────────────────────────────────────────────────────────────────────
# Création du Vault
# ─────────────────────────────────────────────────────────────────────────────

def create_vault(minutiae_x: np.ndarray,
                 secret: str,
                 n_chaff: int = 150,
                 degree: int = 6) -> List[VaultPoint]:
    """
    Crée un Fuzzy Vault :
      1. Génère un polynôme P à partir du secret
      2. Projette les x des minuties → points (x, P(x))   [vrais points]
      3. Ajoute n_chaff points factices (x_rand, y_rand)   [bruit]
      4. Mélange tout → vault non-distinguable

    Args:
        minutiae_x : tableau des coordonnées x normalisées des minuties
        secret     : clé textuelle de l'utilisateur
        n_chaff    : nombre de points factices
        degree     : degré du polynôme secret

    Returns:
        Liste de (x, y) mélangée (vrais + factices)
    """
    coeffs = _secret_to_coefficients(secret, degree)

    # Vrais points
    genuine: List[VaultPoint] = []
    for x in minutiae_x:
        y = _eval_poly(coeffs, float(x))
        genuine.append((float(x), y))

    # Points factices — tirés aléatoirement, y ≠ P(x)
    rng = np.random.default_rng(42)
    chaff: List[VaultPoint] = []
    attempts = 0
    while len(chaff) < n_chaff and attempts < n_chaff * 10:
        attempts += 1
        xr = rng.uniform(-1.5, 1.5)
        yr = rng.uniform(-5.0, 5.0)
        yr_real = _eval_poly(coeffs, xr)
        if abs(yr - yr_real) > 0.05:          # Suffisamment loin du polynôme
            chaff.append((float(xr), float(yr)))

    vault = genuine + chaff
    rng.shuffle(vault)
    return vault


# ─────────────────────────────────────────────────────────────────────────────
# Vérification / déverrouillage
# ─────────────────────────────────────────────────────────────────────────────

def unlock_vault(vault: List[VaultPoint],
                 query_x: np.ndarray,
                 secret: str,
                 threshold: float = 0.15,
                 degree: int = 6) -> dict:
    """
    Tente de déverrouiller le vault avec de nouvelles minuties (query).

    Processus :
      - Reconstruit P à partir du secret candidat
      - Compte les points du vault proches du polynôme pour les query_x
      - Si score suffisant → authentification réussie

    Returns:
        dict { "success": bool, "score": float, "matched": int }
    """
    coeffs = _secret_to_coefficients(secret, degree)
    matched = 0
    total = len(query_x)

    for x in query_x:
        y_poly = _eval_poly(coeffs, float(x))
        # Chercher un point du vault proche de (x, P(x))
        for vx, vy in vault:
            if abs(vx - float(x)) < 0.05 and abs(vy - y_poly) < threshold:
                matched += 1
                break

    score = matched / total if total > 0 else 0.0
    return {
        "success": score >= 0.4,   # Seuil : 40 % de correspondances
        "score"  : round(score, 4),
        "matched": matched,
        "total"  : total,
    }


if __name__ == "__main__":
    print("=== Test Fuzzy Vault ===")
    # Simulation : 20 minuties en x normalisé
    rng = np.random.default_rng(0)
    minutiae_x = rng.uniform(-1.0, 1.0, 20)

    secret = "cle_secrete_utilisateur"
    vault = create_vault(minutiae_x, secret, n_chaff=150)
    print(f"Vault créé : {len(vault)} points ({20} vrais + {len(vault)-20} factices)")

    # Test déverrouillage avec les mêmes minuties (légèrement bruitées)
    noisy_x = minutiae_x + rng.normal(0, 0.02, len(minutiae_x))
    result = unlock_vault(vault, noisy_x, secret)
    print(f"Déverrouillage (mêmes minuties + bruit) : {result}")

    # Test avec mauvaises minuties
    wrong_x = rng.uniform(-1.0, 1.0, 20)
    result2 = unlock_vault(vault, wrong_x, secret)
    print(f"Déverrouillage (mauvaises minuties)      : {result2}")
