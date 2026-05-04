"""
Module 7 : Authentification & Matching (matcher.py) — v6

Calibré pour template.py v6 (MCC-inspired, dim=2640) :
  genuine  dist ≈ 0.05 – 0.45
  imposteur dist ≈ 0.65 – 1.20
  → DEFAULT_THRESHOLD = 0.55
"""

import numpy as np

DEFAULT_THRESHOLD = 0.45


def euclidean_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    if len(v1) != len(v2):
        raise ValueError(f"Dimensions incompatibles : {len(v1)} vs {len(v2)}")
    return float(np.linalg.norm(v1 - v2))


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def match(template_stored: np.ndarray,
          template_query:  np.ndarray,
          threshold: float = DEFAULT_THRESHOLD) -> dict:
    dist     = euclidean_distance(template_stored, template_query)
    sim      = cosine_similarity(template_stored, template_query)
    accepted = dist < threshold

    if accepted:
        ratio = dist / threshold
        confidence = "TRÈS FORT" if ratio < 0.35 else ("FORT" if ratio < 0.65 else "MOYEN")
    else:
        confidence = f"REFUSÉ (dist={dist:.3f} > seuil={threshold:.3f}, écart=+{dist-threshold:.3f})"

    return {
        "accepted"   : accepted,
        "distance"   : round(dist, 5),
        "similarity" : round(sim, 5),
        "threshold"  : threshold,
        "confidence" : confidence,
    }


def authenticate_user(username: str,
                      query_template: np.ndarray,
                      threshold: float = DEFAULT_THRESHOLD) -> dict:
    """
    Authentification sécurisée :
      1. Récupère le template LIÉ à ce username (SQL WHERE username=?)
      2. Déchiffre avec clé dérivée du username → InvalidToken si usurpation
      3. Vérifie la dimension (incompatibilité entre versions de template)
      4. Compare uniquement avec le template de cet utilisateur
    """
    from storage_manager import get_template
    from encryption      import decrypt_template
    from template        import template_from_bytes

    record = get_template(username)
    if record is None:
        return {"accepted": False, "distance": None, "similarity": None,
                "threshold": threshold, "confidence": "UTILISATEUR INCONNU",
                "username": username}

    try:
        raw = decrypt_template(record["ciphertext"], record["salt"], username)
    except Exception:
        return {"accepted": False, "distance": None, "similarity": None,
                "threshold": threshold, "confidence": "ERREUR DÉCHIFFREMENT",
                "username": username}

    stored = template_from_bytes(raw)

    if len(stored) != len(query_template):
        return {"accepted": False, "distance": None, "similarity": None,
                "threshold": threshold,
                "confidence": (f"INCOMPATIBLE dim={len(stored)} vs {len(query_template)}"
                               f" → Supprimez et ré-enrôlez."),
                "username": username}

    result = match(stored, query_template, threshold)
    result["username"] = username
    return result