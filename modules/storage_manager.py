"""
Module 6 : Base de Données Locale (storage_manager.py)
Technologie : SQLite3 (intégré Python)
Tables :
  users     → id, username, created_at
  templates → id, user_id, ciphertext (BLOB), salt (BLOB), created_at
"""

import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path("database/secureprint.db")


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Crée les tables si elles n'existent pas encore."""
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                username   TEXT    UNIQUE NOT NULL,
                created_at TEXT    NOT NULL
            );

            CREATE TABLE IF NOT EXISTS templates (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                ciphertext BLOB    NOT NULL,
                salt       BLOB    NOT NULL,
                created_at TEXT    NOT NULL
            );
        """)
    print("[DB] Tables initialisées")


# ─────────────────────────────────────────────────────────────────────────────
# Opérations CRUD
# ─────────────────────────────────────────────────────────────────────────────

def enroll_user(username: str,
                ciphertext: bytes,
                salt: bytes) -> int:
    """
    Enrôle un utilisateur et stocke son template chiffré.
    Si l'utilisateur existe déjà, remplace son template.

    Returns:
        user_id (int)
    """
    now = datetime.utcnow().isoformat()
    with get_connection() as conn:
        # Insérer ou ignorer l'utilisateur
        conn.execute(
            "INSERT OR IGNORE INTO users (username, created_at) VALUES (?,?)",
            (username, now),
        )
        row = conn.execute(
            "SELECT id FROM users WHERE username=?", (username,)
        ).fetchone()
        user_id = row["id"]

        # Supprimer l'ancien template s'il existe
        conn.execute("DELETE FROM templates WHERE user_id=?", (user_id,))

        # Insérer le nouveau template chiffré
        conn.execute(
            "INSERT INTO templates (user_id, ciphertext, salt, created_at) "
            "VALUES (?,?,?,?)",
            (user_id, ciphertext, salt, now),
        )
    return user_id


def get_template(username: str) -> dict | None:
    """
    Récupère le template chiffré d'un utilisateur.

    Returns:
        dict { "ciphertext": bytes, "salt": bytes } ou None si inexistant
    """
    with get_connection() as conn:
        row = conn.execute("""
            SELECT t.ciphertext, t.salt
            FROM templates t
            JOIN users u ON u.id = t.user_id
            WHERE u.username = ?
            ORDER BY t.created_at DESC LIMIT 1
        """, (username,)).fetchone()
    if row is None:
        return None
    return {"ciphertext": bytes(row["ciphertext"]),
            "salt"      : bytes(row["salt"])}


def list_users() -> list:
    """Retourne la liste de tous les utilisateurs enrôlés."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT username, created_at FROM users ORDER BY created_at"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_user(username: str) -> bool:
    """
    Droit à l'oubli (RGPD Art. 17) :
    Supprime l'utilisateur et tous ses templates (CASCADE).

    Returns:
        True si l'utilisateur existait, False sinon
    """
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM users WHERE username=?", (username,))
    return cur.rowcount > 0


# ─────────────────────────────────────────────────────────────────────────────
# Test autonome
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()

    # Simuler un enrôlement
    fake_cipher = b"\xde\xad\xbe\xef" * 32
    fake_salt   = b"\xca\xfe\xba\xbe" * 4

    uid = enroll_user("alice", fake_cipher, fake_salt)
    print(f"[OK] Alice enrôlée (user_id={uid})")

    tmpl = get_template("alice")
    print(f"[OK] Template récupéré : {len(tmpl['ciphertext'])} bytes")

    users = list_users()
    print(f"[OK] Utilisateurs enrôlés : {[u['username'] for u in users]}")

    deleted = delete_user("alice")
    print(f"[OK] Droit à l'oubli appliqué : {deleted}")
    print(f"[OK] Après suppression : {list_users()}")
