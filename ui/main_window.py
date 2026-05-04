"""
Module 7 : Interface Utilisateur Tkinter (main_window.py)
Boutons : Enrôler / Authentifier / Lister / Supprimer
"""

import sys
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path

# Ajouter modules/ au chemin
sys.path.insert(0, str(Path(__file__).parent.parent / "modules"))

from preprocessor    import preprocess
from minutiae        import extract_minutiae, filter_minutiae, visualize_minutiae
from template        import generate_template, template_to_bytes
from encryption      import encrypt_template
from storage_manager import init_db, enroll_user, list_users, delete_user
from matcher         import authenticate_user


def image_to_template(image_path: str):
    import numpy as np
    stages   = preprocess(image_path)
    raw_m    = extract_minutiae(stages["skeleton"])
    filtered = filter_minutiae(raw_m)
    if len(filtered) < 5:
        raise ValueError(f"Trop peu de minuties ({len(filtered)})")
    return generate_template(filtered), filtered, stages


# ─────────────────────────────────────────────────────────────────────────────

class SecurePrintApp(tk.Tk):
    BG   = "#0d1117"
    FG   = "#c9d1d9"
    ACC  = "#58a6ff"
    GRN  = "#3fb950"
    RED  = "#f85149"
    CARD = "#161b22"
    BOR  = "#30363d"

    def __init__(self):
        super().__init__()
        self.title("SecurePrint — Authentification Biométrique Chiffrée")
        self.configure(bg=self.BG)
        self.resizable(True, True)
        self.geometry("900x640")
        init_db()
        self._build_ui()

    # ── Construction de l'UI ─────────────────────────────────────────────────

    def _build_ui(self):
        # Header
        hdr = tk.Frame(self, bg=self.BG)
        hdr.pack(fill="x", padx=20, pady=(18, 0))
        tk.Label(hdr, text="🔐 SecurePrint", font=("Courier New", 22, "bold"),
                 bg=self.BG, fg=self.ACC).pack(side="left")
        tk.Label(hdr, text="Authentification Biométrique · FVC2000",
                 font=("Courier New", 10), bg=self.BG, fg="#8b949e").pack(
                 side="left", padx=16, pady=6)

        sep = tk.Frame(self, bg=self.BOR, height=1)
        sep.pack(fill="x", padx=20, pady=10)

        # Contenu principal
        body = tk.Frame(self, bg=self.BG)
        body.pack(fill="both", expand=True, padx=20, pady=4)

        # Panneau gauche : actions
        left = tk.Frame(body, bg=self.CARD, relief="flat",
                        highlightbackground=self.BOR, highlightthickness=1)
        left.pack(side="left", fill="y", padx=(0, 12), pady=4, ipadx=12, ipady=12)

        tk.Label(left, text="Fichier image", font=("Courier New", 9),
                 bg=self.CARD, fg="#8b949e").pack(anchor="w", padx=8, pady=(8, 2))

        self.img_var = tk.StringVar(value="(aucun)")
        tk.Label(left, textvariable=self.img_var, font=("Courier New", 9, "bold"),
                 bg=self.CARD, fg=self.FG, wraplength=200, justify="left").pack(
                 anchor="w", padx=8)

        self._btn(left, "📂  Choisir image", self._choose_image).pack(
                  fill="x", padx=8, pady=(4, 10))

        tk.Label(left, text="Identifiant utilisateur", font=("Courier New", 9),
                 bg=self.CARD, fg="#8b949e").pack(anchor="w", padx=8)
        self.username_var = tk.StringVar()
        tk.Entry(left, textvariable=self.username_var,
                 font=("Courier New", 11), bg="#21262d", fg=self.FG,
                 insertbackground=self.FG, relief="flat",
                 highlightbackground=self.BOR, highlightthickness=1).pack(
                 fill="x", padx=8, pady=(2, 10), ipady=4)

        sep2 = tk.Frame(left, bg=self.BOR, height=1)
        sep2.pack(fill="x", padx=8, pady=4)

        self._btn(left, "➕  Enrôler",       self._enroll,
                  bg="#1f6feb").pack(fill="x", padx=8, pady=3)
        self._btn(left, "🔍  Authentifier",  self._verify,
                  bg="#388bfd").pack(fill="x", padx=8, pady=3)
        self._btn(left, "📋  Lister users",  self._list_users,
                  bg="#21262d").pack(fill="x", padx=8, pady=3)
        self._btn(left, "🗑   Supprimer",     self._delete_user,
                  bg="#6e2c2c").pack(fill="x", padx=8, pady=3)

        # Panneau droit : logs
        right = tk.Frame(body, bg=self.BG)
        right.pack(side="left", fill="both", expand=True, pady=4)

        tk.Label(right, text="Logs & Résultats", font=("Courier New", 10, "bold"),
                 bg=self.BG, fg="#8b949e").pack(anchor="w")

        self.log = scrolledtext.ScrolledText(
            right, bg=self.CARD, fg=self.FG,
            font=("Courier New", 10), relief="flat",
            highlightbackground=self.BOR, highlightthickness=1,
            state="disabled",
        )
        self.log.pack(fill="both", expand=True)

        # Tags de couleur
        self.log.tag_config("ok",  foreground=self.GRN)
        self.log.tag_config("err", foreground=self.RED)
        self.log.tag_config("inf", foreground=self.ACC)
        self.log.tag_config("hdr", foreground="#e3b341", font=("Courier New", 10, "bold"))

        self._log("SecurePrint initialisé. Choisissez une image et entrez un username.\n",
                  "inf")

    def _btn(self, parent, text, cmd, bg=None):
        bg = bg or self.ACC
        b = tk.Button(parent, text=text, command=cmd,
                      font=("Courier New", 10, "bold"),
                      bg=bg, fg="white", relief="flat",
                      activebackground=self.ACC, activeforeground="white",
                      cursor="hand2", pady=6)
        return b

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _log(self, msg: str, tag: str = ""):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n", tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _get_inputs(self) -> tuple:
        img  = self.img_var.get()
        user = self.username_var.get().strip()
        return img, user

    def _choose_image(self):
        path = filedialog.askopenfilename(
            title="Choisir une image d'empreinte",
            filetypes=[("Images", "*.bmp *.png *.jpg *.tif"), ("Tous", "*.*")],
        )
        if path:
            self.img_var.set(os.path.basename(path))
            self._full_path = path
        else:
            self._full_path = None

    # ── Actions ──────────────────────────────────────────────────────────────

    def _enroll(self):
        img = getattr(self, "_full_path", None)
        user = self.username_var.get().strip()
        if not img or not user:
            messagebox.showwarning("Champs manquants",
                                   "Choisissez une image et entrez un username.")
            return

        def task():
            try:
                self._log(f"\n── ENRÔLEMENT : {user} ──────────────────", "hdr")
                tmpl, mins, _ = image_to_template(img)
                self._log(f"  Minuties détectées : {len(mins)}", "inf")
                raw = template_to_bytes(tmpl)
                enc = encrypt_template(raw, user)
                uid = enroll_user(user, enc["ciphertext"], enc["salt"])
                self._log(f"  Template chiffré stocké (user_id={uid})", "ok")
                self._log(f"  Taille chiffrée : {len(enc['ciphertext'])} bytes", "ok")
                self._log("  ✓ Image NON stockée (RGPD)", "ok")
            except Exception as e:
                self._log(f"  ✗ Erreur : {e}", "err")

        threading.Thread(target=task, daemon=True).start()

    def _verify(self):
        img = getattr(self, "_full_path", None)
        user = self.username_var.get().strip()
        if not img or not user:
            messagebox.showwarning("Champs manquants",
                                   "Choisissez une image et entrez un username.")
            return

        def task():
            try:
                self._log(f"\n── VÉRIFICATION : {user} ─────────────────", "hdr")
                tmpl, mins, _ = image_to_template(img)
                result = authenticate_user(user, tmpl)
                if result["accepted"]:
                    self._log("  ✅ AUTHENTIFICATION RÉUSSIE", "ok")
                else:
                    self._log("  ❌ ACCÈS REFUSÉ", "err")
                self._log(f"  Distance   : {result['distance']}", "inf")
                self._log(f"  Similarité : {result['similarity']}", "inf")
                self._log(f"  Confiance  : {result['confidence']}", "inf")
                self._log(f"  Seuil      : {result['threshold']}", "inf")
            except Exception as e:
                self._log(f"  ✗ Erreur : {e}", "err")

        threading.Thread(target=task, daemon=True).start()

    def _list_users(self):
        users = list_users()
        self._log("\n── UTILISATEURS ENRÔLÉS ──────────────────", "hdr")
        if not users:
            self._log("  (aucun)", "inf")
        for u in users:
            self._log(f"  • {u['username']}  ({u['created_at'][:10]})", "inf")

    def _delete_user(self):
        user = self.username_var.get().strip()
        if not user:
            messagebox.showwarning("Username manquant", "Entrez un username.")
            return
        if messagebox.askyesno("Confirmer suppression",
                               f"Supprimer {user} ? (droit à l'oubli RGPD)"):
            ok = delete_user(user)
            tag = "ok" if ok else "err"
            self._log(f"  {'✓' if ok else '✗'} {user} "
                      f"{'supprimé' if ok else 'introuvable'}", tag)


def launch_ui():
    app = SecurePrintApp()
    app.mainloop()


if __name__ == "__main__":
    launch_ui()
