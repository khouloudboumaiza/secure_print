# SecurePrint — Authentification Biométrique Chiffrée
### Dataset : FVC2000 | Mini Projet Sécurité Biométrique

---

## 📁 Structure du projet

```
secureprint/
├── data/
│   └── fvc2000/
│       └── DB1_B/          ← Mettre les .bmp ici
│           ├── 101_1.bmp
│           ├── 101_2.bmp
│           └── ...
├── database/               ← Créé automatiquement
│   ├── secureprint.db
│   └── master.key
├── modules/
│   ├── preprocessor.py     # Module 1 — Prétraitement image
│   ├── minutiae.py         # Module 2 — Extraction minuties (CrossNumber)
│   ├── template.py         # Module 3 — Génération template non-inversible
│   ├── fuzzy_vault.py      # Module 4 — Fuzzy Vault (OPTIONNEL)
│   ├── encryption.py       # Module 5 — Chiffrement Fernet (AES-256)
│   ├── storage_manager.py  # Module 6 — Base SQLite
│   └── matcher.py          # Module 7 — Matching & Authentification
├── ui/
│   └── main_window.py      # Interface Tkinter
├── main.py                 # Point d'entrée CLI
├── test_fvc2000.py         # Script de test complet
└── requirements.txt
```

---

## ⚙️ Installation

```bash
# 1. Créer un environnement virtuel (recommandé)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Installer les dépendances
pip install -r requirements.txt
```

---

## 📥 Téléchargement du Dataset FVC2000

1. Rendez-vous sur : http://bias.csr.unibo.it/fvc2000/
2. Téléchargez **DB1_B**, **DB2_B**, **DB3_B** ou **DB4_B** (sous-ensembles gratuits)
3. Décompressez dans `data/fvc2000/DB1_B/`

Structure attendue des fichiers :
- `101_1.bmp` à `101_8.bmp` → 8 acquisitions du sujet 101
- `102_1.bmp` à `102_8.bmp` → sujet 102
- ...jusqu'à `110_8.bmp` → 10 sujets × 8 = 80 images

---

## 🚀 Étapes de test (ordre recommandé)

### Étape 1 — Tester les modules unitaires

```bash
# Module 1 : Prétraitement
python modules/preprocessor.py data/fvc2000/DB1_B/101_1.bmp
# → Génère debug_original.png, debug_binary.png, debug_skeleton.png

# Module 2 : Extraction minuties
python modules/minutiae.py data/fvc2000/DB1_B/101_1.bmp
# → Génère debug_minutiae.png avec points colorés (vert=ending, rouge=bifurcation)

# Module 3 : Template
python modules/template.py data/fvc2000/DB1_B/101_1.bmp
# → Affiche le vecteur de 128 valeurs

# Module 4 : Fuzzy Vault (optionnel)
python modules/fuzzy_vault.py
# → Test simulation interne (pas besoin d'image)

# Module 5 : Chiffrement
python modules/encryption.py
# → Test chiffrement/déchiffrement + tentative imposteur

# Module 6 : Base de données
python modules/storage_manager.py
# → Test CRUD SQLite

# Module 7 : Matching
python modules/matcher.py
# → Simulation matching : même doigt vs doigt différent
```

### Étape 2 — Test pipeline sans images (simulation)

```bash
python main.py test
```

### Étape 3 — Enrôlement CLI

```bash
python main.py enroll data/fvc2000/DB1_B/101_1.bmp alice
python main.py enroll data/fvc2000/DB1_B/102_1.bmp bob
python main.py list
```

### Étape 4 — Authentification CLI

```bash
# Même doigt (autre acquisition) → ACCEPTÉ
python main.py verify data/fvc2000/DB1_B/101_2.bmp alice

# Doigt différent → REFUSÉ
python main.py verify data/fvc2000/DB1_B/102_1.bmp alice
```

### Étape 5 — Test complet FVC2000 (EER/FAR/FRR)

```bash
python test_fvc2000.py
# ou avec dossier explicite :
python test_fvc2000.py --db data/fvc2000/DB1_B
```

### Étape 6 — Interface graphique

```bash
python main.py gui
# ou directement :
python ui/main_window.py
```

---

## 📊 Interprétation des résultats

| Métrique | Signification | Objectif |
|----------|--------------|---------|
| **FAR** (False Acceptance Rate) | Imposteurs acceptés | < 5% |
| **FRR** (False Rejection Rate) | Vrais refusés | < 10% |
| **EER** (Equal Error Rate) | Seuil FAR = FRR | < 10% |

Ajuster le seuil de décision :
```bash
python test_fvc2000.py --threshold 0.30   # Plus strict
python test_fvc2000.py --threshold 0.50   # Plus permissif
```

---

## 🔒 Sécurité & Conformité RGPD

| Principe | Implémentation |
|----------|---------------|
| Minimisation | Image jamais stockée, seulement le template (128 float32) |
| Non-inversibilité | Transformation géométrique → impossible de reconstruire l'empreinte |
| Chiffrement au repos | AES (Fernet) par utilisateur, clé dérivée PBKDF2 |
| Droit à l'oubli | `python main.py delete <username>` (DELETE CASCADE SQLite) |
| Séparation des clés | `database/master.key` séparé de `database/secureprint.db` |

---

## 🧪 Commandes de débogage utiles

```bash
# Supprimer un utilisateur (RGPD)
python main.py delete alice

# Nettoyer toute la base
rm database/secureprint.db database/master.key

# Voir les images de débogage du prétraitement
python modules/preprocessor.py data/fvc2000/DB1_B/101_1.bmp
# Ouvrir debug_skeleton.png pour vérifier la squelettisation
```

---

## 📚 Références

- Juels & Sudan (2002) — *A Fuzzy Vault Scheme*
- Maurya et al. (2025) — *Fingerprint template security using ECC*
- FVC2000 — http://bias.csr.unibo.it/fvc2000/
- Crossing Number algorithm — Maltoni et al., *Handbook of Fingerprint Recognition*
