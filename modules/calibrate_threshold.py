"""
calibrate_threshold.py
──────────────────────
Trouve le seuil optimal sur vos vraies images FVC2000.
Lance AVANT d'utiliser le système.

Usage :
  python calibrate_threshold.py --db data/fvc2000/db1-B
"""
import sys, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent / "modules"))
from preprocessor import preprocess
from minutiae     import extract_minutiae, filter_minutiae
from template     import generate_template
from matcher      import euclidean_distance


def load_template(path: Path):
    try:
        s = preprocess(str(path))
        m = filter_minutiae(extract_minutiae(s["skeleton"]))
        if len(m) < 5:
            return None
        return generate_template(m)
    except:
        return None


def load_groups(db_path: Path) -> dict:
    files = []
    for ext in ("*.bmp","*.BMP","*.tif","*.TIF","*.png"):
        files.extend(db_path.glob(ext))
    groups = defaultdict(list)
    for f in sorted(files):
        groups[f.stem.split("_")[0]].append(f)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, help="Dossier avec les .bmp FVC2000")
    args = parser.parse_args()

    db = Path(args.db)
    if not db.exists():
        print(f"Dossier introuvable : {db}"); sys.exit(1)

    groups = load_groups(db)
    sids   = list(groups.keys())
    print(f"\n  Sujets trouvés : {len(sids)}")
    print(f"  Chargement des templates...\n")

    # Charger tous les templates
    templates = {}   # { sid : [tmpl, tmpl, ...] }
    for sid, paths in groups.items():
        tmpls = []
        for p in paths:
            t = load_template(p)
            if t is not None:
                tmpls.append((p.name, t))
        if tmpls:
            templates[sid] = tmpls
            print(f"    Sujet {sid} : {len(tmpls)} templates chargés")

    print()

    # ── Calcul des distances genuine (même sujet) ──
    genuine_dists = []
    for sid, tmpls in templates.items():
        ref_name, ref = tmpls[0]
        for name, t in tmpls[1:]:
            d = euclidean_distance(ref, t)
            genuine_dists.append(d)
            print(f"  [GENUINE ] {sid}:{ref_name} vs {sid}:{name}  → dist={d:.4f}")

    # ── Calcul des distances imposteur (sujets différents) ──
    impostor_dists = []
    sid_list = list(templates.keys())
    for i in range(len(sid_list)):
        for j in range(i+1, min(i+4, len(sid_list))):  # 3 imposteurs par sujet
            s1, s2 = sid_list[i], sid_list[j]
            _, t1 = templates[s1][0]
            _, t2 = templates[s2][0]
            d = euclidean_distance(t1, t2)
            impostor_dists.append(d)
            print(f"  [IMPOSTEUR] {s1} vs {s2}  → dist={d:.4f}")

    if not genuine_dists or not impostor_dists:
        print("\nPas assez de données pour calibrer."); return

    g = np.array(genuine_dists)
    i = np.array(impostor_dists)

    print("\n" + "═"*55)
    print("  RÉSULTATS DE CALIBRATION")
    print("═"*55)
    print(f"  Genuine  : moy={g.mean():.4f}  max={g.max():.4f}  std={g.std():.4f}")
    print(f"  Imposteur: moy={i.mean():.4f}  min={i.min():.4f}  std={i.std():.4f}")

    # Seuil optimal = mi-chemin entre max genuine et min imposteur
    if g.max() < i.min():
        optimal = (g.max() + i.min()) / 2
        print(f"\n  ✅ Séparation parfaite !")
        print(f"     Seuil optimal : {optimal:.3f}")
    else:
        # Chercher le seuil qui minimise FAR+FRR
        best_thr, best_err = 0, 1.0
        for thr in np.linspace(g.min(), i.max(), 500):
            far = (i < thr).mean()
            frr = (g >= thr).mean()
            if far + frr < best_err:
                best_err = far + frr
                best_thr = thr
        optimal = best_thr
        far = (i < optimal).mean()
        frr = (g >= optimal).mean()
        print(f"\n  ⚠ Chevauchement genuine/imposteur détecté")
        print(f"     Meilleur seuil : {optimal:.3f}")
        print(f"     FAR={far*100:.1f}%  FRR={frr*100:.1f}%")

    print(f"\n  → Copiez ce seuil dans matcher.py :")
    print(f"     DEFAULT_THRESHOLD = {optimal:.3f}")
    print()

    # Test rapide avec ce seuil
    print("  Test avec ce seuil :")
    ok_g = sum(1 for d in genuine_dists  if d <  optimal)
    ok_i = sum(1 for d in impostor_dists if d >= optimal)
    print(f"    Genuine  acceptés : {ok_g}/{len(genuine_dists)}")
    print(f"    Imposteur refusés : {ok_i}/{len(impostor_dists)}")
    print()

if __name__ == "__main__":
    main()