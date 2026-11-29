from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree, ConvexHull
from scipy.stats import norm
from sklearn.neighbors import KernelDensity

RACINE = Path(__file__).resolve().parents[1]
DATA_PATH = RACINE / "data" / "clean" / "boutiques_propres.csv"
OUTPUT_DIR = RACINE / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["latitude", "longitude"]).copy()

if len(df) < 3:
    raise ValueError("Il faut au moins trois boutiques géolocalisées pour réaliser l'analyse.")

lat0 = df["latitude"].mean()
df["x_m"] = df["longitude"] * 111320 * np.cos(np.radians(lat0))
df["y_m"] = df["latitude"] * 111320
coords = df[["x_m", "y_m"]].to_numpy()
n = len(df)
tree = cKDTree(coords)

distances, _ = tree.query(coords, k=2)
distances_voisins = distances[:, 1]
distance_moyenne = distances_voisins.mean()

hull = ConvexHull(coords)
aire = hull.volume
if aire <= 0:
    raise ValueError("L'aire géographique calculée est nulle.")

densite = n / aire
distance_attendue = 0.5 / np.sqrt(densite)
indice_R = distance_moyenne / distance_attendue
erreur_type = 0.26136 / np.sqrt(n * densite)
score_Z = (distance_moyenne - distance_attendue) / erreur_type
p_value = 2 * norm.sf(abs(score_Z))

if p_value < 0.05:
    if indice_R < 1:
        interpretation_concentration = "La répartition est significativement agrégée."
    else:
        interpretation_concentration = "La répartition est significativement dispersée."
else:
    interpretation_concentration = "La différence avec une répartition aléatoire n'est pas statistiquement significative."

paires = []
for i in range(n):
    for j in tree.query_ball_point(coords[i], r=1000):
        if j > i:
            paires.append((
                df.iloc[i]["boutique_id"],
                df.iloc[j]["boutique_id"],
                float(np.linalg.norm(coords[i] - coords[j]))
            ))

df_paires = pd.DataFrame(paires, columns=["id_A", "id_B", "distance_m"])

if "ca_mensuel_eur" in df.columns and df["ca_mensuel_eur"].notna().any():
    mediane_ca = df["ca_mensuel_eur"].median()
    ca_par_boutique = df.set_index("boutique_id")["ca_mensuel_eur"]
    if not df_paires.empty:
        df_paires["ca_A_eur"] = df_paires["id_A"].map(ca_par_boutique)
        df_paires["ca_B_eur"] = df_paires["id_B"].map(ca_par_boutique)
        df_paires["suspecte"] = (
            (df_paires["ca_A_eur"] < mediane_ca)
            & (df_paires["ca_B_eur"] < mediane_ca)
        )
    else:
        df_paires["ca_A_eur"] = pd.Series(dtype=float)
        df_paires["ca_B_eur"] = pd.Series(dtype=float)
        df_paires["suspecte"] = pd.Series(dtype=bool)
else:
    mediane_ca = np.nan
    df_paires["suspecte"] = False

suspectes = df_paires[df_paires["suspecte"]].copy()

x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
XX, YY = np.meshgrid(
    np.arange(x_min, x_max + 500, 500),
    np.arange(y_min, y_max + 500, 500)
)
grille = np.column_stack((XX.ravel(), YY.ravel()))

masque_hull = (
    hull.equations[:, :-1] @ grille.T + hull.equations[:, -1:]
) <= 1e-8
grille_interne = grille[masque_hull.all(axis=0)]

if len(grille_interne) == 0:
    raise ValueError("Aucun point de grille dans l'enveloppe convexe.")

distances_grille, _ = tree.query(grille_interne, k=1)
zones_vides = grille_interne[distances_grille > 1500]
part_vide = len(zones_vides) / len(grille_interne)

kde = KernelDensity(bandwidth=800, kernel="gaussian").fit(coords)
densite_kde = np.exp(kde.score_samples(grille)).reshape(XX.shape)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].contourf(XX, YY, densite_kde, levels=15, cmap="Reds")
axes[0].scatter(coords[:, 0], coords[:, 1], c="black", s=22)
axes[0].set_title(f"Concentration\nR = {indice_R:.2f} | p = {p_value:.3f}")

axes[1].scatter(coords[:, 0], coords[:, 1], c="red", s=22)
coord_boutiques = df.set_index("boutique_id")[["x_m", "y_m"]]
for _, paire in suspectes.iterrows():
    point_a = coord_boutiques.loc[paire["id_A"]]
    point_b = coord_boutiques.loc[paire["id_B"]]
    axes[1].plot(
        [point_a["x_m"], point_b["x_m"]],
        [point_a["y_m"], point_b["y_m"]],
        color="black",
        alpha=0.5
    )
axes[1].set_title(f"Paires suspectes de concurrence\n{len(suspectes)} paire(s)")

axes[2].scatter(
    zones_vides[:, 0] if len(zones_vides) else [],
    zones_vides[:, 1] if len(zones_vides) else [],
    c="blue",
    s=7,
    alpha=0.4,
    label="Zones à plus de 1,5 km"
)
axes[2].scatter(coords[:, 0], coords[:, 1], c="red", s=22, label="Boutiques")
for simplex in hull.simplices:
    axes[2].plot(coords[simplex, 0], coords[simplex, 1], color="black", alpha=0.2)
axes[2].set_title(f"Zones non couvertes\n{part_vide:.1%} de la grille interne")
axes[2].legend(fontsize=8)

for ax in axes:
    ax.set_xlabel("Coordonnée est-ouest (m)")
    ax.set_ylabel("Coordonnée nord-sud (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(FIG_DIR / "q9_analyse_spatiale.png", dpi=300)
plt.close(fig)

df_paires.to_csv(OUTPUT_DIR / "q9_paires_proches.csv", index=False)
suspectes.to_csv(OUTPUT_DIR / "q9_paires_suspectes.csv", index=False)

with open(OUTPUT_DIR / "q9_indicateurs.txt", "w", encoding="utf-8") as f:
    f.write("Q9 : ANALYSE GEOGRAPHIQUE DU RESEAU\n\n")
    f.write(f"Boutiques geolocalisees : {n}\n\n")
    f.write("1. CONCENTRATION GEOGRAPHIQUE\n")
    f.write(f"Distance moyenne au plus proche voisin : {distance_moyenne:.0f} m\n")
    f.write(f"Indice de Clark-Evans : {indice_R:.3f}\n")
    f.write(f"Score Z : {score_Z:.3f} | p-value : {p_value:.4f}\n")
    f.write(f"Interpretation : {interpretation_concentration}\n")
    f.write("Le test est une approximation et ne corrige pas les effets de bord.\n\n")
    f.write("2. CANNIBALISATION POTENTIELLE\n")
    f.write(f"Paires de boutiques a moins de 1 km : {len(df_paires)}\n")
    f.write(f"Paires suspectes (CA des deux boutiques sous la mediane) : {len(suspectes)}\n")
    f.write("Ces paires sont des signaux a examiner, pas une preuve de cannibalisation.\n\n")
    f.write("3. ZONES VIDES\n")
    f.write(f"Part de la grille interne a plus de 1,5 km d'une boutique : {part_vide:.1%}\n")
    f.write("Le territoire est approche par l'enveloppe convexe des boutiques.\n")
    f.write("Les zones identifiees doivent etre verifiees selon le passage pieton, la population et la concurrence.\n")

print("Analyse Q9 terminee.")
print("Graphique :", FIG_DIR / "q9_analyse_spatiale.png")
print("Indicateurs :", OUTPUT_DIR / "q9_indicateurs.txt")
print("Paires proches :", OUTPUT_DIR / "q9_paires_proches.csv")
print("Paires suspectes :", OUTPUT_DIR / "q9_paires_suspectes.csv")
