import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
df = pd.read_csv(RACINE / "data" / "clean" / "boutiques_propres.csv")
print(df.shape)

colonnes = ["surface_m2", "effectif", "amplitude_horaire_h", "part_emporter",
            "passage_pietons_jour", "habitants_1km", "concurrents_300m",
            "loyer_mensuel_eur"]
X = df[colonnes].dropna()
print(X.shape)

X_std = StandardScaler().fit_transform(X)
print(X_std.mean(axis=0).round(2))
print(X_std.std(axis=0).round(2))

for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    etiquettes = km.fit_predict(X_std)
    print(k, round(km.inertia_, 1), round(silhouette_score(X_std, etiquettes), 3))

for k in range(2, 7):
    ref = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X_std)
    scores = []
    for graine in range(1, 11):
        autre = KMeans(n_clusters=k, n_init=10, random_state=graine).fit_predict(X_std)
        scores.append(adjusted_rand_score(ref, autre))
    print(k, round(sum(scores) / len(scores), 2))

km = KMeans(n_clusters=3, n_init=10, random_state=42)
X["groupe"] = km.fit_predict(X_std)
X["ca_mensuel_eur"] = df.loc[X.index, "ca_mensuel_eur"]

print(X["groupe"].value_counts())
print(X.groupby("groupe").median().round(1).T)

mediane = df["ca_mensuel_eur"].median()
bonnes = X[X["ca_mensuel_eur"] >= mediane]

print(mediane)
print(bonnes["groupe"].value_counts())
print(bonnes.groupby("groupe")[["surface_m2", "effectif", "amplitude_horaire_h"]].median())

ks = list(range(2, 7))
sil, stab = [], []
for k in ks:
    sil.append(silhouette_score(X_std, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_std)))
    ref = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X_std)
    autres = [adjusted_rand_score(ref, KMeans(n_clusters=k, n_init=10, random_state=g).fit_predict(X_std)) for g in range(1, 11)]
    stab.append(sum(autres) / len(autres))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot(ks, sil, marker="o")
ax[0].set_title("Silhouette")
ax[1].plot(ks, stab, marker="o")
ax[1].set_title("Stabilité (ARI)")
for a in ax:
    a.set_xlabel("k")
fig.tight_layout()
dossier = RACINE / "outputs" / "figures"
dossier.mkdir(parents=True, exist_ok=True)
fig.savefig(dossier / "q7_choix_k.png", dpi=150)