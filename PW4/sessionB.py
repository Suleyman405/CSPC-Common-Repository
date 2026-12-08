import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)

X = wine.data
cultivar = wine.target

print("Dataset description:")
print(wine.DESCR)

print("\nFirst rows:")
print(X.head())

print("\nStatistics:")
print(X.describe())

print("\nRanges:")
print(X.max() - X.min())

print("\nStandard deviations:")
print(X.std())
from sklearn.decomposition import PCA

pca_raw = PCA()
pca_raw.fit(X)

print("\nExplained variance ratio:")
print(pca_raw.explained_variance_ratio_)

print("\nPC1 explained variance:")
print(pca_raw.explained_variance_ratio_[0])

pc1_loadings = pd.Series(
    pca_raw.components_[0],
    index=X.columns
).sort_values(key=abs, ascending=False)

print("\nPC1 Loadings:")
print(pc1_loadings)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

scaler = StandardScaler()
Z = scaler.fit_transform(X)

pca = PCA()
X_pca = pca.fit_transform(Z)

print("\nExplained variance ratios:")
print(pca.explained_variance_ratio_)

print("\nCumulative explained variance:")
print(np.cumsum(pca.explained_variance_ratio_))

plt.figure(figsize=(7, 5))
plt.bar(range(1, len(pca.explained_variance_ratio_) + 1),
        pca.explained_variance_ratio_)
plt.plot(range(1, len(pca.explained_variance_ratio_) + 1),
         np.cumsum(pca.explained_variance_ratio_), marker="o")

plt.axhline(y=0.9, color="red", linestyle="--")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance")
plt.title("PCA Scree Plot")
plt.savefig("B3_scree_plot.png")
plt.show()

components_90 = np.argmax(
    np.cumsum(pca.explained_variance_ratio_) >= 0.9
) + 1

print("\nComponents needed for 90% variance:", components_90)
print("PC1 + PC2 variance:",
      pca.explained_variance_ratio_[0] +
      pca.explained_variance_ratio_[1])
# PC1 and PC2 loadings
loadings = pd.DataFrame(
    pca.components_[:2].T,
    index=X.columns,
    columns=["PC1", "PC2"]
)

print("\nPC1 loadings:")
print(loadings["PC1"].sort_values(key=abs, ascending=False))

print("\nPC2 loadings:")
print(loadings["PC2"].sort_values(key=abs, ascending=False))

# Scatter plot
plt.figure(figsize=(7, 5))
plt.scatter(X_pca[:, 0], X_pca[:, 1])
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wine PCA: PC1 vs PC2")
plt.savefig("B3_wine_pca.png")
plt.show()
from sklearn.cluster import KMeans

print("\nK-Means with different random states:")

for seed in range(8):
    km = KMeans(n_clusters=3, n_init=1, random_state=seed)
    km.fit(Z)
    print("Random state:", seed, "| Inertia:", km.inertia_)
    print("\nK-Means with n_init=10:")

for seed in range(8):
    km = KMeans(n_clusters=3, n_init=10, random_state=seed)
    km.fit(Z)
    print("Random state:", seed, "| Inertia:", km.inertia_)
    inertias = []

for k in range(1, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    km.fit(Z)
    inertias.append(km.inertia_)

print("\nInertia for different k:")
for k, inertia in enumerate(inertias, start=1):
    print("k =", k, "| Inertia =", inertia)

plt.figure(figsize=(7, 5))
plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.savefig("B4_elbow.png")
plt.show()
# K-Means with 3 clusters
km = KMeans(n_clusters=3, n_init=10, random_state=0)
clusters = km.fit_predict(Z)

# Cluster sizes
print("\nCluster sizes:")
print(pd.Series(clusters).value_counts().sort_index())

# Cluster centers in original units
centers = scaler.inverse_transform(km.cluster_centers_)

centers_df = pd.DataFrame(centers, columns=X.columns)
print("\nCluster centers:")
print(centers_df.round(2))

# PCA scatter plot with clusters
plt.figure(figsize=(7, 5))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters
)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Wine Clusters (K-Means)")
plt.savefig("B5_clusters.png")
plt.show()
# B6: Compare clusters with true wine cultivars

def calculate_agreement(data, name):
    km = KMeans(n_clusters=3, n_init=10, random_state=0)
    labels = km.fit_predict(data)

    table = pd.crosstab(cultivar, labels)

    agreement = table.max(axis=0).sum() / len(cultivar)

    print("\n", name)
    print(table)
    print("Agreement:", agreement)

    return agreement


agreement_scaled = calculate_agreement(Z, "Scaled data")

agreement_raw = calculate_agreement(X, "Raw data")

agreement_pca = calculate_agreement(
    X_pca[:, :2],
    "First two principal components"
)

# Save results
os.makedirs("results", exist_ok=True)

agreement_df = pd.DataFrame({
    "Method": ["Scaled data", "Raw data", "First two PCs"],
    "Agreement": [
        agreement_scaled,
        agreement_raw,
        agreement_pca
    ]
})

agreement_df.to_csv("results/B_agreement.csv", index=False)

print("\nAgreement results:")
print(agreement_df)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

# Bonus: supervised KNN with and without PCA
X_train, X_test, y_train, y_test = train_test_split(
    X,
    cultivar,
    test_size=0.25,
    random_state=42,
    stratify=cultivar,
)

knn_scaled = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5),
)
knn_scaled.fit(X_train, y_train)
acc_scaled = knn_scaled.score(X_test, y_test)

knn_pca2 = make_pipeline(
    StandardScaler(),
    PCA(n_components=2),
    KNeighborsClassifier(n_neighbors=5),
)
knn_pca2.fit(X_train, y_train)
acc_pca2 = knn_pca2.score(X_test, y_test)

print("\nBonus — Supervised KNN test accuracy (test_size=0.25, stratified):")
print(f"StandardScaler + KNN(5):          {acc_scaled:.4f}")
print(f"StandardScaler + PCA(2) + KNN(5): {acc_pca2:.4f}")