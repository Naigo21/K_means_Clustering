from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

# Create synthetic dataset for clustering
X, y = make_blobs(
    n_samples=300,        # total data points
    n_features=2,         # number of features (dimensions)
    centers=3,            # number of clusters
    cluster_std=3.0,      # standard deviation of clusters
    random_state=42       # for reproducibility
)

plt.scatter(X[:, 0], X[:, 1])
#plt.show()

from K_means import KMeans

kmeans=KMeans(n_clusters=3)
kmeans.fit(X,epochs=1000)
y_pred = kmeans.predict(X)
plt.scatter(X[:, 0], X[:, 1], c=y_pred)
plt.show()

