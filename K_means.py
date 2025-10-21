import numpy as np

class KMeans:
    def __init__ (self,n_clusters):
        self.n_clusters=n_clusters
        self.centroids=None

    def fit(self,X,epochs=100):
        # Get random row indices without replacement
        indices = np.random.choice(X.shape[0], size=self.n_clusters, replace=False)
        # Select those rows
        self.centroids = X[indices]
        for _ in range(epochs):

            clusters={i:[] for i in range(self.n_clusters)}
            for a in X:
                dist=[np.linalg.norm(a-b) for b in self.centroids]
                pos=np.argmin(dist)
                clusters[pos].append(a)

            new_centroids=[]
            for i in range(self.n_clusters):
                if len(clusters[i])>0:
                    new_centroids.append(np.mean(clusters[i],axis=0))
                else:
                    new_centroids.append(self.centroids[i])

            new_centroids = np.array(new_centroids)

            # Step 5: Check for convergence
            if np.allclose(self.centroids, new_centroids):
                break
            self.centroids = new_centroids

        print("Final centroids:\n", self.centroids)


    def predict(self, X):
        # Assign each point to the nearest centroid
        labels = []
        for a in X:
            dist = [np.linalg.norm(a - b) for b in self.centroids]
            pos = np.argmin(dist)
            labels.append(pos)
        return np.array(labels)








