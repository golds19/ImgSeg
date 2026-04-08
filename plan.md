# Unsupervised Image Segmentation — Improvement Plan

## 1. Feature Quality

### Use a Stronger Backbone
Pretrained ResNet34 is decent but DINO ViT features are significantly better for unsupervised
segmentation — they naturally form object-coherent clusters without any supervision. SAM
(Segment Anything) features are also excellent.

### Normalize Features Before Clustering
Raw decoder features can have very different scales across channels, which biases KMeans toward
high-variance channels. Always L2-normalize or standardize:
```python
from sklearn.preprocessing import StandardScaler
features_flat = StandardScaler().fit_transform(features_flat)
```

### Dimensionality Reduction Before Clustering
High-dim features hurt KMeans (curse of dimensionality). PCA to 8–32 dims often improves
cluster quality by removing noise dimensions:
```python
from sklearn.decomposition import PCA
features_flat = PCA(n_components=16).fit_transform(features_flat)
```

---

## 2. Spatial Coherence

### Add Pixel Coordinates as Features
KMeans treats all pixels as independent — adding normalized (x, y) coordinates encourages
spatially contiguous segments:
```python
H, W = spatial_shape
ys, xs = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
coords = np.stack([ys.ravel(), xs.ravel()], axis=1)
features_flat = np.concatenate([features_flat, coords * coord_weight], axis=1)
```

### Post-Process with Dense CRF
A Dense CRF refines cluster boundaries using the original image's color and edge information —
one of the biggest quality boosts for free. The `pydensecrf` library implements this. It
sharpens boundaries dramatically.

### Superpixel Pre-Segmentation (SLIC)
Instead of clustering per-pixel, first group pixels into superpixels (SLIC from `skimage`),
then cluster superpixel-averaged features. Faster and naturally enforces local coherence.

---

## 3. Clustering

### Run KMeans Multiple Times
KMeans is sensitive to initialization. Using `n_init=20` or `init="k-means++"` (default in
sklearn) significantly stabilizes results.

### Overclustering Then Merging
Set K much higher than needed (e.g. K=20 for a 5-segment image), then merge similar clusters
by comparing their feature centroids. This avoids the hard problem of picking the right K upfront.

### Choosing the Right K
If K is unknown, use the elbow method (plot inertia vs K) or silhouette score to find the
natural number of clusters in the feature space.

---

## Priority — Most Impactful Combination

| Priority | Technique | Benefit |
|---|---|---|
| 1 | `StandardScaler` on features | Easiest, immediate improvement |
| 2 | PCA before clustering | Removes noise, stabilizes KMeans |
| 3 | Dense CRF post-processing | Biggest visual quality jump for boundary sharpness |
