"""Metrics computation for S2b normalization task.

Computes silhouette scores, nearest-neighbor ratios, intra/inter class
distances, and PC correlation metrics for N0 vs N1 comparison.
"""

import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist


def compute_silhouette(features, labels, random_seed=42, max_samples=5000):
    """Compute silhouette score. Subsample if needed."""
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)

    valid = np.isfinite(features).all(axis=1)
    features = features[valid]
    labels = labels[valid]

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return np.nan

    # Remove labels with only 1 sample
    label_counts = {l: (labels == l).sum() for l in unique_labels}
    keep_labels = {l for l, c in label_counts.items() if c >= 2}
    keep_mask = np.array([l in keep_labels for l in labels])
    features = features[keep_mask]
    labels = labels[keep_mask]

    if len(features) < 2 or len(np.unique(labels)) < 2:
        return np.nan

    if len(features) > max_samples:
        rng = np.random.RandomState(random_seed)
        indices = rng.choice(len(features), max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]

    return float(silhouette_score(features, labels, random_state=random_seed))


def compute_nn_ratios(features, labels, n_neighbors=5, metric="euclidean"):
    """Compute nearest-neighbor same-class ratios.

    Returns:
        nn_same_class_ratio: fraction of k-NN that share the same label
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)

    valid = np.isfinite(features).all(axis=1)
    features = features[valid]
    labels = labels[valid]

    if len(features) < n_neighbors + 1:
        return np.nan

    nn = NearestNeighbors(n_neighbors=min(n_neighbors + 1, len(features)), metric=metric)
    nn.fit(features)
    distances, indices = nn.kneighbors(features)

    # Skip self (index 0)
    neighbor_indices = indices[:, 1:]
    neighbor_labels = labels[neighbor_indices]
    same_label = neighbor_labels == labels[:, None]
    ratio = float(same_label.mean())

    return ratio


def compute_intra_inter_distances(features, labels, metric="euclidean"):
    """Compute mean intra-class and inter-class distances."""
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)

    valid = np.isfinite(features).all(axis=1)
    features = features[valid]
    labels = labels[valid]

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return np.nan, np.nan, np.nan, np.nan

    intra_dists = []
    for lab in unique_labels:
        mask = labels == lab
        if mask.sum() < 2:
            continue
        class_feats = features[mask]
        dists = cdist(class_feats, class_feats, metric=metric)
        # Upper triangle (exclude diagonal)
        triu_idx = np.triu_indices_from(dists, k=1)
        if len(triu_idx[0]) > 0:
            intra_dists.extend(dists[triu_idx[0], triu_idx[1]])

    intra_mean = float(np.mean(intra_dists)) if intra_dists else np.nan

    # Inter-class: mean distance between class centroids
    centroids = []
    for lab in unique_labels:
        mask = labels == lab
        centroids.append(features[mask].mean(axis=0))
    centroids = np.array(centroids)

    inter_dists = cdist(centroids, centroids, metric=metric)
    triu_idx = np.triu_indices_from(inter_dists, k=1)
    inter_mean = float(np.mean(inter_dists[triu_idx[0], triu_idx[1]])) if len(triu_idx[0]) > 0 else np.nan

    return intra_mean, inter_mean, float(np.std(intra_dists)) if intra_dists else np.nan, float(np.std(inter_dists[triu_idx[0], triu_idx[1]])) if len(triu_idx[0]) > 0 else np.nan


def compute_pc_correlations(pca_result, metric_values, max_components=2):
    """Compute correlation between PC components and metric values.

    Returns dict of {f'pc{i+1}_corr': value} for i in range(max_components).
    """
    pca = np.asarray(pca_result)
    metrics = np.asarray(metric_values)

    valid = np.isfinite(metrics)
    pca = pca[valid]
    metrics = metrics[valid]

    if len(metrics) < 3:
        return {}

    corrs = {}
    for i in range(min(max_components, pca.shape[1])):
        if np.std(pca[:, i]) > 1e-10 and np.std(metrics) > 1e-10:
            corr = float(np.corrcoef(pca[:, i], metrics)[0, 1])
        else:
            corr = np.nan
        corrs[f"pc{i+1}_corr"] = corr

    return corrs


def compute_all_metrics(pca_features, labels_dict, metrics_dict, random_seed=42):
    """Compute all comparison metrics for one normalization variant.

    Args:
        pca_features: [N, D] PCA-reduced features
        labels_dict: dict with 'gloss' and 'signer' arrays
        metrics_dict: dict with 'ref_width' and 'shoulder_outlier_ratio' arrays

    Returns:
        dict of metric name -> value
    """
    results = {}

    # Silhouette scores
    results["gloss_silhouette"] = compute_silhouette(
        pca_features, labels_dict["gloss"], random_seed=random_seed
    )
    results["signer_silhouette"] = compute_silhouette(
        pca_features, labels_dict["signer"], random_seed=random_seed
    )

    # NN ratios
    results["nn_same_gloss_ratio"] = compute_nn_ratios(
        pca_features, labels_dict["gloss"]
    )
    results["nn_same_signer_ratio"] = compute_nn_ratios(
        pca_features, labels_dict["signer"]
    )

    # Intra/inter distances
    intra_gloss, inter_gloss, _, _ = compute_intra_inter_distances(
        pca_features, labels_dict["gloss"]
    )
    intra_signer, inter_signer, _, _ = compute_intra_inter_distances(
        pca_features, labels_dict["signer"]
    )
    results["intra_gloss_distance"] = intra_gloss
    results["inter_gloss_distance"] = inter_gloss
    results["intra_signer_distance"] = intra_signer
    results["inter_signer_distance"] = inter_signer

    # PC correlations
    for metric_name in ["ref_width", "shoulder_outlier_ratio"]:
        if metric_name in metrics_dict:
            corrs = compute_pc_correlations(pca_features, metrics_dict[metric_name])
            for k, v in corrs.items():
                results[f"{k}_{metric_name}"] = v

    return results


def find_top_overlap_pairs(features, labels, glosses, seq_ids, participant_ids,
                           n_pairs=50):
    """Find nearest-neighbor pairs: same-gloss different-signer, and different-gloss.

    Returns two DataFrames: same_gloss_pairs, diff_gloss_pairs
    """
    import pandas as pd

    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    glosses = np.asarray(glosses)
    seq_ids = np.asarray(seq_ids)
    participant_ids = np.asarray(participant_ids)

    valid = np.isfinite(features).all(axis=1)
    features = features[valid]
    labels = labels[valid]
    glosses = glosses[valid]
    seq_ids = seq_ids[valid]
    participant_ids = participant_ids[valid]

    if len(features) < 2:
        return pd.DataFrame(), pd.DataFrame()

    nn = NearestNeighbors(n_neighbors=min(50, len(features)), metric="euclidean")
    nn.fit(features)
    distances, indices = nn.kneighbors(features)

    same_gloss_pairs = []
    diff_gloss_pairs = []

    for i in range(len(features)):
        for j_idx in range(1, len(indices[i])):
            j = indices[i][j_idx]
            d = distances[i][j_idx]
            same_gloss = glosses[i] == glosses[j]
            same_signer = participant_ids[i] == participant_ids[j]

            pair = {
                "seq_id_1": seq_ids[i],
                "participant_id_1": participant_ids[i],
                "gloss_1": glosses[i],
                "seq_id_2": seq_ids[j],
                "participant_id_2": participant_ids[j],
                "gloss_2": glosses[j],
                "distance": float(d),
                "same_gloss": same_gloss,
                "same_signer": same_signer,
            }

            if same_gloss and not same_signer:
                pair["pair_type"] = "same_gloss_diff_signer"
                same_gloss_pairs.append(pair)
            elif not same_gloss:
                pair["pair_type"] = "diff_gloss"
                diff_gloss_pairs.append(pair)

    same_gloss_df = pd.DataFrame(same_gloss_pairs)
    diff_gloss_df = pd.DataFrame(diff_gloss_pairs)

    if len(same_gloss_df) > 0:
        same_gloss_df = same_gloss_df.sort_values("distance").head(n_pairs)
    if len(diff_gloss_df) > 0:
        diff_gloss_df = diff_gloss_df.sort_values("distance").head(n_pairs)

    return same_gloss_df, diff_gloss_df
