from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class LabeledDataset:
    X: np.ndarray  # (N,2)
    y: np.ndarray  # (N,)
    centroids: np.ndarray  # (2,2)
    label_map: Tuple[int, int]  # (cluster_id_for_closed, cluster_id_for_open)


def kmeans_label_2class(features_2d: np.ndarray, random_state: int = 0) -> LabeledDataset:
    """论文 3.3.2：KMeans(K=2) 自动标注。
    规则：离原点远 -> open(1)，近 -> closed(0)。
    """
    km = KMeans(n_clusters=2, random_state=random_state, n_init="auto")
    cluster = km.fit_predict(features_2d)
    cent = km.cluster_centers_.astype(np.float32)

    # 判断哪个簇“更远”
    norms = np.linalg.norm(cent, axis=1)
    open_cluster = int(np.argmax(norms))
    closed_cluster = 1 - open_cluster

    y = np.where(cluster == open_cluster, 1, 0).astype(np.int64)
    return LabeledDataset(X=features_2d.astype(np.float32), y=y, centroids=cent,
                          label_map=(closed_cluster, open_cluster))


def remove_outliers_by_centroid(ds: LabeledDataset, z_thresh: float = 3.0) -> LabeledDataset:
    """简单的 outlier 过滤：根据每类到质心的距离，丢弃距离 > mean+z*std 的点。"""
    X, y = ds.X, ds.y
    keep = np.ones(len(X), dtype=bool)
    for label in (0, 1):
        idx = np.where(y == label)[0]
        if len(idx) < 5:
            continue
        c = ds.centroids[ds.label_map[1] if label == 1 else ds.label_map[0]]
        d = np.linalg.norm(X[idx] - c, axis=1)
        mu, sigma = float(d.mean()), float(d.std() + 1e-6)
        thr = mu + z_thresh * sigma
        keep[idx] = d <= thr
    X2, y2 = X[keep], y[keep]
    # 重新计算质心（便于调试），但 label_map 不变
    cent = ds.centroids
    return LabeledDataset(X=X2, y=y2, centroids=cent, label_map=ds.label_map)


def enforce_balance(ds: LabeledDataset, max_ratio: float = 5.0, random_state: int = 0) -> LabeledDataset:
    """论文要求训练数据两类比例在 1/5~5 之间，这里做简单下采样。"""
    rng = np.random.default_rng(random_state)
    X, y = ds.X, ds.y
    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]
    n0, n1 = len(idx0), len(idx1)
    if n0 == 0 or n1 == 0:
        return ds

    # 让多数类不超过 max_ratio * 少数类
    if n0 > max_ratio * n1:
        keep0 = rng.choice(idx0, size=int(max_ratio * n1), replace=False)
        keep = np.concatenate([keep0, idx1])
    elif n1 > max_ratio * n0:
        keep1 = rng.choice(idx1, size=int(max_ratio * n0), replace=False)
        keep = np.concatenate([idx0, keep1])
    else:
        keep = np.arange(len(X))

    keep = np.sort(keep)
    return LabeledDataset(X=X[keep], y=y[keep], centroids=ds.centroids, label_map=ds.label_map)
