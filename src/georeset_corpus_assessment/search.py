"""Exact cosine nearest-neighbour search on one GPU. Runs on a GPU node only."""

from __future__ import annotations

import numpy as np

QUERY_CHUNK = 1024


class GpuNearest:  # pragma: no cover
    """Top-k search over L2-normalised vectors, where a dot product is the cosine."""

    def __call__(
        self, queries: np.ndarray, keys: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the indices and similarities of each query's k nearest keys."""
        import torch  # noqa: PLC0415  # ty: ignore[import-not-found]

        on_gpu = torch.from_numpy(keys).to("cuda", torch.float16)
        indices, values = [], []
        for start in range(0, len(queries), QUERY_CHUNK):
            chunk = torch.from_numpy(queries[start : start + QUERY_CHUNK])
            top = (chunk.to("cuda", torch.float16) @ on_gpu.T).topk(k, dim=1)
            indices.append(top.indices.cpu().numpy())
            values.append(top.values.float().cpu().numpy())
        return np.concatenate(indices), np.concatenate(values)
