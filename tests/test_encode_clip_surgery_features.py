from __future__ import annotations

import numpy as np
import pytest

from scripts.counterfactual.encode_clip_surgery_features import selected_partition_rows


def test_selected_partition_rows_preserves_order() -> None:
    partitions = np.asarray(["train", "development", "train", "development"])
    assert selected_partition_rows(partitions, "development").tolist() == [1, 3]


def test_selected_partition_rows_rejects_empty_partition() -> None:
    with pytest.raises(ValueError, match="no images"):
        selected_partition_rows(np.asarray(["train"]), "development")
