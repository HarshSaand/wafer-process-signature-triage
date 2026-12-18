import numpy as np
import pandas as pd

from wafer_process_ai.v2_data import (
    CLASS_NAMES, V2_FEATURE_NAMES, canonical_label, categorical_features,
    map_sha256, one_hot_map, resize_categorical,
)
from wafer_process_ai.v2_splits import choose_common_test, overlap_counts, select_matched_rows


def test_nested_labels_do_not_conflate_null_and_none():
    assert canonical_label(np.array([], dtype=object)) is None
    assert canonical_label(None) is None
    assert canonical_label(np.array([["none"]])) == "none"
    assert canonical_label(np.array([["Edge-Loc"]])) == "Edge-Loc"


def test_aspect_preserving_categorical_resize_and_one_hot():
    source = np.zeros((10, 20), dtype=np.uint8)
    source[2:8, 3:17] = 1; source[4:6, 8:12] = 2
    resized = resize_categorical(source, 64)
    assert resized.shape == (64, 64)
    assert set(np.unique(resized)) == {0, 1, 2}
    encoded = one_hot_map(resized)
    assert encoded.shape == (3, 64, 64)
    assert np.allclose(encoded.sum(0), 1)
    # 2:1 aspect should occupy 64x32, centered vertically.
    assert np.any(resized[16:48]) and not np.any(resized[:15]) and not np.any(resized[49:])


def test_hash_uses_original_shape_and_features_are_finite():
    left = np.ones((4, 8), dtype=np.uint8); right = np.ones((8, 4), dtype=np.uint8)
    assert map_sha256(left) != map_sha256(right)
    left[1:3, 3:5] = 2
    values = categorical_features(left)
    assert values.shape == (len(V2_FEATURE_NAMES),)
    assert np.isfinite(values).all()


def test_common_test_keeps_exact_groups_intact():
    rows = []
    for class_index, label in enumerate(CLASS_NAMES[:3]):
        for index in range(30):
            rows.append({"row_id": len(rows), "label": label, "lot_name": f"lot_{class_index}_{index // 3}",
                         "exact_group": f"group_{class_index}_{index // 2}"})
    frame = pd.DataFrame(rows)
    test_ids = choose_common_test(frame, 0.15, 7)
    chosen = frame[frame["row_id"].isin(test_ids)]
    for group in chosen["exact_group"].unique():
        assert set(frame.loc[frame["exact_group"] == group, "row_id"]).issubset(test_ids)


def test_matched_selection_is_reproducible_and_lot_overlap_counts_work():
    frame = pd.DataFrame([
        {"row_id": index, "label": "Center" if index < 10 else "Donut",
         "lot_name": f"lot_{index // 3}", "exact_group": f"group_{index}"}
        for index in range(20)
    ])
    targets = {"Center": 5, "Donut": 5}
    assert select_matched_rows(frame, targets, 9) == select_matched_rows(frame, targets, 9)
    assigned = frame.copy(); assigned["split"] = ["train"] * 7 + ["val"] * 6 + ["test"] * 7
    overlaps = overlap_counts(assigned)
    assert overlaps["train_val"] >= 1 and overlaps["val_test"] >= 1
