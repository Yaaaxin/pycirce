"""Input validation, table parsing and splitting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import pycirce as pc
from pycirce.data import leave_one_group_out


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "test_id": ["001", "002", "003", "004"],
            "group": ["A", "A", "B", "B"],
            "z": [1.0, 2.0, 3.0, 4.0],
            "y_nominal": [0.5, 2.5, 2.0, 4.0],
            "h_htc": [1.0, 0.5, 0.2, 0.1],
            "comment": ["x", "y", "z", "w"],
            "h_friction": [0.0, 0.3, 0.6, 0.9],
            "s": [0.1, 0.1, 0.2, 0.2],
        }
    )


class TestFromArrays:
    def test_defaults_and_immutability(self) -> None:
        r = np.array([0.1, 0.2, 0.3])
        H = np.ones((3, 2))
        data = pc.CirceData.from_arrays(r, H, [1.0, 1.0, 1.0])
        assert (data.n, data.d) == (3, 2)
        assert data.param_names == ("p0", "p1")
        assert data.test_ids == ("0", "1", "2")
        assert data.groups is None
        np.testing.assert_array_equal(data.alpha_star, [0.0, 0.0])
        r[0] = 99.0  # the input is copied
        assert data.r[0] == 0.1
        with pytest.raises(ValueError, match="read-only"):
            data.H[0, 0] = 5.0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"r": [np.nan, 0.0]}, "NaN"),
            ({"r": [[0.0, 0.0]]}, "dimension"),
            ({"r": ["a", "b"]}, "float"),
            ({"H": [1.0, 1.0]}, "dimension"),
            ({"H": [[1.0], [1.0], [1.0]]}, "shape"),
            ({"H": np.ones((2, 0))}, "d >= 1"),
            ({"s": [1.0, 0.0]}, "strictly positive"),
            ({"s": [1.0, -1.0]}, "strictly positive"),
            ({"s": [1.0]}, "shape"),
            ({"test_ids": ["a", "a"]}, "duplicated"),
            ({"test_ids": ["a", ""]}, "empty"),
            ({"param_names": ["x", "y"]}, "expected 1"),
            ({"groups": ["g"]}, "expected 2"),
            ({"alpha_star": [0.0, 1.0]}, "alpha_star"),
        ],
    )
    def test_invalid_inputs(self, kwargs: dict[str, object], match: str) -> None:
        args: dict[str, object] = {"r": [0.1, 0.2], "H": [[1.0], [2.0]], "s": [1.0, 1.0]}
        args.update(kwargs)
        with pytest.raises(pc.CirceDataError, match=match):
            pc.CirceData.from_arrays(**args)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("r", "H", "s"),
        [
            ([0.1], [[1.0]], [1e-200]),  # s^2 underflows to 0
            ([0.1], [[1.0]], [1e200]),  # s^2 overflows
            ([0.1], [[1e160]], [1.0]),  # H^2 overflows
            ([1e160], [[1.0]], [1.0]),  # r^2 overflows
            ([0.1], [[1e100]], [1e-100]),  # (h / s)^2 overflows
        ],
    )
    def test_values_out_of_floating_point_range(self, r: Any, H: Any, s: Any) -> None:
        """Review: such inputs used to give NaN or -inf log-likelihoods."""
        with pytest.raises(pc.CirceDataError, match="floating-point range"):
            pc.CirceData.from_arrays(r, H, s)

    def test_duplicate_param_names(self) -> None:
        with pytest.raises(pc.CirceDataError, match="duplicated"):
            pc.CirceData.from_arrays([0.0], [[1.0, 1.0]], [1.0], param_names=["a", "a"])

    def test_empty_data(self) -> None:
        with pytest.raises(pc.CirceDataError):
            pc.CirceData.from_arrays(np.zeros(0), np.zeros((0, 1)), np.zeros(0))

    def test_direct_construction_requires_validated_arrays(self) -> None:
        with pytest.raises(pc.CirceDataError, match="read-only"):
            pc.CirceData(
                r=np.zeros(1),
                H=np.ones((1, 1)),
                s=np.ones(1),
                param_names=("a",),
                test_ids=("t",),
                groups=None,
                alpha_star=np.zeros(1),
            )


class TestTable:
    def test_from_dataframe(self) -> None:
        data = pc.CirceData.from_dataframe(_table())
        np.testing.assert_allclose(data.r, [0.5, -0.5, 1.0, 0.0])
        assert data.param_names == ("htc", "friction")
        np.testing.assert_allclose(data.H[:, 1], [0.0, 0.3, 0.6, 0.9])
        assert data.test_ids == ("001", "002", "003", "004")
        assert data.groups == ("A", "A", "B", "B")

    def test_group_is_optional(self) -> None:
        data = pc.CirceData.from_dataframe(_table().drop(columns="group"))
        assert data.groups is None

    def test_missing_column(self) -> None:
        with pytest.raises(pc.CirceDataError, match="y_nominal"):
            pc.CirceData.from_dataframe(_table().drop(columns="y_nominal"))

    def test_no_sensitivity_column(self) -> None:
        with pytest.raises(pc.CirceDataError, match="h_"):
            pc.CirceData.from_dataframe(_table().drop(columns=["h_htc", "h_friction"]))

    def test_unnamed_sensitivity_column(self) -> None:
        with pytest.raises(pc.CirceDataError, match="h_"):
            pc.CirceData.from_dataframe(_table().rename(columns={"h_htc": "h_"}))

    def test_missing_value(self) -> None:
        table = _table()
        table.loc[2, "z"] = np.nan
        with pytest.raises(pc.CirceDataError, match="NaN"):
            pc.CirceData.from_dataframe(table)

    @pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
    def test_missing_group_label_is_rejected(self, missing: Any) -> None:
        """Review: a missing label used to become the group "nan"."""
        table = _table().astype({"group": object})
        table.loc[1, "group"] = missing
        with pytest.raises(pc.CirceDataError, match="groups: missing labels at positions \\[1\\]"):
            pc.CirceData.from_dataframe(table)

    def test_missing_label_in_csv_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "tests.csv"
        table = _table()
        table.loc[3, "test_id"] = None
        table.to_csv(path, index=False)
        with pytest.raises(pc.CirceDataError, match="test_ids: missing"):
            pc.CirceData.read_csv(path)

    def test_read_csv_keeps_identifiers_as_text(self, tmp_path: Path) -> None:
        path = tmp_path / "tests.csv"
        _table().to_csv(path, index=False)
        data = pc.CirceData.read_csv(path, alpha_star=[0.0, 1.0])
        assert data.test_ids[0] == "001"
        np.testing.assert_array_equal(data.alpha_star, [0.0, 1.0])


class TestSplitting:
    def test_subset_by_mask_and_indices(self) -> None:
        data = pc.CirceData.from_dataframe(_table())
        by_mask = data.subset(np.array([True, False, True, False]))
        by_idx = data.subset([0, 2])
        assert by_mask.test_ids == by_idx.test_ids == ("001", "003")
        assert by_idx.groups == ("A", "B")

    @pytest.mark.parametrize("indices", [[], [0, 0], [4], [-1], [0.5], [[0, 1]]])
    def test_invalid_subset(self, indices: Any) -> None:
        data = pc.CirceData.from_dataframe(_table())
        with pytest.raises(pc.CirceDataError):
            data.subset(indices)

    def test_invalid_mask_length(self) -> None:
        data = pc.CirceData.from_dataframe(_table())
        with pytest.raises(pc.CirceDataError, match="mask"):
            data.subset(np.array([True, False]))

    def test_leave_one_group_out_partitions_the_data(self) -> None:
        data = pc.CirceData.from_dataframe(_table())
        splits = list(leave_one_group_out(data))
        assert [g for g, _, _ in splits] == ["A", "B"]
        for g, train, test in splits:
            assert set(test.groups or ()) == {g}
            assert g not in set(train.groups or ())
            assert sorted(train.test_ids + test.test_ids) == sorted(data.test_ids)

    def test_leave_one_group_out_requires_groups(self) -> None:
        no_groups = pc.CirceData.from_dataframe(_table().drop(columns="group"))
        with pytest.raises(pc.CirceDataError, match="group labels"):
            list(leave_one_group_out(no_groups))
        one_group = pc.CirceData.from_dataframe(_table().assign(group="A"))
        with pytest.raises(pc.CirceDataError, match="two groups"):
            list(leave_one_group_out(one_group))
