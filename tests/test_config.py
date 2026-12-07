import config as C


def test_columns_are_unique_and_complete():
    assert len(C.COLUMNS) == 36
    assert len(set(C.COLUMNS)) == 36
    assert C.TARGET in C.COLUMNS


def test_column_groups_are_subsets_of_columns():
    for group in (C.NUM_COLS, C.FUITE, C.A_SUPPRIMER, C.NON_INPUTS, C.ABSOLUES):
        assert set(group) <= set(C.COLUMNS)


def test_ordinal_and_nominal_are_disjoint():
    assert not set(C.ORDINALES) & set(C.NOMINALES)


def test_class_bins_sorted_and_cover_a_to_g():
    assert C.CLASS_BINS == sorted(C.CLASS_BINS)
    assert len(C.CLASS_BINS) == 6  # 6 seuils -> 7 classes A..G


def test_target_not_in_leakage_columns():
    assert C.TARGET not in C.FUITE
