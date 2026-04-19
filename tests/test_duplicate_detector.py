import pandas as pd
import pytest
from src.data_quality import check_duplicates


@pytest.fixture
def exact_dupe_df():
    return pd.DataFrame({'a': [1, 1, 2], 'b': ['x', 'x', 'y']})


@pytest.fixture
def partial_dupe_df():
    return pd.DataFrame({'id': [1, 1, 2], 'val': ['a', 'b', 'c']})


@pytest.fixture
def clean_df():
    return pd.DataFrame({'id': [1, 2, 3], 'val': ['a', 'b', 'c']})


def test_returns_dict(clean_df):
    result = check_duplicates(clean_df)
    assert isinstance(result, dict)


def test_result_keys(clean_df):
    result = check_duplicates(clean_df)
    assert {'exact_duplicates', 'partial_duplicates', 'duplicate_groups', 'summary'}.issubset(result.keys())


def test_summary_keys(clean_df):
    result = check_duplicates(clean_df)
    assert {'total_rows', 'exact_duplicate_percentage', 'partial_duplicate_percentage'}.issubset(result['summary'].keys())


def test_exact_duplicates_detected(exact_dupe_df):
    result = check_duplicates(exact_dupe_df)
    assert result['exact_duplicates'] == 1


def test_no_exact_duplicates(clean_df):
    result = check_duplicates(clean_df)
    assert result['exact_duplicates'] == 0
    assert result['summary']['exact_duplicate_percentage'] == 0.0


def test_exact_duplicate_percentage(exact_dupe_df):
    result = check_duplicates(exact_dupe_df)
    expected = round(1 / 3 * 100, 2)
    assert result['summary']['exact_duplicate_percentage'] == expected


def test_partial_duplicates_on_subset(partial_dupe_df):
    result = check_duplicates(partial_dupe_df, subset_columns=['id'])
    assert result['partial_duplicates'] == 1


def test_no_partial_duplicates_without_subset(partial_dupe_df):
    result = check_duplicates(partial_dupe_df)
    assert result['partial_duplicates'] == 0


def test_partial_duplicate_groups_populated(partial_dupe_df):
    result = check_duplicates(partial_dupe_df, subset_columns=['id'])
    assert len(result['duplicate_groups']) == 1


def test_duplicate_group_structure(partial_dupe_df):
    result = check_duplicates(partial_dupe_df, subset_columns=['id'])
    group = result['duplicate_groups'][0]
    assert 'columns' in group
    assert 'count' in group
    assert 'values' in group
    assert group['columns'] == ['id']


def test_no_duplicate_groups_when_clean(clean_df):
    result = check_duplicates(clean_df, subset_columns=['id'])
    assert result['duplicate_groups'] == []


def test_total_rows_in_summary(clean_df):
    result = check_duplicates(clean_df)
    assert result['summary']['total_rows'] == 3


def test_partial_duplicate_percentage(partial_dupe_df):
    result = check_duplicates(partial_dupe_df, subset_columns=['id'])
    expected = round(1 / 3 * 100, 2)
    assert result['summary']['partial_duplicate_percentage'] == expected


def test_partial_duplicate_percentage_zero_without_subset(clean_df):
    result = check_duplicates(clean_df)
    assert result['summary']['partial_duplicate_percentage'] == 0


def test_multiple_duplicate_groups():
    df = pd.DataFrame({'id': [1, 1, 2, 2, 3], 'val': ['a', 'b', 'c', 'd', 'e']})
    result = check_duplicates(df, subset_columns=['id'])
    assert result['partial_duplicates'] == 2
    assert len(result['duplicate_groups']) == 2


def test_all_rows_exact_duplicates():
    df = pd.DataFrame({'a': [1, 1, 1]})
    result = check_duplicates(df)
    assert result['exact_duplicates'] == 2
    assert result['summary']['exact_duplicate_percentage'] == round(2 / 3 * 100, 2)
