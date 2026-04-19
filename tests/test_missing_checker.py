import pandas as pd
import numpy as np
import pytest
from src.data_quality import check_missing_values


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        'high_missing': [None] * 16 + [1.0] * 84,   # 16% -> High
        'medium_missing': [None] * 10 + [1.0] * 90,  # 10% -> Medium
        'low_missing': [None] * 3 + [1.0] * 97,      # 3%  -> Low
        'no_missing': [1.0] * 100,
    })


def test_returns_dataframe(sample_df):
    result = check_missing_values(sample_df)
    assert isinstance(result, pd.DataFrame)


def test_columns_present(sample_df):
    result = check_missing_values(sample_df)
    assert set(['total_missing', 'percent_missing', 'impact', 'column_type', 'total_rows']).issubset(result.columns)


def test_high_impact_threshold(sample_df):
    result = check_missing_values(sample_df)
    assert result.loc['high_missing', 'impact'] == 'High'


def test_medium_impact_threshold(sample_df):
    result = check_missing_values(sample_df)
    assert result.loc['medium_missing', 'impact'] == 'Medium'


def test_low_impact_threshold(sample_df):
    result = check_missing_values(sample_df)
    assert result.loc['low_missing', 'impact'] == 'Low'


def test_no_missing_values(sample_df):
    result = check_missing_values(sample_df)
    assert result.loc['no_missing', 'total_missing'] == 0
    assert result.loc['no_missing', 'percent_missing'] == 0.0
    assert result.loc['no_missing', 'impact'] == 'Low'


def test_total_missing_count(sample_df):
    result = check_missing_values(sample_df)
    assert result.loc['high_missing', 'total_missing'] == 16
    assert result.loc['medium_missing', 'total_missing'] == 10


def test_percent_missing_calculation(sample_df):
    result = check_missing_values(sample_df)
    assert result.loc['high_missing', 'percent_missing'] == 16.0
    assert result.loc['medium_missing', 'percent_missing'] == 10.0


def test_sorted_descending_by_percent(sample_df):
    result = check_missing_values(sample_df)
    percents = result['percent_missing'].tolist()
    assert percents == sorted(percents, reverse=True)


def test_total_rows_metadata(sample_df):
    result = check_missing_values(sample_df)
    assert (result['total_rows'] == 100).all()


def test_empty_dataframe():
    result = check_missing_values(pd.DataFrame({'a': pd.Series([], dtype=float)}))
    assert result.loc['a', 'total_missing'] == 0


def test_all_missing():
    df = pd.DataFrame({'a': [None] * 10})
    result = check_missing_values(df)
    assert result.loc['a', 'total_missing'] == 10
    assert result.loc['a', 'percent_missing'] == 100.0
    assert result.loc['a', 'impact'] == 'High'
