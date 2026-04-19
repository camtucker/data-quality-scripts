import pandas as pd
import numpy as np
import pytest
from src.data_quality import check_outliers


@pytest.fixture
def iqr_outlier_df():
    # 98 normal values, 2 extreme outliers
    return pd.DataFrame({'amount': [10.0] * 98 + [9999.0, -9999.0]})


@pytest.fixture
def clean_df():
    return pd.DataFrame({'amount': [10.0, 11.0, 12.0, 10.5, 11.5]})


@pytest.fixture
def multi_column_df():
    return pd.DataFrame({
        'amount': [10.0] * 98 + [9999.0, -9999.0],
        'age':    [30.0] * 98 + [500.0, -50.0],
        'name':   ['alice'] * 100,           # non-numeric, should be ignored
    })


# --- return structure ---

def test_returns_dict(clean_df):
    result = check_outliers(clean_df)
    assert isinstance(result, dict)


def test_result_keys(clean_df):
    result = check_outliers(clean_df)
    assert {'outliers_found', 'summary', 'details'}.issubset(result.keys())


def test_summary_keys(clean_df):
    result = check_outliers(clean_df)
    assert {'method', 'columns_checked', 'total_outlier_rows'}.issubset(result['summary'].keys())


def test_detail_keys_iqr(iqr_outlier_df):
    result = check_outliers(iqr_outlier_df, method='iqr')
    detail = result['details']['amount']
    assert {'method', 'outlier_count', 'lower_bound', 'upper_bound', 'Q1', 'Q3', 'IQR', 'outlier_rows'}.issubset(detail.keys())


def test_detail_keys_zscore(iqr_outlier_df):
    result = check_outliers(iqr_outlier_df, method='zscore')
    detail = result['details']['amount']
    assert {'method', 'outlier_count', 'lower_bound', 'upper_bound', 'mean', 'std', 'zscore_threshold', 'outlier_rows'}.issubset(detail.keys())


# --- IQR method ---

def test_iqr_detects_outliers(iqr_outlier_df):
    result = check_outliers(iqr_outlier_df, method='iqr')
    assert result['outliers_found'] is True
    assert result['details']['amount']['outlier_count'] == 2


def test_iqr_outlier_rows_are_dataframe(iqr_outlier_df):
    result = check_outliers(iqr_outlier_df, method='iqr')
    assert isinstance(result['details']['amount']['outlier_rows'], pd.DataFrame)


def test_iqr_outlier_rows_contain_correct_values(iqr_outlier_df):
    result = check_outliers(iqr_outlier_df, method='iqr')
    outlier_values = result['details']['amount']['outlier_rows']['amount'].tolist()
    assert 9999.0 in outlier_values
    assert -9999.0 in outlier_values


def test_iqr_no_outliers(clean_df):
    result = check_outliers(clean_df, method='iqr')
    assert result['outliers_found'] is False
    assert result['details']['amount']['outlier_count'] == 0


def test_iqr_bounds_present():
    df = pd.DataFrame({'amount': list(range(100))})  # varied data ensures Q1 < Q3
    result = check_outliers(df, method='iqr')
    detail = result['details']['amount']
    assert detail['lower_bound'] < detail['upper_bound']


# --- Z-score method ---

def test_zscore_detects_outliers(iqr_outlier_df):
    result = check_outliers(iqr_outlier_df, method='zscore')
    assert result['outliers_found'] is True
    assert result['details']['amount']['outlier_count'] > 0


def test_zscore_no_outliers(clean_df):
    result = check_outliers(clean_df, method='zscore')
    assert result['outliers_found'] is False


def test_zscore_custom_threshold():
    df = pd.DataFrame({'amount': list(range(100))})
    # tight threshold flags more
    result_tight = check_outliers(df, method='zscore', zscore_threshold=1.0)
    result_loose = check_outliers(df, method='zscore', zscore_threshold=3.0)
    assert result_tight['details']['amount']['outlier_count'] >= result_loose['details']['amount']['outlier_count']


def test_zscore_zero_std_no_crash():
    df = pd.DataFrame({'amount': [5.0] * 10})  # all same value, std=0
    result = check_outliers(df, method='zscore')
    assert result['details']['amount']['outlier_count'] == 0


# --- auto column detection ---

def test_auto_detects_numeric_columns(multi_column_df):
    result = check_outliers(multi_column_df)
    assert 'amount' in result['details']
    assert 'age' in result['details']
    assert 'name' not in result['details']


def test_auto_detected_columns_count(multi_column_df):
    result = check_outliers(multi_column_df)
    assert result['summary']['columns_checked'] == 2


# --- explicit column selection ---

def test_explicit_columns_only(multi_column_df):
    result = check_outliers(multi_column_df, numeric_columns=['amount'])
    assert 'amount' in result['details']
    assert 'age' not in result['details']
    assert result['summary']['columns_checked'] == 1


def test_nonexistent_column_skipped():
    df = pd.DataFrame({'amount': [1.0, 2.0]})
    result = check_outliers(df, numeric_columns=['amount', 'nonexistent'])
    assert 'nonexistent' not in result['details']


# --- summary totals ---

def test_total_outlier_rows_deduped():
    # both columns flag the same rows — total should not double-count
    df = pd.DataFrame({
        'a': [10.0] * 98 + [9999.0, -9999.0],
        'b': [10.0] * 98 + [9999.0, -9999.0],
    })
    result = check_outliers(df, method='iqr')
    assert result['summary']['total_outlier_rows'] == 2


def test_total_outlier_rows_zero_when_clean(clean_df):
    result = check_outliers(clean_df)
    assert result['summary']['total_outlier_rows'] == 0
