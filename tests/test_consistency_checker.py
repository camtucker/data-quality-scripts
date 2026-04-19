import pandas as pd
import numpy as np
import pytest
from datetime import datetime, timedelta
from src.data_quality import check_data_consistency


@pytest.fixture
def future_date_df():
    return pd.DataFrame({
        'created_at': [
            datetime.now() + timedelta(days=5),
            datetime.now() + timedelta(days=10),
            datetime.now() - timedelta(days=1),
        ]
    })


@pytest.fixture
def outlier_df():
    return pd.DataFrame({'amount': [10] * 98 + [9999, -9999]})


def test_returns_dict():
    df = pd.DataFrame({'a': [1, 2, 3]})
    result = check_data_consistency(df)
    assert isinstance(result, dict)


def test_result_keys():
    df = pd.DataFrame({'a': [1]})
    result = check_data_consistency(df)
    assert 'issues_found' in result
    assert 'summary' in result
    assert 'details' in result


def test_no_issues_when_no_columns_specified():
    df = pd.DataFrame({'a': [1, 2, 3]})
    result = check_data_consistency(df)
    assert result['summary']['total_issues'] == 0
    assert result['issues_found'] == []


def test_future_dates_detected(future_date_df):
    result = check_data_consistency(future_date_df, date_columns=['created_at'])
    assert result['summary']['total_issues'] == 1
    assert any('future dates' in msg for msg in result['issues_found'])


def test_future_dates_count_in_details(future_date_df):
    result = check_data_consistency(future_date_df, date_columns=['created_at'])
    assert result['details']['created_at']['future_dates'] == 2


def test_future_dates_detail_keys(future_date_df):
    result = check_data_consistency(future_date_df, date_columns=['created_at'])
    detail = result['details']['created_at']
    assert 'min_date' in detail
    assert 'max_date' in detail


def test_no_future_dates_no_issue():
    df = pd.DataFrame({'created_at': [datetime.now() - timedelta(days=i) for i in range(1, 4)]})
    result = check_data_consistency(df, date_columns=['created_at'])
    assert result['summary']['total_issues'] == 0


def test_missing_date_column_skipped():
    df = pd.DataFrame({'a': [1]})
    result = check_data_consistency(df, date_columns=['nonexistent'])
    assert result['summary']['total_issues'] == 0


def test_outliers_detected(outlier_df):
    result = check_data_consistency(outlier_df, numeric_columns=['amount'])
    assert result['summary']['total_issues'] == 1
    assert any('outliers' in msg for msg in result['issues_found'])


def test_outlier_detail_keys(outlier_df):
    result = check_data_consistency(outlier_df, numeric_columns=['amount'])
    detail = result['details']['amount']
    assert {'outliers', 'Q1', 'Q3', 'IQR'}.issubset(detail.keys())


def test_no_outliers_no_issue():
    df = pd.DataFrame({'amount': list(range(100))})
    result = check_data_consistency(df, numeric_columns=['amount'])
    assert result['summary']['total_issues'] == 0


def test_missing_numeric_column_skipped():
    df = pd.DataFrame({'a': [1]})
    result = check_data_consistency(df, numeric_columns=['nonexistent'])
    assert result['summary']['total_issues'] == 0


def test_custom_rule_fires():
    df = pd.DataFrame({'age': [-1, 25, 30]})
    rules = {'no_negative_age': lambda d: 'negative age found' if (d['age'] < 0).any() else None}
    result = check_data_consistency(df, custom_rules=rules)
    assert result['summary']['total_issues'] == 1
    assert any("no_negative_age" in msg for msg in result['issues_found'])


def test_custom_rule_passes():
    df = pd.DataFrame({'age': [20, 25, 30]})
    rules = {'no_negative_age': lambda d: None}
    result = check_data_consistency(df, custom_rules=rules)
    assert result['summary']['total_issues'] == 0


def test_custom_rule_exception_captured():
    df = pd.DataFrame({'a': [1]})
    rules = {'bad_rule': lambda d: 1 / 0}
    result = check_data_consistency(df, custom_rules=rules)
    assert result['summary']['total_issues'] == 1
    assert any('Error applying custom rule' in msg for msg in result['issues_found'])


def test_multiple_issues_counted():
    df = pd.DataFrame({
        'created_at': [datetime.now() + timedelta(days=1)] * 2 + [datetime.now() - timedelta(days=i) for i in range(1, 99)],
        'amount': [10.0] * 98 + [9999.0, -9999.0],
    })
    result = check_data_consistency(df, date_columns=['created_at'], numeric_columns=['amount'])
    assert result['summary']['total_issues'] == 2
