import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

def check_outliers(
    df: pd.DataFrame,
    numeric_columns: Optional[List[str]] = None,
    method: str = 'iqr',
    zscore_threshold: float = 3.0
) -> Dict[str, Any]:
    """
    Detects outliers in numeric columns and returns the actual offending rows.

    Args:
        df: Input DataFrame
        numeric_columns: Columns to check. Auto-detects all numeric columns if omitted.
        method: 'iqr' (default) or 'zscore'
        zscore_threshold: Number of standard deviations from mean to flag (zscore only)

    Returns:
        Dictionary containing outlier counts, bounds, and the flagged rows per column
    """
    if numeric_columns is None:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

    outlier_report = {
        'outliers_found': False,
        'summary': {
            'method': method,
            'columns_checked': len(numeric_columns),
            'total_outlier_rows': 0,
        },
        'details': {}
    }

    total_outlier_rows = set()

    for col in numeric_columns:
        if col not in df.columns:
            continue

        series = df[col].dropna()

        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            mask = (df[col] < lower) | (df[col] > upper)
            outlier_rows = df[mask]

            outlier_report['details'][col] = {
                'method': 'iqr',
                'outlier_count': len(outlier_rows),
                'lower_bound': lower,
                'upper_bound': upper,
                'Q1': Q1,
                'Q3': Q3,
                'IQR': IQR,
                'outlier_rows': outlier_rows,
            }

        elif method == 'zscore':
            mean = series.mean()
            std = series.std()

            if std == 0:
                mask = pd.Series(False, index=df.index)
            else:
                mask = ((df[col] - mean) / std).abs() > zscore_threshold

            outlier_rows = df[mask]

            outlier_report['details'][col] = {
                'method': 'zscore',
                'outlier_count': len(outlier_rows),
                'lower_bound': mean - zscore_threshold * std,
                'upper_bound': mean + zscore_threshold * std,
                'mean': mean,
                'std': std,
                'zscore_threshold': zscore_threshold,
                'outlier_rows': outlier_rows,
            }

        total_outlier_rows.update(outlier_rows.index.tolist())

    outlier_report['summary']['total_outlier_rows'] = len(total_outlier_rows)
    outlier_report['outliers_found'] = len(total_outlier_rows) > 0

    return outlier_report
