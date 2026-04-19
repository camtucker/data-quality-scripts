# Data Quality Automation Scripts

A collection of Python scripts to automate data quality checks. These scripts help identify missing values, ensure data consistency, and detect duplicates with minimal setup.

![Python](https://img.shields.io/badge/python-v3.7+-blue.svg)

## Features

- **Missing Value Detector**: Automatically identify and categorize missing data with impact assessment
- **Consistency Checker**: Catch impossible values, statistical outliers, and validation issues
- **Duplicate Detector**: Find exact and partial duplicates with pattern recognition

## Requirements

- Python 3.7+
- pandas
- numpy

## Installation

```bash
git clone <your-repo-url>
cd data-quality-scripts
pip install -r requirements.txt
```

## Basic Usage

```python
import pandas as pd
from data_quality import check_missing_values, check_data_consistency, check_duplicates

df = pd.read_csv('your_data.csv')

missing_report = check_missing_values(df)
consistency_issues = check_data_consistency(df, date_columns=['date_column'], numeric_columns=['amount_column'])
duplicate_report = check_duplicates(df, subset_columns=['id', 'transaction_date'])
```

## Example Output

### Missing Value Report
```
           total_missing  percent_missing impact
email               150            15.0%   High
phone                50             5.0%   Low
address              80             8.0%   Medium
```

### Consistency Report
```
WARNING: 5 future dates found in transaction_date
WARNING: 12 outliers found in amount_column
```

### Duplicate Report
```
{
    'exact_duplicates': 25,
    'partial_duplicates': 42
}
```

## Configuration

```python
validation_rules = {
    'date_columns': ['transaction_date', 'signup_date'],
    'numeric_ranges': {
        'age': (0, 120),
        'transaction_amount': (0, 1000000)
    }
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
