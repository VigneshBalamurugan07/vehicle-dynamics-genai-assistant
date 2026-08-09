# Task 4 & Task 5: Timestamp Difference Calculators

## Overview
- **Task 4**: Calculates full hour difference between two timestamps (`YYYY/MM/DD HH:MM`) rounded to the nearest integer.
- **Task 5**: Expands Task 4 calculation to count ONLY business hours (09:00 - 17:00) on weekdays (Monday - Friday).

## Key Files
- `time_calculator.py`: Contains `calculate_hour_difference` and `calculate_business_hour_difference`.
- `test_time_calculator.py`: Pytest unit test suite with 15 test cases covering edge cases.

## Quickstart
```bash
pytest task4_task5_time_diff/test_time_calculator.py -v
```
