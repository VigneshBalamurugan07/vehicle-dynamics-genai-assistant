"""
Unit Test Suite for Task 4 and Task 5 Timestamp Calculators
"""

import pytest
from task4_task5_time_diff.time_calculator import (
    calculate_hour_difference,
    calculate_business_hour_difference,
    parse_timestamp
)


class TestTask4HourDifference:
    """Test cases for Task 4: Standard Full Hour Difference."""

    def test_prompt_example(self):
        """Prompt Example: 2022/02/15 00:05 and 2022/02/15 01:00 returns 1 hour."""
        assert calculate_hour_difference("2022/02/15 00:05", "2022/02/15 01:00") == 1

    def test_exact_hours(self):
        assert calculate_hour_difference("2017/05/13 12:00", "2017/05/13 17:00") == 5

    def test_reverse_order(self):
        """Order of arguments should not affect absolute result."""
        assert calculate_hour_difference("2022/02/15 01:00", "2022/02/15 00:05") == 1

    def test_rounding_down(self):
        # 20 minutes = 0.33 hours -> rounds to 0
        assert calculate_hour_difference("2022/02/15 10:00", "2022/02/15 10:20") == 0

    def test_rounding_up(self):
        # 30 minutes = 0.5 hours -> rounds up to 1
        assert calculate_hour_difference("2022/02/15 10:00", "2022/02/15 10:30") == 1

    def test_overnight(self):
        assert calculate_hour_difference("2022/02/15 22:00", "2022/02/16 04:00") == 6

    def test_multi_day(self):
        assert calculate_hour_difference("2022/02/01 00:00", "2022/02/03 12:00") == 60

    def test_invalid_format(self):
        with pytest.raises(ValueError):
            calculate_hour_difference("15-02-2022 00:00", "2022/02/15 01:00")


class TestTask5BusinessHourDifference:
    """Test cases for Task 5: Business Hours (09:00-17:00) on Weekdays."""

    def test_same_day_within_business_hours(self):
        # 09:00 to 17:00 on Tuesday = 8 hours
        assert calculate_business_hour_difference("2022/02/15 09:00", "2022/02/15 17:00") == 8

    def test_partial_day_business_hours(self):
        # 10:00 to 14:00 on Tuesday = 4 hours
        assert calculate_business_hour_difference("2022/02/15 10:00", "2022/02/15 14:00") == 4

    def test_outside_business_hours_same_day(self):
        # 07:00 to 09:00 -> 0 business hours
        assert calculate_business_hour_difference("2022/02/15 07:00", "2022/02/15 09:00") == 0
        # 17:00 to 22:00 -> 0 business hours
        assert calculate_business_hour_difference("2022/02/15 17:00", "2022/02/15 22:00") == 0

    @pytest.mark.parametrize("start,end,expected", [
        # Saturday 10:00 to Sunday 16:00 -> 0 business hours
        ("2022/02/12 10:00", "2022/02/13 16:00", 0),
        # Friday 16:00 to Monday 10:00 -> 1h (Fri) + 1h (Mon) = 2 hours
        ("2022/02/11 16:00", "2022/02/14 10:00", 2),
        # Full weekday week Mon 09:00 to Fri 17:00 = 40 hours
        ("2022/02/14 09:00", "2022/02/18 17:00", 40),
    ])
    def test_weekend_spans(self, start, end, expected):
        assert calculate_business_hour_difference(start, end) == expected

    def test_sub_hour_business_rounding(self):
        # 09:00 to 09:25 -> 25 mins = 0.416h -> 0 hours
        assert calculate_business_hour_difference("2022/02/15 09:00", "2022/02/15 09:25") == 0
        # 09:00 to 09:35 -> 35 mins = 0.583h -> 1 hour
        assert calculate_business_hour_difference("2022/02/15 09:00", "2022/02/15 09:35") == 1
