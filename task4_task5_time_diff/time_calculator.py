"""
Task 4 & Task 5: Timestamp Difference Calculators

Task 4 Objective:
Calculate full hour difference between two timestamps formatted as 'YYYY/MM/DD HH:MM',
rounded to the nearest integer.

Task 5 Objective:
Expand the calculation to count ONLY business hours (09:00 - 17:00) on weekdays (Mon-Fri).
"""

from datetime import datetime, timedelta
import math


def parse_timestamp(timestamp_str: str) -> datetime:
    """Parse string timestamp of format 'YYYY/MM/DD HH:MM' into datetime object."""
    try:
        return datetime.strptime(timestamp_str.strip(), "%Y/%m/%d %H:%M")
    except ValueError as e:
        raise ValueError(f"Invalid timestamp format '{timestamp_str}'. Expected format 'YYYY/MM/DD HH:MM'.") from e


def _round_half_up(value: float) -> int:
    """Standard half-up rounding (0.5 rounds up to 1)."""
    return math.floor(value + 0.5)


def calculate_hour_difference(start_time: str, end_time: str) -> int:
    """
    Task 4 Implementation:
    Calculates the absolute difference in hours between two timestamps ('YYYY/MM/DD HH:MM'),
    rounded to the nearest full hour.

    Example:
        calculate_hour_difference("2022/02/15 00:05", "2022/02/15 01:00") -> 1
    """
    dt1 = parse_timestamp(start_time)
    dt2 = parse_timestamp(end_time)

    # Calculate absolute total difference in seconds
    delta_seconds = abs((dt2 - dt1).total_seconds())
    diff_hours = delta_seconds / 3600.0

    return _round_half_up(diff_hours)


def calculate_business_hour_difference(start_time: str, end_time: str) -> int:
    """
    Task 5 Implementation:
    Calculates the time difference in hours between two timestamps ('YYYY/MM/DD HH:MM'),
    considering ONLY business hours (09:00 - 17:00) on weekdays (Monday - Friday).

    - Weekdays: Monday (0) to Friday (4). Saturday (5) & Sunday (6) are excluded.
    - Business Hours: 09:00 to 17:00 (8 business hours per day).
    - Result is rounded to the nearest full hour.

    Example:
        calculate_business_hour_difference("2022/02/11 16:00", "2022/02/14 10:00")
        Friday 16:00-17:00 (1 hr) + Sat/Sun (0 hr) + Monday 09:00-10:00 (1 hr) -> 2 hours.
    """
    dt1 = parse_timestamp(start_time)
    dt2 = parse_timestamp(end_time)

    # Handle chronological order (ensure start <= end)
    start_dt = min(dt1, dt2)
    end_dt = max(dt1, dt2)

    total_business_minutes = 0.0

    # Iterate day by day from start date to end date
    current_date = start_dt.date()
    end_date = end_dt.date()

    while current_date <= end_date:
        # Check if weekday (0 = Monday, ..., 4 = Friday)
        if current_date.weekday() < 5:
            # Define business window for current day
            biz_start = datetime.combine(current_date, datetime.min.time()).replace(hour=9, minute=0)
            biz_end = datetime.combine(current_date, datetime.min.time()).replace(hour=17, minute=0)

            # Determine actual overlap window for this day
            overlap_start = max(start_dt, biz_start)
            overlap_end = min(end_dt, biz_end)

            if overlap_start < overlap_end:
                day_minutes = (overlap_end - overlap_start).total_seconds() / 60.0
                total_business_minutes += day_minutes

        current_date += timedelta(days=1)

    total_business_hours = total_business_minutes / 60.0
    return _round_half_up(total_business_hours)


if __name__ == "__main__":
    # Quick self-test demonstration
    t1 = "2022/02/15 00:05"
    t2 = "2022/02/15 01:00"
    print(f"Task 4 Example ({t1} -> {t2}): {calculate_hour_difference(t1, t2)} hour(s)")

    # Friday 16:00 to Monday 10:00 -> 1h Fri + 1h Mon = 2h
    t3 = "2022/02/11 16:00"  # Friday
    t4 = "2022/02/14 10:00"  # Monday
    print(f"Task 5 Business Hours ({t3} -> {t4}): {calculate_business_hour_difference(t3, t4)} hour(s)")
