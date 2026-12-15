"""Unit tests for cron expression validation in workflow_routes.py."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from deep_agent.aegra.workflow_routes import (
    CreateWorkflowRequest,
    _creation_schedule,
    _validate_cron,
)


class TestValidCronExpressions:
    """Expressions that should pass validation without error."""

    @pytest.mark.parametrize(
        "cron",
        [
            "0 9 * * MON",
            "*/30 * * * *",
            "0 0 1 * *",
            "30 14 * * 1-5",
            "0 0 * * *",
            "15 3 * * SUN",
            "0 9 1,15 * *",
            "0 */2 * * *",
            "0 0 1 JAN *",
            "0 12 * 1-6 MON,WED,FRI",
            "0 23 * * *",
            "59 23 31 12 6",
            "0 0 * * 0",
        ],
    )
    def test_valid(self, cron: str) -> None:
        _validate_cron(cron)


class TestInvalidFieldCount:
    def test_too_few_fields(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("* *")
        assert exc_info.value.status_code == 400
        assert "expected 5 fields" in exc_info.value.detail
        assert "got 2" in exc_info.value.detail

    def test_too_many_fields(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * * * *")
        assert exc_info.value.status_code == 400
        assert "got 6" in exc_info.value.detail


class TestInvalidHour:
    """The actual bug that triggered this validation (RHITAIF-2067)."""

    def test_hour_25(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 25 * * *")
        assert exc_info.value.status_code == 400
        assert "hour" in exc_info.value.detail
        assert "0-23" in exc_info.value.detail
        assert "25" in exc_info.value.detail

    def test_hour_24(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 24 * * *")
        assert exc_info.value.status_code == 400
        assert "hour" in exc_info.value.detail


class TestInvalidMinute:
    def test_minute_60(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("60 9 * * *")
        assert exc_info.value.status_code == 400
        assert "minute" in exc_info.value.detail
        assert "0-59" in exc_info.value.detail


class TestInvalidDayOfWeek:
    def test_dow_7_is_sunday(self) -> None:
        _validate_cron("0 9 * * 7")

    def test_dow_8(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * * 8")
        assert exc_info.value.status_code == 400
        assert "day-of-week" in exc_info.value.detail

    def test_dow_negative(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * * -1")
        assert exc_info.value.status_code == 400


class TestInvalidDayOfMonth:
    def test_dom_0(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 0 * *")
        assert exc_info.value.status_code == 400
        assert "day-of-month" in exc_info.value.detail

    def test_dom_32(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 32 * *")
        assert exc_info.value.status_code == 400


class TestInvalidMonth:
    def test_month_0(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * 0 *")
        assert exc_info.value.status_code == 400
        assert "month" in exc_info.value.detail

    def test_month_13(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * 13 *")
        assert exc_info.value.status_code == 400


class TestNonNumericInput:
    def test_garbage_field(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 abc * * *")
        assert exc_info.value.status_code == 400
        assert "expected a number" in exc_info.value.detail


class TestRangeValidation:
    def test_inverted_range(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * * 5-1")
        assert exc_info.value.status_code == 400
        assert "range start" in exc_info.value.detail

    def test_valid_range(self) -> None:
        _validate_cron("0 9 * * 1-5")

    def test_range_with_step(self) -> None:
        _validate_cron("0 0-12/2 * * *")


class TestStepValidation:
    def test_step_zero(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("*/0 * * * *")
        assert exc_info.value.status_code == 400

    def test_valid_step(self) -> None:
        _validate_cron("*/15 * * * *")


class TestNamedAliases:
    def test_month_names(self) -> None:
        _validate_cron("0 0 1 JAN *")
        _validate_cron("0 0 1 DEC *")

    def test_dow_names(self) -> None:
        _validate_cron("0 9 * * MON")
        _validate_cron("0 9 * * SUN")

    def test_dow_name_range(self) -> None:
        _validate_cron("0 9 * * MON-FRI")

    def test_invalid_name(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * * FOO")
        assert exc_info.value.status_code == 400

    def test_case_insensitive_dow(self) -> None:
        _validate_cron("0 9 * * mon")
        _validate_cron("0 9 * * Mon")

    def test_case_insensitive_month(self) -> None:
        _validate_cron("0 0 1 jan *")
        _validate_cron("0 0 1 Jun *")

    def test_all_month_names(self) -> None:
        for m in [
            "JAN",
            "FEB",
            "MAR",
            "APR",
            "MAY",
            "JUN",
            "JUL",
            "AUG",
            "SEP",
            "OCT",
            "NOV",
            "DEC",
        ]:
            _validate_cron(f"0 0 1 {m} *")

    def test_all_dow_names(self) -> None:
        for d in ["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"]:
            _validate_cron(f"0 9 * * {d}")


class TestListValues:
    def test_comma_separated_hours(self) -> None:
        _validate_cron("0 9,12,18 * * *")

    def test_comma_separated_dow(self) -> None:
        _validate_cron("0 9 * * MON,WED,FRI")

    def test_invalid_value_in_list(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9,25 * * *")
        assert exc_info.value.status_code == 400
        assert "hour" in exc_info.value.detail


class TestRangeWithStep:
    def test_range_step_valid(self) -> None:
        _validate_cron("0 0-12/2 * * *")

    def test_range_step_invalid_step(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 1-5/0 * * *")
        assert exc_info.value.status_code == 400

    def test_range_out_of_bounds(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 0-25 * * *")
        assert exc_info.value.status_code == 400
        assert "hour" in exc_info.value.detail


class TestCreationScheduleIntegration:
    """Test that _creation_schedule calls _validate_cron and logs."""

    def test_valid_cron_returns_schedule(self) -> None:
        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * MON",
        )
        result = _creation_schedule(req)
        assert result.cron == "0 9 * * MON"
        assert result.timezone == "UTC"
        assert result.overlap_policy == "skip"

    def test_invalid_cron_raises_400(self) -> None:
        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 25 * * *",
        )
        with pytest.raises(HTTPException) as exc_info:
            _creation_schedule(req)
        assert exc_info.value.status_code == 400
        assert "hour" in exc_info.value.detail

    def test_empty_cron_raises_400(self) -> None:
        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="",
        )
        with pytest.raises(HTTPException) as exc_info:
            _creation_schedule(req)
        assert exc_info.value.status_code == 400
        assert "required" in exc_info.value.detail.lower()

    def test_schedule_object_overrides_cron(self) -> None:
        from deep_agent.temporal.tools.workflow_tools import (
            ScheduleConfig,
        )

        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * *",
            schedule=ScheduleConfig(cron="30 14 * * MON-FRI"),
        )
        result = _creation_schedule(req)
        assert result.cron == "30 14 * * MON-FRI"

    def test_timezone_from_schedule(self) -> None:
        from deep_agent.temporal.tools.workflow_tools import (
            ScheduleConfig,
        )

        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * *",
            schedule=ScheduleConfig(
                cron="0 9 * * *",
                timezone="Asia/Kolkata",
            ),
        )
        result = _creation_schedule(req)
        assert result.timezone == "Asia/Kolkata"

    def test_invalid_overlap_policy_raises_400(self) -> None:
        from deep_agent.temporal.tools.workflow_tools import (
            ScheduleConfig,
        )

        req = CreateWorkflowRequest(
            name="test",
            prompt="hello",
            cron="0 9 * * *",
            schedule=ScheduleConfig(
                cron="0 9 * * *",
                overlap_policy="invalid",
            ),
        )
        with pytest.raises(HTTPException) as exc_info:
            _creation_schedule(req)
        assert exc_info.value.status_code == 400
        assert "overlap_policy" in exc_info.value.detail


class TestFullNameAliases:
    """Full month and weekday names should be accepted."""

    def test_full_month_name(self) -> None:
        _validate_cron("0 0 1 January *")
        _validate_cron("0 0 1 DECEMBER *")

    def test_full_dow_name(self) -> None:
        _validate_cron("0 9 * * Monday")
        _validate_cron("0 9 * * FRIDAY")

    def test_full_dow_range(self) -> None:
        _validate_cron("0 9 * * Monday-Friday")


class TestStepEdgeCases:
    """Step values should not be compared against field maximum."""

    def test_step_above_max_accepted(self) -> None:
        _validate_cron("0 */24 * * *")

    def test_step_with_alias_rejected(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * * */SUN")
        assert exc_info.value.status_code == 400
        assert "step" in exc_info.value.detail.lower()


class TestNumericSyntax:
    """Python int() accepts underscores — we should not."""

    def test_underscore_rejected(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("1_0 9 * * *")
        assert exc_info.value.status_code == 400


class TestZeroPadded:
    """Zero-padded values should be accepted (Temporal parses them)."""

    def test_zero_padded_minute(self) -> None:
        _validate_cron("00 9 * * *")

    def test_many_leading_zeros(self) -> None:
        _validate_cron("00000000000 9 * * *")

    def test_zero_padded_hour(self) -> None:
        _validate_cron("0 09 * * *")

    def test_zero_padded_step(self) -> None:
        _validate_cron("*/01 * * * *")


class TestTabSeparator:
    """Temporal accepts tabs between fields."""

    def test_tab_between_fields(self) -> None:
        _validate_cron("0\t9\t*\t*\t*")

    def test_mixed_tabs_and_spaces(self) -> None:
        _validate_cron("0\t9 * * MON")


class TestPrefixAliases:
    """Temporal accepts unambiguous prefix aliases like SEPT, TU."""

    def test_sept_accepted(self) -> None:
        _validate_cron("0 0 1 SEPT *")

    def test_tu_accepted(self) -> None:
        _validate_cron("0 9 * * TU")

    def test_th_accepted(self) -> None:
        _validate_cron("0 9 * * TH")

    def test_ju_rejected_ambiguous(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 0 1 JU *")
        assert exc_info.value.status_code == 400

    def test_ma_rejected_ambiguous(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 0 1 MA *")
        assert exc_info.value.status_code == 400

    def test_we_accepted_unambiguous(self) -> None:
        _validate_cron("0 9 * * WE")

    def test_sa_accepted_unambiguous(self) -> None:
        _validate_cron("0 9 * * SA")

    def test_single_letter_dow_rejected(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 9 * * F")
        assert exc_info.value.status_code == 400

    def test_single_letter_month_rejected(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 0 1 M *")
        assert exc_info.value.status_code == 400

    def test_two_letter_month_rejected(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            _validate_cron("0 0 1 JA *")
        assert exc_info.value.status_code == 400
