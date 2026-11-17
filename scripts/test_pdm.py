"""전처리 데이터 계약 검증. 실행: python scripts/test_pdm.py"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdm_lib import add_time_features, clean, load_history  # noqa: E402


class PreprocessingContractTests(unittest.TestCase):
    def assert_time_contract(self, source, snapshot, result):
        """입력을 수정하거나 기존 행을 재배치하지 않고 새 열만 추가해야 한다."""
        self.assertIsNot(source, result)
        pd.testing.assert_frame_equal(source, snapshot)
        pd.testing.assert_index_equal(result.index, snapshot.index)
        pd.testing.assert_frame_equal(result[snapshot.columns], snapshot)

    @staticmethod
    def time_input():
        frame = pd.DataFrame(
            [
                ("A", "2024-12-31", "사후정비", 10.0),
                ("A", "2025-01-01", "긴급정비", 20.0),
                ("A", "2025-03-01", "예방정비", 100.0),
                ("A", "2025-03-31", "사후정비", 200.0),
                ("A", "2025-04-01", "긴급정비", 250.56),
                ("A", "2025-04-02", "사후정비", 300.0),
                ("B", "2025-04-01", "예방정비", 1000.0),
            ],
            columns=[
                "equipment_id",
                "maintenance_date",
                "maintenance_type",
                "cumulative_operating_hours",
            ],
            index=pd.Index([42, 5, 42, 9, 77, 9, 3], name="source_row"),
        )
        frame["maintenance_date"] = pd.to_datetime(frame["maintenance_date"])
        return frame.iloc[[4, 0, 6, 3, 1, 5, 2]].copy()

    def test_clean_values_boundaries_and_input_preservation(self):
        source = pd.DataFrame(
            {
                "equipment_id": ["A", "B", "C"],
                "maintenance_type": ["예방정비", "긴급정비", "예방정비"],
                "downtime_hours": [999.0, 12.0, np.nan],
                "maintenance_cost": [62000.0, 10000.0, 900.0],
                "fault_code": [None, "F01", None],
                "fault_category": [None, "엔진", None],
                "days_since_last_maintenance": [np.nan, 10.0, np.nan],
            },
            index=pd.Index([42, 5, 42], name="source_row"),
        )
        snapshot = source.copy(deep=True)

        result = clean(source)

        self.assertIsNot(source, result)
        pd.testing.assert_frame_equal(source, snapshot)
        pd.testing.assert_index_equal(result.index, snapshot.index)
        expected = snapshot.copy(deep=True)
        expected["downtime_hours"] = [np.nan, 12.0, np.nan]
        expected["maintenance_cost"] = [620.0, 10000.0, 900.0]
        expected["fault_code"] = ["N/A", "F01", "N/A"]
        expected["fault_category"] = ["N/A", "엔진", "N/A"]
        expected["is_first_maintenance"] = [1, 0, 1]
        pd.testing.assert_frame_equal(result[expected.columns], expected, check_dtype=False)

    def test_time_window_current_record_and_equipment_separation(self):
        source = self.time_input()
        snapshot = source.copy(deep=True)

        result = add_time_features(source)

        self.assert_time_contract(source, snapshot, result)
        cases = [
            # 1월 1일은 정확히 90일 전이라 포함, 12월 31일은 제외한다.
            ("A", "2025-04-01", 3, 0, 150.6),
            ("A", "2025-03-01", 2, 59, 0.0),
            # 이번 고장은 포함하되 과거 예방정비가 없으면 결측이다.
            ("A", "2024-12-31", 1, 0, np.nan),
            # A의 고장이 다른 장비 B로 섞이지 않아야 한다.
            ("B", "2025-04-01", 0, np.nan, 0.0),
        ]
        for equipment, date, count, days, hours in cases:
            with self.subTest(equipment=equipment, date=date):
                match = result[
                    result["equipment_id"].eq(equipment)
                    & result["maintenance_date"].eq(pd.Timestamp(date))
                ]
                self.assertEqual(len(match), 1)
                row = match.iloc[0]
                self.assertEqual(row["fail_count_90d"], count)
                if pd.isna(days):
                    self.assertTrue(pd.isna(row["days_since_last_failure"]))
                else:
                    self.assertEqual(row["days_since_last_failure"], days)
                if pd.isna(hours):
                    self.assertTrue(pd.isna(row["hours_since_last_pm"]))
                else:
                    self.assertAlmostEqual(row["hours_since_last_pm"], hours)

    def test_same_day_pm_and_failure_are_both_included(self):
        source = pd.DataFrame(
            {
                "equipment_id": ["A", "A"],
                "maintenance_date": pd.to_datetime(["2025-04-01", "2025-04-01"]),
                "maintenance_type": ["예방정비", "긴급정비"],
                "cumulative_operating_hours": [100.0, 140.0],
            },
            index=pd.Index([8, 8], name="source_row"),
        )
        snapshot = source.copy(deep=True)

        result = add_time_features(source)

        self.assert_time_contract(source, snapshot, result)
        self.assertEqual(result["fail_count_90d"].tolist(), [1, 1])
        self.assertEqual(result["days_since_last_failure"].tolist(), [0, 0])
        self.assertEqual(result["hours_since_last_pm"].tolist(), [0.0, 40.0])

    def test_adding_future_records_does_not_change_past_features(self):
        all_records = self.time_input()
        cutoff = pd.Timestamp("2025-04-01")
        source = all_records[all_records["maintenance_date"].le(cutoff)].copy()
        snapshot = source.copy(deep=True)
        future_failure = all_records[all_records["maintenance_date"].gt(cutoff)].copy()
        future_pm = pd.DataFrame(
            {
                "equipment_id": ["A"],
                "maintenance_date": pd.to_datetime(["2025-04-03"]),
                "maintenance_type": ["예방정비"],
                "cumulative_operating_hours": [350.0],
            },
            index=pd.Index([42], name="source_row"),
        )
        extended = pd.concat([future_pm, source, future_failure])
        extended_snapshot = extended.copy(deep=True)

        baseline = add_time_features(source)
        with_future = add_time_features(extended)

        self.assert_time_contract(source, snapshot, baseline)
        self.assert_time_contract(extended, extended_snapshot, with_future)
        past = with_future[with_future["maintenance_date"].le(cutoff)]
        pd.testing.assert_frame_equal(past, baseline, check_dtype=False)

    def test_real_history_sample_matches_direct_record_checks(self):
        """EQ-0001 표본을 원시 이력에서 자동 검산한 뒤 함수 결과와 대조한다."""
        history = load_history()
        snapshot = history.copy(deep=True)
        date = pd.Timestamp("2025-11-01")
        window_start = date - pd.Timedelta(days=90)
        self.assertEqual(window_start, pd.Timestamp("2025-08-03"))

        past = history[
            history["equipment_id"].eq("EQ-0001")
            & history["maintenance_date"].le(date)
        ]
        failures = past[past["maintenance_type"].isin(["사후정비", "긴급정비"])]
        recent_failures = failures[failures["maintenance_date"].ge(window_start)]
        self.assertEqual(
            recent_failures["maintenance_date"].dt.strftime("%Y-%m-%d").tolist(),
            ["2025-09-04", "2025-09-07", "2025-11-01"],
        )
        days_since_failure = (date - failures["maintenance_date"].max()).days
        self.assertEqual(days_since_failure, 0)

        current = past[past["maintenance_date"].eq(date)]
        self.assertEqual(len(current), 1)
        current_hours = current["cumulative_operating_hours"].iloc[0]
        self.assertAlmostEqual(current_hours, 28031.5)
        last_pm = past[past["maintenance_type"].eq("예방정비")].iloc[-1]
        self.assertEqual(last_pm["maintenance_date"], pd.Timestamp("2025-09-27"))
        self.assertAlmostEqual(last_pm["cumulative_operating_hours"], 27808.1)
        hours_since_pm = current_hours - last_pm["cumulative_operating_hours"]
        self.assertAlmostEqual(hours_since_pm, 223.4)

        result = add_time_features(clean(history))

        pd.testing.assert_frame_equal(history, snapshot)
        match = result[
            result["equipment_id"].eq("EQ-0001")
            & result["maintenance_date"].eq(date)
        ]
        self.assertEqual(len(match), 1)
        row = match.iloc[0]
        self.assertEqual(row["fail_count_90d"], len(recent_failures))
        self.assertEqual(row["days_since_last_failure"], days_since_failure)
        self.assertAlmostEqual(row["hours_since_last_pm"], hours_since_pm)


if __name__ == "__main__":
    unittest.main(verbosity=2)
