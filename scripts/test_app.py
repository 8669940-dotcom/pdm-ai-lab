"""정비 우선순위 앱의 설정 분리 · 정렬 · 요약 · 상세 복원 검증.

실행: python scripts/test_app.py
먼저 python scripts/train.py로 학습 산출물을 준비한다.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class MaintenanceAppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)
        self.app.run()
        self.assert_app_ready()

    def assert_app_ready(self):
        self.assertFalse(
            self.app.exception,
            "\n".join(str(error.value) for error in self.app.exception),
        )
        self.assertFalse(
            self.app.error,
            "\n".join(str(error.value) for error in self.app.error),
        )

    def displayed_table(self, required_columns):
        matches = []
        for element in self.app.dataframe:
            table = element.value
            if required_columns.issubset(table.columns):
                matches.append(table.copy(deep=True))
        self.assertEqual(
            len(matches), 1, f"표시된 표를 하나로 찾을 수 없음: {sorted(required_columns)}"
        )
        return matches[0]

    def inspection_list(self):
        return self.displayed_table({"장비", "부대", "확률(%)", "위험", "재점검"})

    def unit_summary(self):
        return self.displayed_table({"부대", "정비장비", "재점검대상", "위험높음"})

    def summary(self, label):
        table = self.displayed_table({label, "정비장비", "재점검대상", "위험높음"})
        for column in ["정비장비", "재점검대상", "위험높음"]:
            table[column] = pd.to_numeric(table[column])
        return table

    def assert_metric(self, label, expected):
        matches = [element.value for element in self.app.metric if element.label == label]
        self.assertEqual(matches, [expected])

    def assert_summary_matches(self, listing):
        summary = self.summary("부대")
        self.assertFalse(summary["부대"].duplicated().any())
        self.assertEqual(set(summary["부대"]), set(listing["부대"]))
        self.assertEqual(int(summary["정비장비"].sum()), len(listing))
        self.assertEqual(int(summary["재점검대상"].sum()), int(listing["재점검"].sum()))
        self.assertEqual(
            int(summary["위험높음"].sum()), int(listing["위험"].eq("높음").sum())
        )
        for _, row in summary.iterrows():
            with self.subTest(unit=row["부대"]):
                unit_rows = listing[listing["부대"].eq(row["부대"])]
                self.assertEqual(int(row["정비장비"]), len(unit_rows))
                self.assertEqual(int(row["재점검대상"]), int(unit_rows["재점검"].sum()))
                self.assertEqual(
                    int(row["위험높음"]), int(unit_rows["위험"].eq("높음").sum())
                )
        self.assert_metric("이번 달 정비 장비", f"{len(listing)}대")
        self.assert_metric("재점검 대상", f"{int(listing['재점검'].sum())}대")
        self.assert_metric(
            "위험 높음 (기준 이상)", f"{int(listing['위험'].eq('높음').sum())}대"
        )
        for label in ["유형", "정비 구분"]:
            grouped = self.summary(label)
            self.assertEqual(set(grouped[label]), set(listing[label]))
            for _, row in grouped.iterrows():
                group_rows = listing[listing[label].eq(row[label])]
                self.assertEqual(int(row["정비장비"]), len(group_rows))
                self.assertEqual(int(row["재점검대상"]), int(group_rows["재점검"].sum()))
                self.assertEqual(int(row["위험높음"]), int(group_rows["위험"].eq("높음").sum()))

    def test_default_selection_and_unit_totals(self):
        listing = self.inspection_list()

        self.assertEqual(len(listing), 77)
        self.assertEqual(listing["장비"].nunique(), 77)
        self.assertEqual(int(listing["재점검"].sum()), 20)
        self.assertTrue(listing["확률(%)"].is_monotonic_decreasing)
        self.assertEqual(
            listing.loc[listing["재점검"], "장비"].tolist(),
            listing["장비"].head(20).tolist(),
        )
        self.assert_summary_matches(listing)

    def test_threshold_changes_risk_labels_but_not_selection(self):
        before = self.inspection_list()
        selected_before = before.loc[before["재점검"], "장비"].tolist()

        self.app.slider(key="risk_threshold").set_value(0.95).run()

        self.assert_app_ready()
        after = self.inspection_list()
        self.assertEqual(self.app.slider(key="risk_threshold").value, 0.95)
        self.assertEqual(int(after["재점검"].sum()), 20)
        self.assertEqual(after.loc[after["재점검"], "장비"].tolist(), selected_before)
        pd.testing.assert_frame_equal(
            after.drop(columns="위험"), before.drop(columns="위험")
        )
        self.assertLess(
            int(after["위험"].eq("높음").sum()),
            int(before["위험"].eq("높음").sum()),
        )
        self.assertFalse(
            (after["위험"].eq("높음") & ~before["위험"].eq("높음")).any()
        )
        self.assert_summary_matches(after)

    def test_capacity_changes_selection_but_not_risk_or_ranking(self):
        before = self.inspection_list()

        self.app.slider(key="recheck_capacity").set_value(15).run()

        self.assert_app_ready()
        after = self.inspection_list()
        self.assertEqual(self.app.slider(key="recheck_capacity").value, 15)
        self.assertEqual(int(after["재점검"].sum()), 15)
        self.assertEqual(
            after.loc[after["재점검"], "장비"].tolist(),
            before["장비"].head(15).tolist(),
        )
        pd.testing.assert_frame_equal(
            after.drop(columns="재점검"), before.drop(columns="재점검")
        )
        self.assert_summary_matches(after)

    def test_six_sort_fields_in_both_directions_preserve_selection(self):
        baseline = self.inspection_list()
        selected = set(baseline.loc[baseline["재점검"], "장비"])
        unchanged = baseline.set_index("장비").sort_index()
        fields = {"확률": "확률(%)", "장비": "장비", "유형": "유형", "부대": "부대",
                  "최근 정비일": "최근 정비일", "정비 구분": "정비 구분"}
        for field, column in fields.items():
            for direction in ["오름차순", "내림차순"]:
                with self.subTest(field=field, direction=direction):
                    self.app.selectbox(key="list_sort_by").set_value(field)
                    self.app.segmented_control(key="list_sort_direction").set_value(direction)
                    self.app.run()
                    self.assert_app_ready()
                    listing = self.inspection_list()
                    values = listing[column]
                    self.assertTrue(values.is_monotonic_increasing if direction == "오름차순"
                                    else values.is_monotonic_decreasing)
                    self.assertEqual(set(listing.loc[listing["재점검"], "장비"]), selected)
                    pd.testing.assert_frame_equal(listing.set_index("장비").sort_index(), unchanged)

    def test_group_details_and_back_preserve_sort_and_global_selection(self):
        # ButtonColumn의 실제 셀 클릭은 브라우저에서 검증한다.
        # 이 테스트는 클릭 후 세션 상태에 따른 상세 화면과 뒤로가기 동작을 검증한다.
        self.app.selectbox(key="list_sort_by").set_value("장비")
        self.app.segmented_control(key="list_sort_direction").set_value("오름차순")
        self.app.run()
        baseline = self.inspection_list()
        cases = [("unit_code", "부대"), ("equipment_type", "유형"), ("maintenance_type", "정비 구분")]
        for column, label in cases:
            summary = self.summary(label)
            group = summary[summary["재점검대상"].gt(0)].iloc[0][label]
            for scope in ["all", "selected", "high"]:
                with self.subTest(group_by=label, scope=scope):
                    self.app.session_state["detail_filter"] = {
                        "column": column, "label": label, "value": group, "scope": scope,
                    }
                    self.app.run()
                    self.assert_app_ready()
                    expected = baseline[baseline[label].eq(group)]
                    if scope == "selected":
                        expected = expected[expected["재점검"]]
                    elif scope == "high":
                        expected = expected[expected["위험"].eq("높음")]
                    pd.testing.assert_frame_equal(self.inspection_list(), expected)
                    self.assert_metric("재점검 대상", "20대")
                    self.app.button(key="back_to_summary").click().run()
                    self.assert_app_ready()
                    self.assertEqual(self.app.selectbox(key="list_sort_by").value, "장비")
                    self.assertEqual(self.app.segmented_control(key="list_sort_direction").value, "오름차순")
                    pd.testing.assert_frame_equal(self.inspection_list(), baseline)
                    self.assert_summary_matches(baseline)

    def test_empty_detail_can_return_to_full_list(self):
        summary = self.summary("부대")
        group = summary[summary["재점검대상"].eq(0)].iloc[0]["부대"]
        self.app.session_state["detail_filter"] = {
            "column": "unit_code", "label": "부대", "value": group, "scope": "selected",
        }
        self.app.run()
        self.assert_app_ready()
        self.assertEqual(len(self.inspection_list()), 0)
        self.assertTrue(self.app.info)
        self.app.button(key="back_to_summary").click().run()
        self.assert_app_ready()
        self.assertEqual(len(self.inspection_list()), 77)

    def test_all_analysis_sections_render_without_errors(self):
        widget = self.app.segmented_control(key="analysis_section")
        for option in widget.options:
            with self.subTest(section=option):
                self.app.segmented_control(key="analysis_section").set_value(option).run()
                self.assert_app_ready()


if __name__ == "__main__":
    unittest.main(verbosity=2)
