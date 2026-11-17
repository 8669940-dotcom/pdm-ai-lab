"""앱의 표시 순서 · 요약 · 상세 필터. 위험 순위와 재점검 선정은 바꾸지 않는다."""
from __future__ import annotations

import pandas as pd

SORT_FIELDS = {
    "확률": "prob",
    "장비": "equipment_id",
    "유형": "equipment_type",
    "부대": "unit_code",
    "최근 정비일": "maintenance_date",
    "정비 구분": "maintenance_type",
}


def sort_equipment(frame, field="확률", direction="내림차순"):
    """동률은 장비 번호 순으로 표시하고 기존 위험 순위 인덱스를 보존한다."""
    column = SORT_FIELDS[field]
    columns = [column] if column == "equipment_id" else [column, "equipment_id"]
    ascending = [direction == "오름차순"] + ([True] if len(columns) == 2 else [])
    return frame.sort_values(columns, ascending=ascending, kind="stable")


def display_equipment(frame):
    """정렬 · 필터 후에도 전체 장비의 위험 순위를 명시한다."""
    view = frame[[
        "재점검", "equipment_id", "equipment_type", "unit_code", "maintenance_date",
        "maintenance_type", "확률(%)", "위험", "reasons",
    ]].rename(columns={
        "equipment_id": "장비", "equipment_type": "유형", "unit_code": "부대",
        "maintenance_date": "최근 정비일", "maintenance_type": "정비 구분",
        "reasons": "위험을 올린 요인",
    }).copy()
    view.insert(0, "위험순위", frame.index)
    view["최근 정비일"] = view["최근 정비일"].dt.strftime("%Y-%m-%d")
    return view


def summarize_equipment(frame, column, label):
    """장비별 최근 기록 한 건에서 전체 · 선정 · 위험 높음 장비를 집계한다."""
    return (
        frame.assign(위험높음=frame["위험"].eq("높음"))
        .groupby(column)
        .agg(정비장비=("equipment_id", "count"), 재점검대상=("재점검", "sum"), 위험높음=("위험높음", "sum"))
        .rename_axis(label)
        .reset_index()
        .sort_values(["재점검대상", label], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )


def filter_equipment(frame, detail):
    """전체에서 선정한 뒤 그룹별 상세를 보며 그룹 안에서 정원을 다시 배정하지 않는다."""
    if not detail:
        return frame
    result = frame[frame[detail["column"]].eq(detail["value"])]
    if detail["scope"] == "selected":
        result = result[result["재점검"]]
    elif detail["scope"] == "high":
        result = result[result["위험"].eq("높음")]
    return result


def excluded_features():
    """평가 행과 예측 입력의 제외를 구분하는 발표용 설명."""
    return pd.DataFrame([
        {"컬럼": "availability_rate", "이유": "그 달 전체 가동률은 정비 직후 알 수 없어 미래 정보 누수에 해당합니다."},
        {"컬럼": "fault_code", "이유": "세부 코드 대신 묶음 범주 fault_category를 사용해 희소한 범주의 복잡도를 줄인 실습 설계입니다. 제외 효과를 독립적으로 입증한 것은 아닙니다."},
        {"컬럼": "equipment_id", "이유": "장비 식별자에 대한 암기를 피하고 장비 상태·이력으로 예측합니다. 새로운 장비로 일반화되는지는 별도 검증이 필요합니다."},
        {"컬럼": "unit_code", "이유": "부대 식별자 의존을 줄이는 설계입니다. 부대별 환경의 실제 효과가 없다는 뜻은 아니며 집계와 설명에는 사용합니다."},
        {"컬럼": "maintenance_date", "이유": "날짜는 시간 분할·이력 계산에 사용하고 원시 피처로 넣지 않습니다."},
        {"컬럼": "failure_within_30days", "이유": "예측할 정답은 학습·평가의 기준으로 사용하며 예측 입력에는 넣지 않습니다."},
    ])
