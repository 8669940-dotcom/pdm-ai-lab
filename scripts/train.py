"""기간을 나눠 학습·평가하고 이번 달 예측용 모델을 저장한다.

실행: python scripts/train.py
"""
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

from pdm_lib import (  # noqa: E402
    ART, CARD_PATH, FEATURES, MODEL_PATH, TARGET, add_time_features, clean,
    load_history, make_card, make_model, monthly_topk,
)

CAPACITY = 20
COST_MISS, COST_CHECK = 300, 60  # 만원, 교육용 가정


def pick_threshold(y, prob, cost_miss=COST_MISS, cost_check=COST_CHECK):
    """검증 기간의 놓친 재고장·추가 점검 비용을 최소화한다."""
    thresholds = np.round(np.arange(0.05, 0.95, 0.01), 2)
    costs = [
        int(((prob < threshold) & (y == 1)).sum()) * cost_miss
        + int((prob >= threshold).sum()) * cost_check
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmin(costs))])


def main():
    df = add_time_features(clean(load_history()))
    date = df["maintenance_date"]
    train = df[date < "2024-07-01"]
    valid = df[(date >= "2024-07-01") & (date < "2025-01-01")]
    test = df[(date >= "2025-01-01") & (date < "2026-01-01")].copy()
    print(f"기간 분할: 학습 {len(train)} / 검증 {len(valid)} / 시험 {len(test)}", flush=True)

    initial = make_model().fit(train[FEATURES], train[TARGET])
    y_valid = valid[TARGET].to_numpy()
    valid_prob = initial.predict_proba(valid[FEATURES])[:, 1]
    threshold = pick_threshold(y_valid, valid_prob)

    comparisons = []
    for cost_miss in (300, 600):
        chosen = pick_threshold(y_valid, valid_prob, cost_miss=cost_miss)
        missed = int(((valid_prob < chosen) & (y_valid == 1)).sum())
        checks = int((valid_prob >= chosen).sum())
        comparisons.append({
            "cost_miss_manwon": cost_miss,
            "cost_check_manwon": COST_CHECK,
            "threshold": chosen,
            "missed_failures": missed,
            "recheck_records": checks,
            "total_cost_manwon": missed * cost_miss + checks * COST_CHECK,
        })

    before_test = df[date < "2025-01-01"]
    evaluation = make_model().fit(before_test[FEATURES], before_test[TARGET])
    test["prob"] = evaluation.predict_proba(test[FEATURES])[:, 1]
    back = monthly_topk(test, "prob", CAPACITY).rename(columns={"hits": "model"})
    back["oldest"] = monthly_topk(test, "equipment_age_years", CAPACITY)["hits"]
    back["random"] = [
        round(min(CAPACITY, len(group)) * group[TARGET].mean(), 1)
        for _, group in test.groupby(test["maintenance_date"].dt.to_period("M"))
    ]

    final = make_model().fit(df[FEATURES], df[TARGET])
    ART.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    back.to_csv(ART / "backtest_2025.csv", index=False, encoding="utf-8-sig")
    card = make_card(df, threshold, test, back, CAPACITY, (COST_MISS, COST_CHECK))
    CARD_PATH.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    report = ROOT / "reports" / "threshold_comparison.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps({
        "validation_period": "2024-07-01 ~ 2024-12-31",
        "prediction_before_comparison": "놓친 재고장 비용이 커지면 임계값이 낮아지거나 같을 것으로 예상한다.",
        "capacity_per_month": CAPACITY,
        "unit": "정비 기록",
        "scenarios": comparisons,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("저장: pdm_model.joblib, model_card.json, backtest_2025.csv")
    print(f"임계값 {threshold} · 2025 PR-AUC {card['test_2025']['pr_auc']} · "
          f"월 {CAPACITY}건 선정 시 연간 적중: 모델 {back['model'].sum()} / "
          f"오래된 순 {back['oldest'].sum()} / 무작위 {back['random'].sum():.1f}건")
    print("검증 비용 비교: " + json.dumps(comparisons, ensure_ascii=False))


if __name__ == "__main__":
    main()
