"""실습 보고용 중복·결측·임계값·비교 모델·기여도 근거를 재현한다.

실행: python scripts/analyze_results.py
기존 artifacts의 모델·카드와 원본 CSV는 변경하지 않는다.
"""
import hashlib
import importlib.metadata
import io
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

from pdm_lib import (  # noqa: E402
    ART, CAT_COLS, FEATURE_KO, FEATURES, HISTORY_CSV, MONTH_CSV, TARGET,
    TIME_COLS, add_time_features, clean, contributions, load_history, make_model,
    monthly_topk,
)
from scripts.train import pick_threshold  # noqa: E402

OUTPUT = ROOT / "reports" / "analysis_evidence.json"
SEED = 42


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quality(path):
    parsed = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["maintenance_date"])
    literal = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    sizes = parsed.groupby("equipment_id").size()
    monthly = parsed.assign(month=parsed["maintenance_date"].dt.to_period("M"))
    monthly_sizes = monthly.groupby(["equipment_id", "month"]).size()
    info = {
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "records": len(parsed),
        "equipment_count": int(parsed["equipment_id"].nunique()),
        "date_min": str(parsed["maintenance_date"].min().date()),
        "date_max": str(parsed["maintenance_date"].max().date()),
        "full_duplicate_rows": int(parsed.duplicated().sum()),
        "equipment_date_duplicate_rows": int(parsed.duplicated(["equipment_id", "maintenance_date"]).sum()),
        "repeated_equipment_rows": int(parsed.duplicated("equipment_id").sum()),
        "repeated_equipment_count": int(np.count_nonzero(np.asarray(sizes) > 1)),
        "equipment_month_duplicate_rows": int(monthly.duplicated(["equipment_id", "month"]).sum()),
        "equipment_month_duplicate_groups": int(np.count_nonzero(np.asarray(monthly_sizes) > 1)),
        "missing_by_column": {c: int(parsed[c].isna().sum()) for c in parsed},
        "raw_blank_by_column": {c: int(literal[c].eq("").sum()) for c in literal},
        "literal_na_by_column": {c: int(literal[c].eq("N/A").sum()) for c in literal},
    }
    return parsed, literal, info


def threshold_stats(y, probability, threshold, cost_miss=300, cost_check=60):
    predicted = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    checks = int(predicted.sum())
    return {
        "cost_miss_manwon": cost_miss,
        "cost_check_manwon": cost_check,
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "recheck_records": checks,
        "total_cost_manwon": int(fn) * cost_miss + checks * cost_check,
    }


def alternative_model(name):
    numeric = [c for c in FEATURES if c not in CAT_COLS]
    category = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "LogisticRegression":
        nums = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
        estimator = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    elif name == "RandomForest":
        nums = SimpleImputer(strategy="median", add_indicator=True)
        estimator = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    elif name == "HistGradientBoosting":
        nums = "passthrough"
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=4,
            min_samples_leaf=60, l2_regularization=5.0,
            early_stopping=False, random_state=SEED,
        )
    else:
        raise ValueError(name)
    return Pipeline([
        ("pre", ColumnTransformer([("category", category, CAT_COLS), ("numeric", nums, numeric)])),
        ("model", estimator),
    ])


def performance(y, probability):
    return {
        "ap": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
    }


def main():
    protected = [HISTORY_CSV, MONTH_CSV, ART / "pdm_model.joblib", ART / "model_card.json", ART / "backtest_2025.csv"]
    before_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in protected}
    history, literal_history, history_quality = quality(HISTORY_CSV)
    month, _, month_quality = quality(MONTH_CSV)
    history = load_history()
    prepared = add_time_features(clean(history))
    date = prepared["maintenance_date"]
    train = prepared[date < "2024-07-01"]
    valid = prepared[(date >= "2024-07-01") & (date < "2025-01-01")]
    test = prepared[(date >= "2025-01-01") & (date < "2026-01-01")].copy()
    before_test = prepared[date < "2025-01-01"]
    print(f"기간: 학습 {len(train)}, 검증 {len(valid)}, 시험 {len(test)}", flush=True)

    model_rows = []
    model_settings = {}
    lgb_evaluation = None
    lgb_valid_probability = None
    lgb_test_probability = None
    for name in ["LightGBM", "LogisticRegression", "RandomForest", "HistGradientBoosting"]:
        factory = make_model if name == "LightGBM" else lambda name=name: alternative_model(name)
        start = perf_counter()
        validation_model = factory().fit(train[FEATURES], train[TARGET])
        valid_probability = validation_model.predict_proba(valid[FEATURES])[:, 1]
        threshold = pick_threshold(valid[TARGET].to_numpy(), valid_probability)
        evaluation_model = factory().fit(before_test[FEATURES], before_test[TARGET])
        test_probability = evaluation_model.predict_proba(test[FEATURES])[:, 1]
        elapsed = perf_counter() - start
        val_metric = performance(valid[TARGET], valid_probability)
        test_metric = performance(test[TARGET], test_probability)
        confusion = threshold_stats(test[TARGET], test_probability, threshold)
        scored = test.assign(prob=test_probability)
        monthly = monthly_topk(scored, "prob", 20)
        hits = int(monthly["hits"].sum())
        picked = int(monthly["picked"].sum())
        row = {
            "model": name, "metric_name": "average_precision",
            "validation_ap": val_metric["ap"], "validation_roc_auc": val_metric["roc_auc"],
            "threshold": threshold, "test_ap": test_metric["ap"],
            "test_roc_auc": test_metric["roc_auc"], "test_brier": test_metric["brier"],
            "top20_hits": hits, "top20_picked": picked,
            "precision_at_monthly_top20": hits / picked,
            "test_precision": confusion["precision"],
            "test_recall": confusion["recall"], "test_specificity": confusion["specificity"],
            "test_tp": confusion["tp"], "test_fp": confusion["fp"],
            "test_fn": confusion["fn"], "test_tn": confusion["tn"],
            "fit_and_predict_seconds": round(elapsed, 4),
        }
        model_rows.append(row)
        params = evaluation_model["model"].get_params(deep=False)
        model_settings[name] = {k: v for k, v in params.items() if isinstance(v, (str, int, float, bool)) or v is None}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if name == "LightGBM":
            lgb_evaluation = evaluation_model
            lgb_valid_probability = valid_probability
            lgb_test_probability = test_probability

    if lgb_evaluation is None or lgb_valid_probability is None or lgb_test_probability is None:
        raise RuntimeError("LightGBM 평가 결과가 없습니다.")
    y_valid = valid[TARGET].to_numpy()
    scenarios = []
    for cost_miss in [300, 600]:
        chosen = pick_threshold(y_valid, lgb_valid_probability, cost_miss=cost_miss)
        scenarios.append(threshold_stats(y_valid, lgb_valid_probability, chosen, cost_miss=cost_miss))
    curve = []
    for threshold in np.round(np.arange(0.05, 0.95, 0.01), 2):
        stats = threshold_stats(y_valid, lgb_valid_probability, threshold)
        curve.append({
            "threshold": float(threshold), "recheck_records": stats["recheck_records"],
            "missed_failures": stats["fn"], "cost_300": stats["total_cost_manwon"],
            "cost_600": stats["fn"] * 600 + stats["recheck_records"] * 60,
        })

    contribution = contributions(lgb_evaluation, test[FEATURES])
    booster = lgb_evaluation["model"].booster_
    split_counts = booster.feature_importance(importance_type="split")
    gains = booster.feature_importance(importance_type="gain")
    transformed_columns = lgb_evaluation["pre"].get_feature_names_out()
    split_by_feature = dict.fromkeys(FEATURES, 0)
    gain_by_feature = dict.fromkeys(FEATURES, 0.0)
    for name, split_count, gain in zip(transformed_columns, split_counts, gains):
        origin = next((c for c in CAT_COLS if name.startswith(c + "_")), name)
        split_by_feature[origin] += int(split_count)
        gain_by_feature[origin] += float(gain)
    global_importance = [
        {"feature": c, "label": FEATURE_KO[c],
         "mean_abs_shap": float(contribution[c].abs().mean()),
         "mean_signed_shap": float(contribution[c].mean()),
         "split_count": split_by_feature[c], "gain": gain_by_feature[c]}
        for c in FEATURES
    ]
    global_importance.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    fraction_positive, mean_probability = calibration_curve(test[TARGET], lgb_test_probability, n_bins=10, strategy="uniform")
    bin_edges = np.linspace(0, 1, 11)
    bin_ids = np.searchsorted(bin_edges[1:-1], lgb_test_probability)
    nonempty_bins = [i for i in range(10) if int((bin_ids == i).sum()) > 0]
    calibration = [
        {"bin_lower": float(bin_edges[i]), "bin_upper": float(bin_edges[i + 1]),
         "records": int((bin_ids == i).sum()), "mean_probability": float(p),
         "observed_failure_fraction": float(y)}
        for p, y, i in zip(mean_probability, fraction_positive, nonempty_bins)
    ]

    both = pd.concat([history.assign(_scope="history"), month.assign(_scope="month")], ignore_index=True)
    both_prepared = add_time_features(clean(both))
    month_latest = both_prepared[both_prepared["_scope"].eq("month")].sort_values("maintenance_date").drop_duplicates("equipment_id", keep="last")
    faults_missing = history["fault_category"].isna()
    first_records = history.groupby("equipment_id", sort=False).head(1)
    typo_rows = history[history["maintenance_cost"].gt(10000)]
    excluded_reasons = [
        {"feature": "availability_rate", "reason": "그 달 전체 가동률로 정비 직후에는 확정되지 않는다. 제공된 2026-01 입력에도 없어 미래 정보 누수를 유발한다.", "status": "입력 피처 제외. 평가 행이나 정답은 삭제하지 않음"},
        {"feature": "fault_code", "reason": "세부 고장 코드 대신 상위 의미 범주 fault_category를 사용한다. 희소 범주를 줄이려는 설계 판단이며 코드 자체가 누수인 것은 아니다.", "status": "입력 피처 제외; 제거 효과의 별도 ablation은 미실시"},
        {"feature": "equipment_id", "reason": "장비 식별자 암기를 줄이고 이력·상태로 예측하기 위한 설계다. 시간 피처 계산과 장비별 최신 기록 선택에는 계속 사용한다.", "status": "입력 피처 제외; 그룹핑과 출력에 사용"},
        {"feature": "unit_code", "reason": "부대별 표본·기록 관행에 대한 지름길 학습을 줄이고 장비 상태 중심으로 설명하기 위한 설계다. 인과적 무관함이 검증됐다는 뜻은 아니다.", "status": "입력 피처 제외; 부대별 요약과 출력에 사용"},
    ]
    preprocessing_rules = [
        {"feature": "downtime_hours", "label": "가동중단 시간", "criterion": "값이 999", "action": "NaN으로 변환하고 행 보존", "reason": "실습 AGENTS.md가 지정한 미입력 코드. 0시간으로 바꾸면 정상 가동으로 오해할 수 있음", "evidence_count": int(history["downtime_hours"].eq(999).sum())},
        {"feature": "maintenance_cost", "label": "정비 비용", "criterion": "10000 초과", "action": "100으로 나눔", "reason": "실습 데이터의 자릿수 입력 오류라는 제공 규칙. 통계적 이상치 탐지로 100배 오류를 증명한 것은 아님", "evidence_count": len(typo_rows)},
        {"feature": "fault_code / fault_category", "label": "고장 코드·유형", "criterion": "원본 CSV의 빈칸", "action": "N/A라는 고장 없음 범주로 표시", "reason": "예방정비에 실제 고장이 없다는 구조적 의미를 보존. 최빈값 고장 유형을 만들어 넣지 않음. 제공 원본의 N/A 문자열은 0건이며 전처리에서 범주를 생성함", "evidence_count": int(faults_missing.sum())},
        {"feature": "days_since_last_maintenance", "label": "직전 정비 뒤 경과일", "criterion": "결측", "action": "NaN 유지 + is_first_maintenance=1", "reason": "첫 정비에는 직전 기록이 없음. 임의의 0일이나 평균으로 바꾸면 의미가 달라짐", "evidence_count": int(history["days_since_last_maintenance"].isna().sum())},
        {"feature": "days_since_last_failure / hours_since_last_pm", "label": "과거 고장·예방정비 이력", "criterion": "해당 종류의 과거 기록 없음", "action": "NaN 유지", "reason": "관측된 이력이 없음을 0일·0시간과 구분. LightGBM이 학습 중 결측 분기를 결정함", "evidence_count": int(prepared[TIME_COLS[1:]].isna().any(axis=1).sum())},
    ]
    for rule in preprocessing_rules:
        rule["evidence_unit"] = "정비 기록"
    preprocessing_rules[-1]["evidence_unit"] = "정비 기록(두 이력 중 하나 이상 미관측)"
    test_year = history[history["maintenance_date"].dt.year.eq(2025)].assign(month=lambda x: x["maintenance_date"].dt.to_period("M"))
    year_sizes = test_year.groupby(["equipment_id", "month"]).size()
    oldest = int(monthly_topk(test, "equipment_age_years", 20)["hits"].sum())
    random_monthly = [round(min(20, len(g)) * float(g[TARGET].mean()), 1) for _, g in test.groupby(test["maintenance_date"].dt.to_period("M"))]
    after_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in protected}
    if after_hashes != before_hashes:
        raise RuntimeError("원본 또는 기존 학습 산출물이 변경됐습니다.")

    evidence = {
        "provenance": {
            "generated_at_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "command": "python scripts/analyze_results.py",
            "script_sha256": sha256(Path(__file__)), "protected_files_sha256": before_hashes,
            "protected_files_unchanged": True, "python": platform.python_version(),
            "versions": {p: importlib.metadata.version(p) for p in ["pandas", "numpy", "scikit-learn", "lightgbm", "streamlit"]},
            "data_period": "2026-01", "data_status": "교육용 가상 데이터",
        },
        "data_quality": {
            "history": history_quality, "month": month_quality,
            "test_2025_equipment_month_duplicate_groups": int(np.count_nonzero(np.asarray(year_sizes) > 1)),
            "test_2025_equipment_month_duplicate_rows": int(test_year.duplicated(["equipment_id", "month"]).sum()),
            "month_latest_records": len(month_latest),
            "month_additional_maintenance_records": len(month) - len(month_latest),
            "note": "장비 ID 반복과 같은 장비의 다른 날 정비는 정상 시계열이다. 완전 중복·장비+날짜 중복과 구분한다. 중복 최신화는 이번 달 장비 선정에 적용하며 원본 행을 삭제하지 않는다.",
        },
        "preprocessing": {
            "rules": preprocessing_rules, "rows_before": len(history), "rows_after": len(prepared),
            "time_feature_missing_history": {c: int(prepared[c].isna().sum()) for c in TIME_COLS},
            "time_feature_missing_month_latest": {c: int(month_latest[c].isna().sum()) for c in TIME_COLS},
            "fault_missing_outside_preventive": int((faults_missing & history["maintenance_type"].ne("예방정비")).sum()),
            "first_record_missing_days": int(first_records["days_since_last_maintenance"].isna().sum()),
            "maximum_cost_before": float(history["maintenance_cost"].max()),
            "maximum_cost_after": float(prepared["maintenance_cost"].max()),
            "cost_typo_examples": [{"equipment_id": r.equipment_id, "date": str(r.maintenance_date.date()), "before": float(r.maintenance_cost), "after": float(r.maintenance_cost / 100)} for r in typo_rows.itertuples()],
            "fault_code_distinct_excluding_na": int(literal_history.loc[~literal_history["fault_code"].isin(["", "N/A"]), "fault_code"].nunique()),
            "fault_category_distinct_excluding_na": int(literal_history.loc[~literal_history["fault_category"].isin(["", "N/A"]), "fault_category"].nunique()),
            "excluded_features": excluded_reasons,
            "numeric_missing_policy": "LightGBM 및 HistGradientBoosting은 숫자 결측을 직접 처리. 비교용 Logistic/RF만 학습 구간에서 적합한 중앙값+결측 지표 사용.",
        },
        "threshold_analysis": {
            "population": "2024-07-01 ~ 2024-12-31 검증 정비 기록",
            "records": len(valid), "positive_records": int(valid[TARGET].sum()),
            "negative_records": int((valid[TARGET] == 0).sum()),
            "rule": "FN × 누락 비용 + (TP+FP) × 재점검 비용을 최소화. 동률이면 낮은 임계값.",
            "cost_assumption": "300만원/60만원과 민감도 시나리오 600만원은 교육용 가정이며 실제 정비 비용 조사로 산정하지 않음.",
            "grid": {"min": 0.05, "max": 0.94, "step": 0.01},
            "scenarios": scenarios, "cost_curve": curve,
            "capacity_note": "임계값 비용 계산은 기준 이상 정비 기록 전부에 대한 검증 기간 계산이다. 월 20대의 정원 제약을 포함한 최적화가 아님.",
        },
        "model_comparison": {
            "metric_name": "average_precision",
            "metric_definition": "PR-AUC라고 표시한 값은 sklearn average_precision_score의 AP이다. 사다리꼴 적분 PR-AUC와 수치가 다를 수 있음.",
            "train_rows": len(train), "validation_rows": len(valid), "test_rows": len(test),
            "evaluation_refit_rows": len(before_test),
            "split": {"threshold_train": "~2024-06-30", "validation": "2024-07-01~2024-12-31", "evaluation_refit": "~2024-12-31", "test": "2025-01-01~2025-12-31"},
            "selection_policy": "추가 모델 비교의 사전 1차 지표는 검증 AP. 시험은 동일 기간 성능의 참고 비교. 기존 배포용 LightGBM을 교체하거나 시험 지표로 튜닝하지 않음.",
            "validation_ap_leader": max(model_rows, key=lambda r: r["validation_ap"])["model"],
            "rows": model_rows, "settings": model_settings,
            "preprocessing": {"LightGBM": "범주형 원-핫, 수치 결측 그대로", "LogisticRegression": "범주형 원-핫; 수치 학습 중앙값 대체+결측 지표+표준화", "RandomForest": "범주형 원-핫; 수치 학습 중앙값 대체+결측 지표", "HistGradientBoosting": "범주형 원-핫; 수치 결측 그대로"},
            "baseline": {"test_positive_rate": float(test[TARGET].mean()), "roc_auc_random": 0.5, "oldest_top20_hits": oldest, "random_top20_expected_hits": round(sum(random_monthly), 1), "constant_training_prevalence_brier": float(brier_score_loss(test[TARGET], np.full(len(test), before_test[TARGET].mean())))},
            "fairness_note": "동일 원본·전처리 의미·FEATURES·시간 분할·seed42·비용 규칙. 알고리즘별 필수 결측 처리와 스케일링만 다름. 하이퍼파라미터 탐색 없음. 한 설정의 비교이므로 알고리즘의 보편적 우열을 입증하지 않음.",
            "speed_note": "fit_and_predict_seconds는 현재 환경에서 두 번 학습과 예측을 한 번 측정한 시간. 반복 벤치마크나 대규모 학습 속도 비교가 아님.",
        },
        "feature_explanation": {
            "evaluation_population": f"2024년 말까지 학습한 LightGBM의 2025년 시험 {len(test)}건",
            "global_importance": global_importance,
            "method": "원-핫 피처의 SHAP 값을 원래 16개 피처로 합친 후 각 피처의 평균 절대 기여도로 정렬.",
            "unit": "log-odds; 확률 % 또는 확률 %p가 아님",
            "weight_method": "수작업 고정 가중치 없음. binary log-loss를 줄이는 트리 분기와 말단 점수를 학습하며 learning_rate=0.03으로 순차 보정. SHAP는 학습 뒤 예측을 설명하는 기여도이지 학습 가중치 자체가 아님.",
            "split_gain_note": "split_count는 분기 사용 횟수, gain은 학습 손실 감소량 합이다. SHAP 평균 절대 기여도와 다른 지표이며 인과적 중요도나 통계적 유의성을 뜻하지 않음.",
            "model_structure": {"boosting_type": "gbdt", "objective": "binary", "one_hot_categories": True, "goss_enabled": False, "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 4, "min_child_samples": 60, "reg_lambda": 5.0, "seed": 42},
            "probability_calibrated": False, "calibration_curve": calibration,
            "brier_note": "Brier 점수는 확률 예측의 제곱 오차로 보정만의 지표가 아니며 판별력과 자료의 불확실성도 반영한다. 보정 상태는 구간별 예측 평균·관측 비율·건수도 함께 살핀다.",
            "risk_note": "높은 확률은 모델의 위험 순위 참고값이다. 확률 보정을 하지 않았으며 실제 관측 재고장률과 일치한다고 보장하지 않음. 요인은 고장 원인이나 정비 효과의 인과 증거가 아님.",
        },
        "limitations": [
            "교육용 가상 데이터의 단일 기간·단일 분할 결과. 실제 부대·다른 장비군으로 일반화 검증하지 않음.",
            "정비일 분할에 30일 정답 관측 지연 완충 구간이 없어 운영 당시 확보 가능한 정답만 사용한 시점 검증은 아님.",
            "과거 월 top20은 정비 기록 단위이고, 2026-01 선정은 장비별 최신 기록 단위.",
            "2026-01 입력에는 정답이 없으므로 이번 달 정확도·재현율을 측정할 수 없음.",
            "비용 비율·전처리 기준·현재 모델 설정은 교육용 설계이며 실증 조사 또는 최적 하이퍼파라미터 탐색의 결과가 아님.",
            "배제 피처의 효과는 별도 ablation으로 검증하지 않음. availability_rate는 시점 누수 방지, 다른 식별자·코드는 설계상 배제.",
        ],
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"저장: {OUTPUT.relative_to(ROOT)}")
    print("중복:", json.dumps({"history": history_quality["full_duplicate_rows"], "month": month_quality["full_duplicate_rows"], "month_additional_records": len(month) - len(month_latest)}, ensure_ascii=False))
    print("임계값:", json.dumps(scenarios, ensure_ascii=False))
    print("SHAP 상위5:", json.dumps(global_importance[:5], ensure_ascii=False))


if __name__ == "__main__":
    main()
