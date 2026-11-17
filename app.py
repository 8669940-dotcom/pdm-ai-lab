"""정비 우선순위 앱 — 이번 달 정비 기록에서 재점검할 장비를 고른다.

실행 (pdm_ai_lab 폴더, 가상환경 켠 상태):  streamlit run app.py
먼저 블록 5(python scripts/train.py)로 artifacts/ 에 모델을 저장해 둔다.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app_helpers import (SORT_FIELDS, display_equipment, excluded_features, filter_equipment,
                         sort_equipment, summarize_equipment)
from pdm_lib import (ART, FEATURE_KO, FEATURES, MONTH_CSV, contributions, load_history, load_model,
                     score_month)

st.set_page_config(page_title="정비 우선순위", page_icon="🛠️", layout="wide")
st.title("🛠️ 정비 우선순위 — 이번 달 재점검 목록")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_history():
    return load_history()


@st.cache_data
def score(month_csv):
    """이번 달 기록에 확률을 매기고 높은 순으로 정렬한다."""
    model, _ = get_model()
    month = pd.read_csv(month_csv, encoding="utf-8-sig")
    ranked = score_month(model, get_history(), month)
    ranked["확률(%)"] = (ranked["prob"] * 100).round(1)
    ranked = ranked.sort_values("prob", ascending=False).reset_index(drop=True)
    ranked.index = ranked.index + 1
    return ranked


@st.cache_data
def analysis_evidence(path, modified_ns):
    """생성된 분석 근거를 읽으며 파일이 갱신되면 캐시도 갱신한다."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def open_summary_detail(click_key, column, label, groups, scope):
    click = st.session_state.get(click_key)
    if click is not None and 0 <= click["row"] < len(groups):
        st.session_state.detail_filter = {
            "column": column, "label": label, "value": groups[click["row"]], "scope": scope,
        }


def back_to_summary():
    st.session_state.detail_filter = None


def show_summary(frame, column, label, key):
    summary = summarize_equipment(frame, column, label)
    groups = summary[label].tolist()
    config = {}
    for name, scope in [(label, "all"), ("정비장비", "all"), ("재점검대상", "selected"), ("위험높음", "high")]:
        click_key = f"summary_{key}_{scope}_{name}"
        config[name] = st.column_config.ButtonColumn(
            name, type="tertiary", on_click=open_summary_detail,
            args=(click_key, column, label, groups, scope), key=click_key,
            help="셀을 누르면 해당 그룹의 상세 장비 목록으로 이동합니다.",
        )
    # ButtonColumn의 레이블은 문자열이다. 원본 요약의 정수 집계는 그대로 유지한다.
    st.dataframe(summary.astype(str), column_config=config, width="stretch", hide_index=True,
                 key=f"summary_table_{key}", alt=f"{label}별 장비 수와 재점검·위험 높음 장비 수. 셀을 눌러 상세 보기")
    st.caption(f"정비 장비 {int(summary['정비장비'].sum())}대 · "
               f"재점검 대상 {int(summary['재점검대상'].sum())}대 · "
               f"위험 높음 {int(summary['위험높음'].sum())}대")


try:
    model, card = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

with st.sidebar:
    st.header("설정")
    up = st.file_uploader("이번 달 정비 기록 CSV", type=["csv"], key="month_csv")
    cap = st.slider("이번 달 재점검 가능 대수", 5, 40, card["capacity_per_month"], key="recheck_capacity")
    thr = st.slider("위험 표시 기준(확률)", 0.05, 0.95, float(card["threshold"]), 0.01, key="risk_threshold")
    st.caption("재점검 대상은 확률 순위로 선정합니다. 위험 표시 기준은 '높음' 표시만 바꿉니다.")
    st.caption(f"모델: {card['model']} · 학습 {card['trained_on']}")

ranked = score(up if up is not None else MONTH_CSV)
if ranked.empty:
    st.info("정비 기록이 없습니다. 장비 기록이 있는 CSV를 선택해 주세요.")
    st.stop()
ranked["위험"] = ranked["prob"].ge(thr).map({True: "높음", False: "-"})
ranked["재점검"] = ranked.index <= cap
period = ranked["maintenance_date"].dt.strftime("%Y-%m").mode().iloc[0]
st.caption(f"데이터 기준월: {period} · 교육용 가상 데이터 · 기본 제공 자료는 2026년 1월입니다.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "① 재점검 목록", "② 장비별 근거", "③ 만약에", "④ 되돌려 보기(2025)", "⑤ 모델 정보", "⑥ 분석 근거",
])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("이번 달 정비 장비", f"{len(ranked)}대")
    c2.metric("위험 높음 (기준 이상)", f"{int(ranked['prob'].ge(thr).sum())}대")
    c3.metric("재점검 대상", f"{min(cap, len(ranked))}대")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        sort_by = st.selectbox("목록 정렬 기준", list(SORT_FIELDS), key="list_sort_by")
        direction = st.segmented_control("정렬 방향", ["내림차순", "오름차순"], default="내림차순",
                                         selection_mode="single", key="list_sort_direction")
    st.caption("정렬은 보기 순서만 바꿉니다. 재점검 선정은 전체 장비의 확률 순위로 유지됩니다. "
               "CSV에도 같은 순서를 적용하려면 위 정렬 설정을 사용하세요. 표의 열 제목으로 화면 안에서 추가 정렬할 수도 있습니다.")
    detail = st.session_state.get("detail_filter")
    if detail:
        scopes = {"all": "전체 장비", "selected": "재점검 대상", "high": "위험 높음"}
        st.button("뒤로가기 · 요약으로", icon=":material/arrow_back:", key="back_to_summary", on_click=back_to_summary)
        st.subheader(f"{detail['label']} {detail['value']} · {scopes[detail['scope']]} 상세")
    else:
        st.subheader("전체 장비 목록")
    listed = sort_equipment(filter_equipment(ranked, detail), sort_by, direction or "내림차순")
    show = display_equipment(listed)
    st.caption(f"현재 표시 {len(show)}대 · 이 중 전체 순위에서 선정된 재점검 대상 {int(show['재점검'].sum())}대")
    if show.empty:
        st.info("현재 조건에 해당하는 장비가 없습니다. 뒤로가기를 누르면 요약으로 돌아갑니다.")
    st.dataframe(show, width="stretch", height=480, hide_index=True,
                 column_config={"확률(%)": st.column_config.NumberColumn(format="%.1f%%")},
                 key="equipment_list", alt="현재 조건과 정렬을 적용한 장비 목록. 위험순위는 전체 장비 기준")
    st.download_button("재점검 목록 받기 (CSV)", show[show["재점검"]].to_csv(index=False).encode("utf-8-sig"),
                       file_name="재점검_목록.csv", mime="text/csv")

    if not detail:
        st.divider()
        st.markdown("**요약표의 이름 또는 건수 셀을 누르면 해당 장비의 상세 목록으로 이동합니다.**")
        st.caption("정비장비는 해당 그룹 전체, 재점검대상은 이미 선정된 장비, 위험높음은 임계값 이상 장비를 보여줍니다.")
        for column, label, key in [("unit_code", "부대", "unit"), ("equipment_type", "유형", "type"),
                                    ("maintenance_type", "정비 구분", "maintenance")]:
            st.subheader(f"{label}별 요약")
            show_summary(ranked, column, label, key)

with tab2:
    eid = st.selectbox("장비", ranked["equipment_id"], format_func=lambda e: f"{e} · "
                       f"{ranked.loc[ranked['equipment_id'] == e, '확률(%)'].iloc[0]}%")
    row = ranked[ranked["equipment_id"] == eid]
    c = contributions(model, row[FEATURES]).iloc[0].sort_values()
    bar = pd.DataFrame({"요인": [FEATURE_KO.get(f, f) for f in c.index], "기여도": c.to_numpy()})
    st.write(f"**{eid}** 재고장 확률 **{row['확률(%)'].iloc[0]}%** — 오른쪽(+)은 위험을 올린 요인, 왼쪽(−)은 낮춘 요인")
    st.bar_chart(bar, x="요인", y="기여도", horizontal=True, sort=False)
    st.caption("기여도는 SHAP 값이며 단위는 로그 오즈입니다. 백분율 가중치나 실제 고장 원인을 뜻하지 않습니다. "
               "기준 점수와 모든 요인의 기여도를 합친 뒤 확률로 변환합니다.")
    vals = row[FEATURES].iloc[0].astype(str)
    st.dataframe(pd.DataFrame({"항목": [FEATURE_KO.get(f, f) for f in FEATURES], "값": vals.to_numpy()}),
                 width="stretch", hide_index=True)

with tab3:
    eid3 = st.selectbox("장비 ", ranked["equipment_id"], key="whatif")
    base = ranked[ranked["equipment_id"] == eid3][FEATURES].copy()
    a, b, c_, d = st.columns(4)
    new = base.copy()
    new["fail_count_90d"] = a.number_input("최근 90일 고장 수", 0, 20, int(base["fail_count_90d"].iloc[0]))
    hpm = base["hours_since_last_pm"].iloc[0]
    new["hours_since_last_pm"] = b.number_input("예방정비 뒤 가동시간", 0.0, 5000.0,
                                                0.0 if pd.isna(hpm) else float(hpm), 50.0)
    new["maintenance_success"] = c_.selectbox("정비 성공 여부", [1, 0], index=[1, 0].index(int(base["maintenance_success"].iloc[0])))
    new["equipment_age_years"] = d.number_input("경과연수", 0.0, 40.0, float(base["equipment_age_years"].iloc[0]), 0.5)
    p0, p1 = model.predict_proba(base)[0, 1], model.predict_proba(new)[0, 1]
    st.metric("재고장 확률", f"{p1 * 100:.1f}%", f"{(p1 - p0) * 100:+.1f}%p (지금 {p0 * 100:.1f}%)")
    st.caption("입력값을 바꿨을 때 모델 예측이 어떻게 달라지는지 비교합니다. 실제 정비 효과나 인과관계를 입증하는 결과는 아닙니다.")

with tab4:
    back = pd.read_csv(ART / "backtest_2025.csv", encoding="utf-8-sig")
    tot = back[["model", "oldest", "random"]].sum()
    st.write(f"2025년 매달 정비 기록 {card['capacity_per_month']}건씩 골랐을 때 연간 재고장 적중 수 — "
             f"모델 **{tot['model']:.0f}건**, 오래된 순 {tot['oldest']:.0f}건, 무작위(기대값) {tot['random']:.1f}건")
    st.caption("과거 평가는 정비 기록 단위이며 같은 장비가 여러 번 포함될 수 있습니다. 이번 달 재점검 목록은 장비별 최근 기록 한 건을 사용합니다.")
    st.line_chart(back.rename(columns={"model": "모델", "oldest": "오래된 순", "random": "무작위"}),
                  x="month", y=["모델", "오래된 순", "무작위"])
    st.dataframe(back, width="stretch", hide_index=True)

with tab5:
    t = card["test_2025"]
    m1, m2, m3 = st.columns(3)
    m1.metric("2025 PR-AUC(AP)", t["pr_auc"], f"재고장 비율 {t['base_rate']}")
    m2.metric("2025 ROC-AUC", t["roc_auc"])
    m3.metric("학습 시 선택한 기본 기준", card["threshold"])
    st.write("**예측 대상**:", card["target"])
    st.write("**임계값 정한 방법**:", card["threshold_rule"])
    st.write("**모델 입력에서 제외한 컬럼**")
    st.caption("평가할 행을 삭제한 것이 아닙니다. 정답과 예측을 비교할 때는 그대로 두고 예측 입력에서 제외합니다.")
    st.table(excluded_features(), alt="평가 행을 유지하면서 모델 입력에서 제외한 컬럼과 이유")
    st.write("**한계**")
    for lim in card["limits"]:
        st.write("- " + lim)
    st.caption("기존 날짜 분할에는 정답의 30일 관측 지연을 반영한 완충 구간이 없습니다. 교육용 오프라인 평가이며 실제 운용 당시의 검증을 대체하지 않습니다.")

with tab6:
    st.subheader("발표와 질의응답을 위한 분석 근거")
    st.caption("기본 제공 원본과 2025년 평가 자료의 근거입니다. 업로드한 다른 CSV의 실측 성능을 뜻하지 않습니다.")
    section = st.segmented_control("분석 근거 항목", ["데이터 품질", "임계값", "제외 피처", "요인·가중치", "모델 비교", "지표 해설"],
                                   default="데이터 품질", key="analysis_section")
    evidence_path = Path(__file__).resolve().parent / "reports" / "analysis_evidence.json"
    evidence = analysis_evidence(str(evidence_path), evidence_path.stat().st_mtime_ns) if evidence_path.exists() else {}
    if section == "데이터 품질":
        st.markdown("**완전중복과 반복 이력을 구분합니다.** 같은 장비의 날짜가 다른 정비 기록은 정상적인 시계열 이력입니다. "
                    "이번 달 목록은 장비마다 가장 최근 기록 한 건을 사용합니다.")
        quality = evidence.get("data_quality", {})
        quality_rows = []
        for key, label in [("history", "과거 기록(2023~2025)"), ("month", "제공된 이번 달(2026-01)")]:
            item = quality.get(key)
            if item:
                quality_rows.append({"자료": label, "정비 기록(건)": item["records"], "장비(대)": item["equipment_count"],
                                     "완전중복(건)": item["full_duplicate_rows"],
                                     "장비·정비일 중복(건)": item["equipment_date_duplicate_rows"]})
        if quality_rows:
            st.dataframe(pd.DataFrame(quality_rows), hide_index=True, alt="과거 및 이번 달 데이터의 중복 점검 결과")
        preprocessing = evidence.get("preprocessing", {})
        rules = preprocessing.get("rules", [])
        if rules:
            rule_frame = pd.DataFrame(rules)
            columns = [name for name in ["label", "criterion", "action", "reason", "evidence_count", "evidence_unit"] if name in rule_frame]
            st.dataframe(rule_frame[columns].rename(columns={"label": "항목", "criterion": "판정 기준", "action": "처리",
                         "reason": "이유", "evidence_count": "근거 수", "evidence_unit": "집계 단위"}), hide_index=True, alt="결측과 이상치의 처리 기준 및 이유")
        st.caption("999·비용 자릿수·예방정비와 첫 정비의 결측 의미는 교육용 데이터의 업무 규칙입니다. "
                   "통계적으로 자동 발견한 보편적 기준이 아니며 실제 자료에는 입력 지침과 담당자 확인이 필요합니다.")
    elif section == "임계값":
        st.markdown("검증 기간(2024년 하반기)에서 **놓친 재고장 수 × 300만원 + 기준 이상 건수 × 60만원**을 최소화했습니다. "
                    "0.05~0.94를 0.01 간격으로 비교했고, 동률이면 낮은 기준을 택했습니다. 비용은 교육용 가정입니다.")
        scenarios = evidence.get("threshold_analysis", {}).get("scenarios", [])
        if scenarios:
            scenario_frame = pd.DataFrame(scenarios)
            columns = [name for name in ["cost_miss_manwon", "cost_check_manwon", "threshold", "tp", "fp", "fn", "tn", "precision", "recall"] if name in scenario_frame]
            st.dataframe(scenario_frame[columns].rename(columns={"cost_miss_manwon": "누락 비용(만원)", "cost_check_manwon": "점검 비용(만원)",
                         "threshold": "선택 임계값", "tp": "적중", "fp": "불필요 경보", "fn": "놓친 고장", "tn": "정상 비경보",
                         "precision": "정밀도", "recall": "재현율"}), hide_index=True, alt="검증 기간의 비용 가정에 따른 임계값과 혼동행렬")
        st.info("임계값은 위험 표시를, 재점검 정원은 선정 대수를 정합니다. 두 설정을 독립적으로 바꾸며 지휘 판단을 지원합니다.")
    elif section == "제외 피처":
        st.markdown("**입력 피처를 제외한 것이며 평가 자료의 행을 삭제한 것이 아닙니다.** 모든 시험 기록의 실제 정답과 예측을 비교합니다.")
        st.table(excluded_features(), alt="모델 입력에서 제외한 컬럼과 그 이유")
    elif section == "요인·가중치":
        st.markdown("입력은 장비 상태·정비 결과·과거 이력의 16개 피처입니다. 사람이 요인별 고정 가중치를 지정하지 않습니다. "
                    "LightGBM이 학습 데이터에서 분기 조건과 잎의 점수를 학습하고, 학습률 0.03으로 여러 트리의 점수를 합칩니다.")
        st.markdown("**SHAP은 학습 후의 설명값**입니다. 장비별 양수는 위험을 올린 방향, 음수는 낮춘 방향이며 로그 오즈 단위입니다. "
                    "절댓값 평균은 평가 기간에서 영향 크기를 요약한 값으로, 확률의 퍼센트 가중치나 인과효과가 아닙니다.")
        st.info("이 앱의 위험도는 재고장 발생 가능성의 순위입니다. 임무 중요도와 피해 규모에 별도 가중치를 둔 종합 작전 위험 평가는 아닙니다.")
        importance = evidence.get("feature_explanation", {}).get("global_importance", [])
        if importance:
            importance_frame = pd.DataFrame(importance).sort_values("mean_abs_shap", ascending=False)
            st.dataframe(importance_frame[["label", "mean_abs_shap"]].rename(columns={"label": "요인", "mean_abs_shap": "평균 절대 SHAP(로그 오즈)"}),
                         hide_index=True, alt="2025년 평가용 모델의 요인별 평균 절대 SHAP")
        st.caption("② 장비별 근거는 최종 저장 모델의 이번 달 장비 설명이고, 위 전체 요약은 2025년 평가용 모델의 설명입니다.")
    elif section == "모델 비교":
        st.markdown("LightGBM은 표 형태 자료의 비선형 관계와 요인 간 상호작용을 학습하고 수치 결측을 처리할 수 있습니다. "
                    "이 실습은 범주를 원-핫 인코딩하며 기본 GBDT를 사용합니다. 원시 범주형 직접 처리나 GOSS를 적용했다고 해석하지 않습니다.")
        comparisons = evidence.get("model_comparison", {}).get("rows", [])
        if comparisons:
            best_validation = max(comparisons, key=lambda item: item["validation_ap"])
            st.info(f"동일 조건의 추가 비교에서 검증 AP가 가장 높은 모델은 {best_validation['model']}입니다. "
                    "현재 앱은 실습의 LightGBM 모델을 유지합니다. LightGBM이 다른 모델보다 항상 우수하다는 결론은 내리지 않습니다.")
            comparison_frame = pd.DataFrame(comparisons)
            columns = [name for name in ["model", "validation_ap", "threshold", "test_ap", "test_roc_auc", "top20_hits"] if name in comparison_frame]
            st.dataframe(comparison_frame[columns].rename(columns={"model": "모델", "validation_ap": "검증 AP", "threshold": "검증 임계값",
                         "test_ap": "2025 AP", "test_roc_auc": "2025 ROC-AUC", "top20_hits": "월 20건 선정·연간 적중(건)"}),
                         hide_index=True, alt="같은 시간 분할과 피처로 비교한 후보 모델 결과")
        st.caption("모델의 장점은 동일 조건의 비교로 판단합니다. 모든 모델을 충분히 튜닝한 최적 성능 비교나 LightGBM의 보편적 우월성을 뜻하지 않습니다.")
    else:
        st.markdown("**정밀도(Precision)**는 위험하다고 표시한 기록 중 실제 재고장 비율이고, **재현율(Recall)**은 실제 재고장 중 발견한 비율입니다.")
        st.markdown("**PR-AUC(AP)**는 임계값을 움직일 때 정밀도와 재현율의 관계를 요약합니다. 이 앱은 average_precision_score로 계산한 AP를 사용합니다. "
                    "관심 대상인 재고장이 비고장보다 적은 자료에서, 고장을 놓치지 않으면서 경보의 적중도를 유지하는 목적에 맞아 주 지표로 사용합니다. 0.660은 정확도 66%라는 뜻이 아닙니다.")
        st.markdown("**ROC-AUC**는 실제 고장 기록을 정상 기록보다 높은 점수로 배치하는 구분 능력을 요약합니다. 무작위 수준은 0.5이며, "
                    f"현재 {card['test_2025']['roc_auc']}도 특정 임계값의 정확도를 뜻하지 않습니다. 고장 비율이 낮으면 PR 지표와 월 정원 내 적중 수를 함께 봐야 합니다.")
        st.markdown("AUC는 위험 순위를 평가하며 예측 확률의 보정을 입증하지 않습니다. 실제 운용에는 확률 보정·시간/부대별 검증과 담당자의 판단이 필요합니다.")
    if not evidence:
        st.info("정량 근거 파일이 아직 없습니다. python scripts/analyze_results.py 실행 후 화면을 다시 확인하세요.")
