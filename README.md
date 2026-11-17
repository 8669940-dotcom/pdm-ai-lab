# pdm_ai_lab — 예측정비 실습 묶음 (AGENTS.md · 스킬로 AI와 함께 분석)

장비 정비 기록으로 '정비 뒤 30일 안 재고장'을 예측하고 이번 달 재점검할 장비를 고른다. 코드는 AI 에이전트가 쓰고, 사람은 규칙(`AGENTS.md`)과 스킬을 만들고 결과를 검증한다. 데이터는 교육용 가상 데이터다.

## 시작
이 프로젝트 폴더에서 PowerShell을 열고 실행한다.
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/check.py
```
VS Code에서 **File ▸ Open Folder** → 이 폴더를 연다. 순서는 실습지(사이트 '예측정비 실습 — AI와 함께')를 본다.

## 실행 순서
```powershell
python scripts/test_pdm.py
python scripts/train.py
python scripts/analyze_results.py
python scripts/check.py
python -m streamlit run app.py
```
앱을 종료한 뒤(터미널에서 Ctrl+C), 점수 계산을 실행한다.
```powershell
python .agents/skills/pdm-risk/scripts/score.py
```
- '이번 달'은 기본 제공 데이터의 **2026년 1월**이다.
- 위험 표시 임계값은 기본 0.16이고, 재점검 정원은 기본 20대다. 임계값을 바꿔도 확률순 선정 정원은 유지된다.
- 과거 백테스트는 **월 정비 기록 20건** 단위이며 장비 중복이 가능하다. 이번 달 목록은 장비별 최근 기록 한 건을 사용한다.
- 학습 산출물은 `artifacts/`에, 비용 비교와 점수·재점검 계획은 `reports/`에 저장한다.
- `reports/verification.md`는 에이전트 자동 검산과 사용자 직접 검토를 구분한다. 진행 검사의 완료 표시만으로 사람의 검토까지 완료된 것은 아니다.

## 발표와 화면 탐색
- [분석결과보고](reports/2026-01_분석결과보고.md): 중복·결측·제외 피처·가중치·임계값·모델 비교·지표 설명과 근거.
- [5분 지휘관 발표 스크립트](reports/2026-01_지휘관발표스크립트.md): 시간표·발표 대사·화면 클릭 순서·예상 질의응답.
- 장비 목록 위에서 여섯 속성과 정렬 방향을 고르면 CSV에도 같은 순서를 적용한다. 표의 열 제목을 눌러 수행한 추가 정렬은 화면에만 적용된다.
- 부대·유형·정비 구분 요약의 이름 또는 건수 셀을 누르면 해당 그룹의 전체·선정·위험 높음 장비를 확인한다. 뒤로가기는 요약을 복원하고 정렬 설정을 유지한다.
- ⑥ 분석 근거는 `reports/analysis_evidence.json`을 읽는다. `python scripts/analyze_results.py`는 기존 모델·카드·원본을 보존하면서 비교 분석을 다시 만든다.
- 고정 설정의 추가 비교에서는 로지스틱 회귀가 검증 AP에서 앞섰다. 현재 앱은 실습 LightGBM을 유지하며, 모든 모델보다 우수하다고 주장하지 않는다.

## 개발 검증
```powershell
python -m pip install -r requirements-dev.txt
python scripts/test_pdm.py
python scripts/test_app.py
ty check app.py app_helpers.py pdm_lib.py scripts/train.py scripts/analyze_results.py
python scripts/check.py
```

## 규칙 · 스킬 파일
- `AGENTS.md` — 규칙의 원본. 여기에만 쓴다. `CLAUDE.md` · `GEMINI.md`는 이 파일을 불러오는 한 줄이다.
- `.agents/skills/` — 스킬. 고친 뒤 `python scripts/sync_skills.py`를 실행하면 `.claude/skills/` · `.github/skills/`에도 복사된다.

## 진행 확인 · 따라잡기
- `python scripts/check.py` — 블록 1 ~ 8 가운데 어디까지 했는지, 결과가 맞는지 본다(아무것도 고치지 않는다).
- `python scripts/catchup.py 5` — 블록 5까지 비어 있는 규칙 · 코드 · 스킬을 기준 답으로 채운다(3 ~ 8).

## Streamlit Community Cloud 배포

- GitHub 저장소: 비공개. 앱은 공개 배포한다.
- 브랜치: `main`, 진입 파일: `app.py`, Python: **3.12**.
- `requirements.txt`는 저장된 모델의 학습 환경과 같은 버전으로 고정했다. Linux의 LightGBM 실행 의존성은 `packages.txt`에 적었다.
- 모델 3개 파일이 있는 `artifacts/`, 기본 CSV가 있는 `data/`, `reports/analysis_evidence.json`을 함께 올린다. 앱 시작 시 모델을 다시 학습하지 않는다.
- `.venv/`, 비밀 설정, 임시 파일과 로컬 복사본은 `.gitignore`로 제외한다. `.streamlit/secrets.toml`을 커밋하지 않는다.
- Cloud의 Advanced settings에서 Python 3.12를 선택한다. 이 앱에는 별도 API 키나 데이터베이스 비밀 설정이 필요하지 않다.
- 배포 방법은 [Streamlit 공식 문서](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)를 따른다. 비공개 저장소 접근을 허용한 계정으로 배포하고 앱 공유 범위는 공개로 설정한다.
