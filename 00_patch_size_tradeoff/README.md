# Patch Size Trade-off — 기초 실험

ViT-B/8과 ViT-B/16의 LaVAN·PatchFool 및 공격 면적·배치·선택 전략을 비교한다.
현재 고정 test2,000장·3seed(42/123/2024)의 30개 조건 기록은 완료 상태다.
기존 조건·공격본·이미지별 예측·평가 수치는 구조 정리에서 변경하지 않았다.

## 결과

- result/figs/00_ca.png
- result/figs/01_baseline.png
- result/figs/02_lavan_fixedloc.png
- result/figs/03_patchfool_areamatch.png
- result/figs/04_patchfool_randsel.png
- result/metrics/: 조건·모델·seed별 최종 JSON30개. 이미지별 예측·설정·출처 포함.
- result/current_run.json: 완료 실행 출처

원시 공격본은 ../data/attacks/topic00_confirmed_test2000/에 있다.
실험 계획·고정 프로토콜·전체 shard 예측은 ../data/experiment_runs/topic00_confirmed_test_20261109/에 보존한다.
고유 source_snapshot.zip은 기존 freeze/test 검증에 필요한 재현 자료다.

## 코드

```
experiments/
├── main.py                    공통 실행 엔진(freeze → validate → test → publish), 지표 계산·결과 JSON 저장, 00_ca 그림
├── fig_common.py              결과 JSON 읽기·공통 그래프 함수
├── 01_baseline.py             LaVAN·PatchFool × P8/P16
├── 02_lavan_fixedloc.py       LaVAN 위치 랜덤 vs 중앙 고정 (fixedloc)
├── 03_patchfool_areamatch.py  P8 4토큰 attention 상위 / 인접 2×2 vs P16 1토큰 (areamatch16, areamatch16contig)
└── 04_patchfool_randsel.py    PatchFool attention vs 랜덤 토큰 선택 (randsel)
```

공격(LaVAN·PatchFool)·모델·데이터·평가는 프로젝트 공통 ../src를 사용한다.
각 실험 파일에 그 실험의 실행 조건(RUNS)과 그림 구성(BARS)이 있다. 02~04의 비교 기준(tag 없음)은 01 결과를 함께 쓴다.

```bash
# 전체: 조건 고정 → 경로 확인 → test shard(0~599) → 결과·그림 게시
python 00_patch_size_tradeoff/experiments/main.py --stage freeze|validate|publish --run-root <run>
python 00_patch_size_tradeoff/experiments/main.py --stage test --run-root <run> --task <0~599>

# 실험별: 그 실험 조건의 shard만 실행 / 저장된 결과로 그림만 다시 그림
python 00_patch_size_tradeoff/experiments/02_lavan_fixedloc.py --stage test --run-root <run> --task <i>
python 00_patch_size_tradeoff/experiments/02_lavan_fixedloc.py     # 기본 --stage plot
python 00_patch_size_tradeoff/experiments/main.py --stage plot     # 00_ca
```

모든 실험 결과는 result/로 저장한다. 검증 이미지·디버깅 결과·버전별 폴더는 별도 요청 없이 생성하지 않는다.
