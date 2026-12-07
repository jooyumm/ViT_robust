# Attention Characterization — 기초 실험

기존500쌍의 clean/PatchFool attention을 사용한 맵·레이어·공간 분석이다.
공격 원본은 ../data/attacks/patchfool_p16_official/, attention 원시 데이터는
../data/attention/p16_patchfool_official/에 보존한다. region_flow/flow.npz도 공용 원시 데이터다.

## 주요 결과와 코드

| 분석 | 코드 | 결과 |
|---|---|---|
| Attention map·공격 성공/실패 | experiments/01_attention_maps/compare_attention.py | result/01_attention_maps/의 layer_comparison.png, patchfool_success.png, patchfool_fail.png |
| Layer profile | experiments/02_layer_profiles/final_peak.py | result/02_layer_profiles/comparison.png, examples.png |
| Region attention | experiments/03_region_attention/analyze_regions.py | result/03_region_attention/의 summary_examples.png, layer_flow_heatmaps.png |

experiments/common.py는 세 실험이 함께 쓰는 데이터 읽기(공통 src loader)·분류 맥락·head 평균·격자 크기 함수다.
03의 extract_region_flow.py는 region 흐름 원시 데이터(flow.npz)를 만들고, flow_io.py는 그것을 읽는다.

result/source.json과 result/01_attention_maps/layer_summary.json은 출처·최종 수치다.
refresh.py는 동일 원시 자료의 주요 결과 게시 실행기다. 새 공격을 생성하지 않는다.

```bash
python 01_attention_characterization/refresh.py --help
```

focused 예시 확대 그림·조건별 단독 profile처럼 전체 비교와 중복되는 산출물은 제거했다.
개별 profile 그림은 --save-extra-figures를 명시한 경우에만 생성한다.
원시 attention·이미지·GT·예측과 전체 비교 결과는 보존하며 새로운 분석·추론은 실행하지 않았다.
모든 결과는 result/에 저장하고 중복 검증·디버깅·버전별 폴더는 기본 생성하지 않는다.
