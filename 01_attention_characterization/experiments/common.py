"""01 실험 공통: 경로 설정, 공통 500장 데이터 읽기, 분류 맥락, head 평균, 정사각 격자 크기."""
import sys
from pathlib import Path
import numpy as np

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC.parent))  # 프로젝트 공통 src
from src.prepare_data.load_pairs import load_paired_dataset
from src.prepare_data.load_cohort import DEFAULT_DATASET
from src.evaluation import classification_metrics

RESULT_DIR = TOPIC / 'result'


def load_data(run=DEFAULT_DATASET):
    """공통 clean/공격 run을 무결성 검증 후 (manifest, data)로 읽는다."""
    return load_paired_dataset(run)


def classification_context(data, attack='patchfool'):
    """그림 하단에 표시할 clean/공격 분류 지표를 계산한다."""
    return classification_metrics(data['label'], data['clean__prediction'], data[attack + '__prediction'])


def head_mean(attention):
    """(표본, 레이어, 헤드, 토큰) attention을 헤드 평균한다."""
    return attention.mean(axis=2)


def grid_side(n_tokens):
    """토큰 수가 정사각 격자인지 확인하고 한 변 길이를 반환한다."""
    side = int(round(np.sqrt(n_tokens)))
    if side * side != n_tokens:
        raise ValueError('정사각 patch 격자가 필요합니다.')
    return side
