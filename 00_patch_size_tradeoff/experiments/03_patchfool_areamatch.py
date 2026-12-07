"""03: PatchFool 면적 통제 — P8 4토큰(attention 상위 / 인접 2×2) vs P16 1토큰. 조건 실행(test)과 그림(plot)."""
import main as engine  # 같은 폴더의 공통 엔진
from fig_common import plot_condition_comparison

# 실행 조건 (attack, P, tag) — P8/P16 1토큰은 01 결과를 쓴다
RUNS = [('patch_fool', 8, 'areamatch16'), ('patch_fool', 8, 'areamatch16contig')]

# 그림 막대 (라벨, attack, P, tag, hatch, alpha) — baseline은 01과 같은 hatch/alpha, 변형은 다른 hatch + 연한 alpha
BARS = [
    ('P=8\n1 token (64 px²)',         'patch_fool', 8,  '',                  '...',   0.85),
    ('P=8\n4 tokens, top attention',  'patch_fool', 8,  'areamatch16',       '\\\\\\', 0.4),
    ('P=8\n4 tokens, contiguous',     'patch_fool', 8,  'areamatch16contig', 'xxx',   0.4),
    ('P=16\n1 token (256 px²)',       'patch_fool', 16, '',                  '',      0.9),
]
TITLE = 'PatchFool: Area match (top-attention/contiguous)'


def plot(args):
    """같은 면적에서 토큰 선택 방식별 ERA/ASR 비교 그림을 그린다."""
    plot_condition_comparison(BARS, args.output_dir/'03_patchfool_areamatch.png', TITLE+args.caption, result_dir=args.result_dir)


if __name__ == '__main__':
    engine.experiment_cli(__doc__, RUNS, plot)
