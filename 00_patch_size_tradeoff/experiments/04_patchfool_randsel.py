"""04: PatchFool 토큰 선택 attention vs 랜덤 — 조건 실행(test)과 그림(plot)."""
import main as engine  # 같은 폴더의 공통 엔진
from fig_common import plot_condition_comparison

# 실행 조건 (attack, P, tag) — attention 선택은 01 결과를 쓴다
RUNS = [('patch_fool', 8, 'randsel'), ('patch_fool', 16, 'randsel')]

# 그림 막대 (라벨, attack, P, tag, hatch, alpha)
BARS = [
    ('P=8\nAttn-select',  'patch_fool', 8,  '',        '...',   0.85),
    ('P=8\nRand-select',  'patch_fool', 8,  'randsel', '\\\\\\', 0.4),
    ('P=16\nAttn-select', 'patch_fool', 16, '',        '',      0.9),
    ('P=16\nRand-select', 'patch_fool', 16, 'randsel', '\\\\\\', 0.4),
]
TITLE = 'PatchFool: Attention-Guided vs. Random Token Selection'


def plot(args):
    """attention/랜덤 선택의 ERA/ASR 비교 그림을 그린다."""
    plot_condition_comparison(BARS, args.output_dir/'04_patchfool_randsel.png', TITLE+args.caption, result_dir=args.result_dir)


if __name__ == '__main__':
    engine.experiment_cli(__doc__, RUNS, plot)
