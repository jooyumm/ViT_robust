"""02: LaVAN 공격 위치 랜덤 vs 중앙 고정 — 조건 실행(test)과 그림(plot)."""
import main as engine  # 같은 폴더의 공통 엔진
from fig_common import plot_condition_comparison

# 실행 조건 (attack, P, tag) — 랜덤 위치는 01 결과를 쓴다
RUNS = [('lavan', 8, 'fixedloc'), ('lavan', 16, 'fixedloc')]

# 그림 막대 (라벨, attack, P, tag, hatch, alpha)
BARS = [
    ('P=8\nRandom loc',  'lavan', 8,  '',        '...', 0.55),
    ('P=8\nFixed loc',   'lavan', 8,  'fixedloc', '...', 0.9),
    ('P=16\nRandom loc', 'lavan', 16, '',        '',    0.7),
    ('P=16\nFixed loc',  'lavan', 16, 'fixedloc', '',    1.0),
]
TITLE = 'LaVAN: Random vs. Fixed (Center) Attack Location'


def plot(args):
    """랜덤/중앙 위치의 ERA/ASR 비교 그림을 그린다."""
    plot_condition_comparison(BARS, args.output_dir/'02_lavan_fixedloc.png', TITLE+args.caption, result_dir=args.result_dir)


if __name__ == '__main__':
    engine.experiment_cli(__doc__, RUNS, plot)
