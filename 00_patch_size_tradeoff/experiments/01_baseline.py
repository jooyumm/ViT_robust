"""01: LaVAN·PatchFool × P8/P16 기본 공격 — 조건 실행(test)과 그림(plot)."""
import main as engine  # 같은 폴더의 공통 엔진
from fig_common import collect_results, plot_results

# 실행 조건 (attack, P, tag)
RUNS = [('lavan', 8, ''), ('patch_fool', 8, ''), ('lavan', 16, ''), ('patch_fool', 16, '')]


def plot(args):
    """공격×P별 ERA/ASR 그림을 그린다."""
    plot_results(collect_results(result_dir=args.result_dir), args.output_dir/'01_baseline.png', args.caption)


if __name__ == '__main__':
    engine.experiment_cli(__doc__, RUNS, plot)
