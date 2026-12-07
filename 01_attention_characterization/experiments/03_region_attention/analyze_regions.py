"""clean/PatchFool의 2×2 영역 attention 시각화."""
import argparse
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import RESULT_DIR, classification_context, grid_side, load_data
from src.prepare_data.resolve_paths import REGION_FLOW
from flow_io import open_flows

def tick_positions(n_regions, max_ticks=8):
    """영역 축의 눈금 위치를 반환한다."""
    step = max(1, -(-n_regions // max_ticks))
    return list(range(0, n_regions, step))

def heatmap(flow_clean, flow_attack, attack, path, area, n_regions, context):
    """이미지·헤드 평균 흐름과 공격−clean의 원래 값 차이를 표시한다."""
    import matplotlib.pyplot as plt
    from src.visualization.figs import save_fig
    c = flow_clean.mean((0, 2))
    a = flow_attack.mean((0, 2))
    diff = a - c
    (fig, axes) = plt.subplots(3, 12, figsize=(25, 8.5), layout='constrained')
    vmax = max(c.max(), a.max())
    dmax = max(abs(diff).max(), 1e-08)
    ticks = tick_positions(n_regions)
    tick_labels = [f'Q{i + 1}' for i in ticks] if n_regions <= 4 else [str(i + 1) for i in ticks]
    for (row, (arr, label)) in enumerate([(c, 'Clean'), (a, attack), (diff, 'Raw difference (attack - clean)')]):
        for (l, ax) in enumerate(axes[row]):
            im = ax.imshow(arr[l], cmap='RdBu_r' if row == 2 else 'viridis', vmin=-dmax if row == 2 else 0, vmax=dmax if row == 2 else vmax)
            ax.set_xticks(ticks, tick_labels, fontsize=6)
            ax.set_yticks(ticks, tick_labels, fontsize=6)
            ax.set_title(f'L{l + 1}', fontsize=8)
            if l == 0:
                ax.set_ylabel(label + '\nquery region')
            if row == 2:
                ax.set_xlabel('key region', fontsize=7)
        cb_label = 'Raw probability mass' if row < 2 else 'Difference (separate scale)'
        fig.colorbar(im, ax=axes[row].tolist(), shrink=0.7, label=cb_label)
    fig.suptitle(f'Region attention, averaged over {len(flow_clean)} images (clean vs {attack})', fontsize=13, fontweight='bold')
    from src.visualization.classification import annotate_classification
    annotate_classification(fig,context)
    save_fig(fig, path)

def examples(attack, metrics_a, clean_metrics, area, outcome, folder, n_regions, block, images, per_category=1, context=None):
    """성공/실패/원본 오답 사례의 이미지, incoming 및 CLS 흐름을 표시한다."""
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from src.visualization.figs import save_fig, unnormalize
    from src.visualization.boxes import draw_attack_region
    codes = [(1, 'Attack succeeded'), (0, 'Attack failed'), (-1, 'Clean already wrong')]
    picks = [(int(i), label) for (code, label) in codes for i in np.flatnonzero(outcome == code)[:per_category]]
    if not picks:
        return
    labels = [f'Q{i + 1}' for i in range(n_regions)] if n_regions <= 4 else [str(i + 1) for i in range(n_regions)]
    ticks = tick_positions(n_regions)
    tick_labels = [labels[i] for i in ticks]
    regionpix = block * 16
    side = grid_side(n_regions)
    # 오른쪽 열(CLS line chart) y축을 6개 패널 전부 동일하게 고정하기 위해 먼저 전체 범위를 구한다.
    cls_values = [source['cls'][i].mean(1) for (i, _) in picks for source in (clean_metrics, metrics_a)]
    cls_ymin, cls_ymax = min(v.min() for v in cls_values), max(v.max() for v in cls_values)
    pad = (cls_ymax - cls_ymin) * 0.05 or 1e-3
    cls_ylim = (cls_ymin - pad, cls_ymax + pad)
    (fig, axes) = plt.subplots(2 * len(picks), 3, figsize=(13, 4 * 2 * len(picks)), squeeze=False, layout='constrained')
    for (pair, (i, label)) in enumerate(picks):
        manifest, data = images
        (atk_img, cov) = (data[attack + '__images'][i], data[attack + '__gt_coverage'][i])
        clean_img = data['clean__images'][i]
        for (sub, (image, cov_i, source, name)) in enumerate([(clean_img, None, clean_metrics, 'Clean'), (atk_img, cov, metrics_a, attack)]):
            row = 2 * pair + sub
            ax = axes[row, 0]
            ax.imshow(unnormalize(image, manifest['mean'], manifest['std']))
            for k in range(regionpix, 224, regionpix):
                ax.axhline(k - 0.5, color='white', lw=0.6, alpha=0.7)
                ax.axvline(k - 0.5, color='white', lw=0.6, alpha=0.7)
            if n_regions <= 8:
                # region이 적을 때는 사진만 보고도 몇 번인지 바로 알 수 있게 칸마다 가운데에 번호를 적는다.
                for r in range(n_regions):
                    row_block, col_block = divmod(r, side)
                    cx, cy = col_block * regionpix + regionpix / 2, row_block * regionpix + regionpix / 2
                    ax.text(cx, cy, str(r + 1), color='white', fontsize=11, fontweight='bold',
                            ha='center', va='center',
                            path_effects=[pe.withStroke(linewidth=2, foreground='black')])
            gt_text = ','.join(str(r) for r in (np.flatnonzero(area[i] > 0) + 1).tolist())
            if cov_i is not None:
                draw_attack_region(ax, cov_i, attack)
            title = (f'{label}\n' if sub == 0 else '') + name + ('' if cov_i is None else f', GT region {gt_text}')
            ax.set_title(title, fontsize=15, fontweight='bold')
            ax.axis('off')
            ax = axes[row, 1]
            im = ax.imshow(source['incoming'][i].mean(1).T, aspect='auto', vmin=0, vmax=1, cmap='viridis')
            ax.set(title='Incoming from patch queries', xlabel='Layer', ylabel='Region')
            ax.set_xticks(range(12), range(1, 13))
            ax.set_yticks(ticks, tick_labels, fontsize=6)
            fig.colorbar(im, ax=ax)
            ax = axes[row, 2]
            cls = source['cls'][i].mean(1)
            for q in range(n_regions):
                ax.plot(np.arange(1, 13), cls[:, q], label=labels[q])
            ax.set(title='Separate CLS-query incoming', xlabel='Layer', ylabel='Raw probability mass', ylim=cls_ylim)
            ax.legend(fontsize=7)
    fig.suptitle('How much does each region attend to others? Clean vs Attacked', fontsize=15, fontweight='bold')
    from src.visualization.classification import annotate_classification
    annotate_classification(fig,context)
    save_fig(fig, folder / 'summary_examples.png')

def run_analysis(data, output):
    """2×2 영역의 attention만 시각화한다."""
    output = Path(output)
    if output.exists():
        raise FileExistsError('결과 덮어쓰기 금지: ' + str(output))
    manifest, paired = load_data()
    context = classification_context(paired)
    with open_flows(data) as d:
        np.testing.assert_array_equal(d['sample_index'], paired['sample_index'])
        summaries = {g: dict(incoming=d[g + '__flow'].mean(-2), cls=d[g + '__cls_flow'])
                     for g in ('clean', 'patchfool')}
        folder = output
        heatmap(d['clean__flow'], d['patchfool__flow'], 'patchfool',
                folder / 'layer_flow_heatmaps.png', d['patchfool__attack_area'], 4,context)
        examples('patchfool', summaries['patchfool'], summaries['clean'],
                 d['patchfool__attack_area'], d['patchfool__outcome'], folder, 4, 7, (manifest, paired), context=context)
    print('완료:', output, flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REGION_FLOW)
    parser.add_argument('--output', type=Path, default=RESULT_DIR / HERE.name)
    args = parser.parse_args()
    run_analysis(args.data, args.output)

if __name__ == '__main__':
    main()
