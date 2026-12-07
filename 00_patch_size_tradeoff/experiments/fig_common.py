"""00 그림 공통 모듈: 최종 결과 JSON 읽기와 그래프 스타일·그리기 함수. 실험별 조건은 각 실험 파일에 둔다."""
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['hatch.linewidth'] = 1.5
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]

METRICS_DIR=str(ROOT/'result/metrics')
FIG_DIR=str(ROOT/'result/figs')
ATK_LABEL={'lavan':'LaVAN','patch_fool':'PatchFool'}
ATK_ORDER=['lavan','patch_fool']


def read_results(folder, tags=None):
    """(attack, patch, tag, seed) -> (JSON 경로, 지표)로 읽는다."""
    if not Path(folder).is_dir() or not any(Path(folder).glob('*.json')):
        raise FileNotFoundError(f'최종 수치 JSON 없음: {folder}. 과거 PNG에서 수치를 복원하거나 빈 그래프를 만들지 않습니다.')
    results={}
    for path in sorted(Path(folder).glob('*.json')):
        record=json.loads(path.read_text())
        if tags is not None and record['tag'] not in tags:continue
        key=(record['attack'],record['patch_size'],record['tag'],record['seed'])
        if key in results:raise ValueError(f'중복 실험 결과: {key}')
        metrics=record['metrics']
        if metrics.get('metric_version')!=2:raise ValueError(f'metric_version 2가 아님: {path}')
        results[key]=(path,metrics)
    return results


def collect_results(result_dir=None, verbose=True, tag=''):
    """tag 조건의 최종 JSON을 공격·P별 seed 지표 목록으로 모은다."""
    data={}
    selected=read_results(result_dir or METRICS_DIR,{tag})
    for (attack,p,_,seed),(_,metrics) in sorted(selected.items()):
        bucket=data.setdefault(attack,{}).setdefault(p,dict(CA=[],ERA=[],ASR=[],seeds=[]))
        for key in ('CA','ERA','ASR'):
            if metrics[key] is not None:
                bucket[key].append(metrics[key])
        bucket['seeds'].append(seed)
    if verbose:
        print(f'최종 JSON {len(selected)}개 사용 (tag={tag!r}, 조건·모델·seed별 최신)')
    return data


# ── 폰트 크기 설정 ──────────────────────────────────────────────
FS_TITLE_MAIN  = 18   # 전체(결합본) 제목
FS_TITLE_SUB   = 16   # 결합본 서브플롯 제목
FS_AXIS_LABEL  = 12   # 축 레이블 ylabel
FS_TICK        = 11   # 축 눈금
FS_BAR_VALUE   = 12   # 막대 위 숫자
FS_LEGEND      = 11   # legend
FS_XTICK       = 14   # x축 레이블
# ─────────────────────────────────────────────────────────────────

ATK_COLOR = {
    'lavan':      '#16A34A',
    'patch_fool': '#E94B3C',
}

P_HATCH = {8: '...', 16: ''}
P_ALPHA = {8: 0.85, 16: 0.9}

SEED_JITTER = 0.028  # 막대 폭 대비 점 좌우 흩뿌림 정도



def format_xlabels(ax):
    """긴 이름 또는 실제로 겹치는 눈금은 45도로 회전한다."""
    ax.figure.canvas.draw()
    labels=[t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
    renderer=ax.figure.canvas.get_renderer()
    boxes=[t.get_window_extent(renderer) for t in labels]
    overlap=any(left.x1+6 > right.x0 for left,right in zip(boxes,boxes[1:]))
    long=any(max(map(len,t.get_text().splitlines())) >= 16 for t in labels)
    if overlap or long:
        for label in labels:
            label.set_rotation(45)
            label.set_ha('right')
            label.set_rotation_mode('anchor')
        return True
    return False


def save_fig(fig, out_path, *, rect=(0,0,.85,.97)):
    """모든 00 그래프에 같은 라벨 배치·여백·저장 규칙을 적용한다."""
    fig.tight_layout(rect=rect)
    for ax in fig.axes:
        format_xlabels(ax)
    fig.tight_layout(rect=rect)
    fig.savefig(out_path,dpi=150,bbox_inches='tight')
    print(f'Saved: {out_path}')
    plt.close(fig)


def mean_std(values):
    """평균과 표준편차를 반환한다."""
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std())


def seed_dot_kw(scale=1.0):
    """seed 점 마커 스타일을 반환한다."""
    return dict(marker='o', s=34 * scale, facecolor='white', edgecolor='#111827',
               linewidth=1.1 * scale, zorder=5)


def scatter_seeds(ax, x_center, values, rng, scale=1.0):
    """막대 위에 개별 시드 값을 점으로 겹쳐 그린다 (n=1이면 생략 — 막대 자체가 그 값)."""
    if len(values) < 2:
        return
    xs = x_center + rng.uniform(-SEED_JITTER, SEED_JITTER, size=len(values))
    ax.scatter(xs, values, **seed_dot_kw(scale))


def shared_y_max(data, attacks, p_values):
    """CA/ERA/ASR 패널이 공유할 y축 상한을 구한다."""
    all_tops = []
    for atk in attacks:
        for p in p_values:
            for metric in ('CA', 'ERA', 'ASR'):
                vals = data.get(atk, {}).get(p, {}).get(metric)
                if vals:
                    all_tops.append(max(vals))
    y_max = (max(all_tops) if all_tops else 100) * 1.18
    return min(y_max, 118)  # 100%를 크게 넘는 표시 여유는 불필요


def draw_ca_panel(ax, data, p_values, ref_atk, y_max, rng):
    """P별 Clean Accuracy 막대를 그린다."""
    for pi, p in enumerate(p_values):
        vals = data[ref_atk].get(p, {}).get('CA', [])
        if not vals:
            continue
        m, s = mean_std(vals)
        ax.bar(pi, m, yerr=s if len(vals) > 1 else None, capsize=5,
              color='#64748B',
              hatch=P_HATCH.get(p, ''),
              alpha=P_ALPHA.get(p, 0.85),
              edgecolor='white', linewidth=1.2,
              error_kw=dict(elinewidth=1.3, ecolor='#1F2937'))
        scatter_seeds(ax, pi, vals, rng)
        ax.text(pi, max(vals + [m + s]) + y_max*0.015, f'{m:.1f}%',
               ha='center', va='bottom',
               fontsize=FS_BAR_VALUE, fontweight='bold', color='#374151')
    ax.set_title('Clean Accuracy (baseline)\n(higher is better)',
                 fontsize=FS_TITLE_SUB, fontweight='bold', pad=12)
    ax.set_xticks(range(len(p_values)))
    ax.set_xticklabels([f'P={p}\n(tokens={(224//p)**2})' for p in p_values], fontsize=FS_XTICK)
    ax.set_ylabel('%', fontsize=FS_AXIS_LABEL)
    ax.set_ylim(0, y_max)
    ax.tick_params(axis='y', labelsize=FS_TICK)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def draw_metric_panel(ax, data, attacks, p_values, metric, title, direction, y_max, rng):
    """공격×P별 지표 막대를 그린다."""
    x   = np.arange(len(attacks))
    w   = 0.75 / len(p_values)
    off = np.linspace(-(len(p_values)-1)/2, (len(p_values)-1)/2, len(p_values)) * w
    # P가 3개 이상이면 "P=" 라벨이 겹치므로 2개일 때만 얹는다
    show_p_label = len(p_values) <= 2

    for pi, p in enumerate(p_values):
        for ai, atk in enumerate(attacks):
            vals = data.get(atk, {}).get(p, {}).get(metric, [])
            if not vals:
                continue
            m, s = mean_std(vals)
            color = ATK_COLOR.get(atk, '#888')
            xpos = x[ai] + off[pi]
            ax.bar(xpos, m,
                  yerr=s if len(vals) > 1 else None, capsize=4,
                  width=w*0.88,
                  color=color,
                  hatch=P_HATCH.get(p, ''),
                  alpha=P_ALPHA.get(p, 0.85),
                  edgecolor='white', linewidth=1.0,
                  error_kw=dict(elinewidth=1.1, ecolor='#1F2937'))
            scatter_seeds(ax, xpos, vals, rng)
            if m > 0:
                label = f'P={p}\n{m:.1f}' if show_p_label else f'{m:.1f}'
                ax.text(xpos, max(vals + [m + s]) + y_max*0.012,
                       label, ha='center', va='bottom',
                       fontsize=FS_BAR_VALUE, fontweight='bold', color=color,
                       linespacing=1.3)
    ax.set_title(f'{title}\n({direction} is better)',
                fontsize=FS_TITLE_SUB, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([ATK_LABEL.get(a, a) for a in attacks], fontsize=FS_XTICK)
    ax.set_ylabel('%', fontsize=FS_AXIS_LABEL)
    ax.set_ylim(0, y_max)
    ax.tick_params(axis='y', labelsize=FS_TICK)
    ax.axhline(100, color='gray', lw=0.8, ls='--', alpha=0.4)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def legend_handles(attacks, p_values, dot_scale=1.0):
    """공격 색·P 무늬·seed 점 범례 항목을 만든다."""
    handles = [mpatches.Patch(color=ATK_COLOR.get(a, '#888'), alpha=0.9,
                label=ATK_LABEL.get(a, a)) for a in attacks]
    handles += [mpatches.Patch(facecolor='#999', hatch=P_HATCH.get(p, ''),
                alpha=P_ALPHA.get(p, 0.85), edgecolor='white',
                label=f'P={p} (tokens={(224//p)**2})') for p in p_values]
    dkw = seed_dot_kw(dot_scale)
    handles += [mlines.Line2D([], [], linestyle='None', label='individual seed',
                marker=dkw['marker'], markersize=7 * dot_scale,
                markerfacecolor=dkw['facecolor'],
                markeredgecolor=dkw['edgecolor'],
                markeredgewidth=dkw['linewidth'])]
    return handles


def plot_results(data, out_path, title_suffix=''):
    """01: 공격×P별 ERA/ASR 두 패널을 한 장에 그린다."""
    attacks  = [a for a in ATK_ORDER if a in data]
    p_values = sorted({p for a in data.values() for p in a.keys()})
    if not attacks or not p_values:
        print("No data"); return

    rng = np.random.default_rng(0)  # 점 흩뿌림용 (실행마다 그림이 안 흔들리게 고정 seed)
    y_max = shared_y_max(data, attacks, p_values)

    fig, (ax_ra, ax_asr) = plt.subplots(1, 2, figsize=(13, 6.5))
    fig.suptitle(f'ViT Adversarial Robustness{title_suffix}',
                fontsize=FS_TITLE_MAIN, fontweight='bold', y=1.02)

    draw_metric_panel(ax_ra,  data, attacks, p_values, 'ERA',  'Empirical Robust Accuracy',     'higher', y_max, rng)
    draw_metric_panel(ax_asr, data, attacks, p_values, 'ASR', 'Untargeted ASR', 'higher (attack strength)',  y_max, rng)

    fig.legend(handles=legend_handles(attacks, p_values),
              loc='upper right', fontsize=FS_LEGEND,
              bbox_to_anchor=(1.0, 1.0), framealpha=0.92, ncol=1)

    save_fig(fig, out_path, rect=[0, 0, 0.85, 0.97])


def plot_ca(data, out_path, title_suffix=''):
    """00: 공격과 무관하게 P에만 의존하는 Clean Accuracy를 단독으로 그린다."""
    attacks  = [a for a in ATK_ORDER if a in data]
    p_values = sorted({p for a in data.values() for p in a.keys()})
    if not attacks or not p_values:
        print("No data"); return

    rng = np.random.default_rng(0)
    y_max = shared_y_max(data, attacks, p_values)
    ref_atk = attacks[0]

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    fig.suptitle(f'Clean Accuracy{title_suffix}',
                fontsize=FS_TITLE_MAIN, fontweight='bold', y=1.0)
    draw_ca_panel(ax, data, p_values, ref_atk, y_max, rng)

    # 나머지 그래프들과 동일한 방식: legend는 그래프 안쪽이 아니라 오른쪽에 전용 여백을
    # 예약해서(tight_layout rect) 그 안에 둔다
    dkw = seed_dot_kw(1.0)
    seed_handle = mlines.Line2D([], [], linestyle='None', label='individual seed',
                                marker=dkw['marker'], markersize=8,
                                markerfacecolor=dkw['facecolor'],
                                markeredgecolor=dkw['edgecolor'],
                                markeredgewidth=dkw['linewidth'])
    fig.legend(handles=[seed_handle], loc='upper right', fontsize=FS_LEGEND,
              bbox_to_anchor=(1.0, 1.0), framealpha=0.92, ncol=1)

    save_fig(fig, out_path, rect=[0, 0, 0.78, 0.95])


def plot_condition_comparison(conditions, out_path, suptitle, result_dir=None):
    """(라벨, 공격, P, tag, hatch, alpha) 조건들을 ERA/ASR 막대로 나란히 비교한다. P8/P16 baseline은 기준선으로 긋는다."""
    color = ATK_COLOR.get(conditions[0][1], '#888')

    tags_needed = sorted({tag for _, _, _, tag, _, _ in conditions})
    sources = {tag: collect_results(result_dir=result_dir,tag=tag, verbose=False) for tag in tags_needed}

    rows = []
    for label, attack, p, tag, hatch, alpha in conditions:
        bucket = sources[tag].get(attack, {}).get(p, {})
        ra  = bucket.get('ERA', [])
        asr = bucket.get('ASR', [])
        if not ra:
            print(f"[경고] 데이터 없음: {label!r} (attack={attack}, P={p}, tag={tag!r})")
            continue
        rows.append((label, ra, asr, hatch, alpha))
        print(f"{label!r}: ERA={ra} ASR={asr}")

    if not rows:
        print("표시할 데이터가 없습니다."); return

    # P=8/P=16 baseline(tag='')이 있으면 그 값을 "비교 기준선"으로 각 패널에 수평선으로 그어서,
    # 나머지 막대들이 그 기준보다 높은지/낮은지 한눈에 보이게 한다.
    # P=8은 점선(막대 hatch가 점무늬인 것과 맞춤), P=16은 대시선(막대가 무지인 것과 맞춤)
    p_refs = {}  # {8: {'ERA':.., 'ASR':..}, 16: {...}}
    for target_p in (8, 16):
        for label, attack, p, tag, _, _ in conditions:
            if p == target_p and tag == '':
                bucket = sources[tag].get(attack, {}).get(p, {})
                if bucket.get('ERA') and bucket.get('ASR'):
                    p_refs[target_p] = {'ERA': mean_std(bucket['ERA'])[0], 'ASR': mean_std(bucket['ASR'])[0]}
                break
    P_REF_LINESTYLE = {8: ':', 16: '--'}

    rng = np.random.default_rng(0)
    fig, (ax_ra, ax_asr) = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle(suptitle, fontsize=FS_TITLE_MAIN, fontweight='bold', y=1.02)

    all_vals = [v for _, ra, asr, _, _ in rows for v in ra + asr]
    y_max = max(all_vals) * 1.25 if all_vals else 100

    def draw(ax, idx, title, direction):
        metric = 'ERA' if idx == 0 else 'ASR'
        for i, (label, ra, asr, hatch, alpha) in enumerate(rows):
            vals = ra if idx == 0 else asr
            if not vals:
                ax.text(i,2,'N/A',ha='center');continue
            m, s = mean_std(vals)
            ax.bar(i, m, yerr=s if len(vals) > 1 else None, capsize=5,
                  color=color, hatch=hatch, alpha=alpha,
                  edgecolor='white', linewidth=1.3,
                  error_kw=dict(elinewidth=1.3, ecolor='#1F2937'))
            scatter_seeds(ax, i, vals, rng, scale=1.3)
            ax.text(i, max(vals + [m + s]) + y_max * 0.02, f'{m:.1f}',
                   ha='center', va='bottom', fontsize=14, fontweight='bold', color=color)
        for ref_p, ref_vals in p_refs.items():
            ax.axhline(ref_vals[metric], color=color, linestyle=P_REF_LINESTYLE[ref_p],
                      linewidth=1.3, alpha=0.55, zorder=1)
        ax.set_title(f'{title}\n({direction} is better)', fontsize=16, fontweight='bold', pad=12)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([r[0] for r in rows], fontsize=13)
        ax.set_ylabel('%', fontsize=13)
        ax.set_ylim(0, y_max)
        ax.tick_params(axis='y', labelsize=12)
        ax.grid(axis='y', alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    draw(ax_ra,  0, 'Empirical Robust Accuracy',    'higher')
    draw(ax_asr, 1, 'Untargeted ASR', 'higher for attacker')

    dkw = seed_dot_kw(1.3)
    seed_handle = mlines.Line2D([], [], linestyle='None', label='individual seed',
                                marker=dkw['marker'], markersize=9,
                                markerfacecolor=dkw['facecolor'],
                                markeredgecolor=dkw['edgecolor'],
                                markeredgewidth=dkw['linewidth'])
    # legend는 오른쪽에 예약한 여백(tight_layout rect)에 둔다
    fig.legend(handles=[seed_handle], loc='upper right', fontsize=FS_LEGEND,
              bbox_to_anchor=(1.0, 1.0), framealpha=0.92, ncol=1)

    save_fig(fig, out_path, rect=[0, 0, 0.85, 0.97])

