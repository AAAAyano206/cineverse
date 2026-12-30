"""Plot only published measurements. No source imagery or private geometry."""
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt

from roof004 import OUT, audit, load

INK, MUTED, RED, TEAL, BLUE, GOLD = '#142D43', '#50677B', '#B23920', '#007668', '#235CB2', '#936221'


def main():
    rows = load()
    audit(rows)
    fonts = set(font_manager.get_font_names())
    font = next((s for s in ('Hiragino Sans GB', 'PingFang SC', 'Noto Sans CJK SC',
                            'Microsoft YaHei') if s in fonts), None)
    if not font:
        raise SystemExit('需要中文字体，如 Noto Sans CJK SC')
    plt.rcParams.update({'font.family': font, 'font.size': 11, 'text.color': INK,
                         'axes.unicode_minus': False, 'xtick.color': MUTED, 'ytick.color': MUTED})
    fig, (early, slide) = plt.subplots(1, 2, figsize=(13.2, 6.5))
    fig.subplots_adjust(left=.064, right=.964, top=.695, bottom=.219, wspace=.176)
    fig.text(.061, .906, '顶框支撑点已压入路面，形变减轻了穿地', weight='bold', fontsize=21)
    fig.text(.062, .842, 'Union30   /   蓝车 A   /   同一姿态与地平面   /   纵轴为最低净空（mm），负值表示低于路面', color=MUTED)
    for ax, title in ((early, '初次落顶  ·  两种采样时刻'), (slide, '倒扣滑行  ·  同一组 16 点')):
        ax.set_title(title, loc='left', fontsize=13, pad=25, weight='bold')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9)
        ax.grid(axis='y', color='#E2E9EE', linewidth=.85)
        ax.axhline(0, color=INK, lw=1)
        ax.set_axisbelow(True)
        ax.set_xlabel('物理窗序号 P（120 Hz）', labelpad=8, color=MUTED, fontsize=10)
    starts = range(339, 355)
    for key, color, name in (('node', BLUE, '变形节点'), ('scan', TEAL, '扫描表面')):
        early.plot(starts, [float(rows[p][key+'_mm']) for p in starts], color=color, lw=2,
                   marker='o', markersize=4, label=name)
    early.scatter([int(rows[p]['last_step'])/40 for p in range(339, 354)],
                  [float(rows[p]['last_mm']) for p in range(339, 354)], marker='D',
                  zorder=4, edgecolor='white', linewidth=.8, s=48, color=RED, label='窗内最后一步')
    early.annotate('P339 末步  -4.26', (339+39/40, float(rows[339]['last_mm'])), (341.2, 5),
                   fontsize=10, color=RED, arrowprops={'arrowstyle': '-', 'color': RED})
    early.set(xlim=(338.8, 354.2), ylim=(-40, 31), xticks=[339, 342, 345, 348, 351, 354])
    early.legend(ncol=3, loc='upper right', frameon=False, fontsize=9, columnspacing=1.3)
    span = range(340, 480)
    for key, color, name in (('node', BLUE, '完整形变'), ('set', GOLD, '仅永久量'), ('rigid', RED, '去掉形变')):
        slide.plot(span, [float(rows[p][key+'_mm']) for p in span], color=color, lw=2, label=name)
    slide.set(xlim=(339, 480), ylim=(-155, 26), xticks=[340, 370, 400, 430, 460, 479],
              yticks=[-150, -120, -90, -60, -30, 0])
    slide.legend(ncol=3, loc='upper right', frameon=False, fontsize=9, columnspacing=1.3)
    slide.scatter([350], [float(rows[350]['rigid_mm'])], color=RED, s=23)
    slide.text(354, -146, 'P350   -140.56', color=RED, fontsize=10)
    fig.text(.062, .083, '左图菱形按实际求解步定位，比下一帧首早 1/4,800 秒。折线连接帧首测量值，仅用于读图。', fontsize=10)
    fig.text(.062, .036, '右图仅在既有位姿上删去形变分量，未重算动力学。三条曲线在 P340–479 全部低于路面。', fontsize=10, color=MUTED)
    fig.savefig(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT / 'clearance.png', dpi=145, facecolor='white')


if __name__ == '__main__':
    main()
