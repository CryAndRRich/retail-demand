import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def comparison(path, title, before, after, labels=None, ylabel='Records / checks (see labels)', series_names=('Before', 'After')):
    path.parent.mkdir(parents=True, exist_ok=True)
    before, after = np.atleast_1d(before).astype(float), np.atleast_1d(after).astype(float)
    labels = labels or ['Affected records']
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(before))
    for offset, values, name, color in [(-.2, before, series_names[0], '#b35c44'), (.2, after, series_names[1], '#247b93')]:
        bars = ax.bar(x + offset, values, .38, label=name, color=color)
        ax.bar_label(bars, fmt='%.0f', padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=labels, title=title, ylabel=ylabel)
    ax.legend()
    ax.margins(y=.18)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def audit_charts(audit, folder):
    for step, title, values in audit.charts:
        before, after, *labels = values
        comparison(folder / f'{step}.png', f'{step}: {title}', before, after, labels[0] if labels else None)
