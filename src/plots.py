"""Headless regression figures from selected predictions and validation trials."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(folder / f'{name}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def selected_plots(pairs, history, folder):
    """Plot training convergence, affinity predictions and pair differences."""
    # Training and validation convergence.
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(history.epoch, np.sqrt(history.L_reg),
            label='Training sampled RMSE (approx.)')
    ax.plot(history.epoch, history.val_rmse, label='Validation RMSE')
    best_epoch = history.loc[history.val_rmse.where(history.epoch > 0).idxmin(), 'epoch']
    ax.axvline(best_epoch, linestyle='--', color='gray', label='Best checkpoint')
    ax.set(xlabel='Epoch', ylabel='Affinity RMSE (pKi)')
    ax.legend(frameon=False, fontsize=8)
    save(fig, folder, 'convergence')

    # Individual affinity predictions against experimental affinities.
    true = pairs[['y_x', 'y_Px']].to_numpy().ravel()
    pred = pairs[['pred_x', 'pred_Px']].to_numpy().ravel()
    lo = min(true.min(), pred.min())
    hi = max(true.max(), pred.max())

    fig, ax = plt.subplots(figsize=(5, 4.5))
    density = ax.hexbin(true, pred, gridsize=35, mincnt=1, cmap='viridis')
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    ax.set(xlabel='Experimental pKi', ylabel='Predicted pKi',
           xlim=(lo, hi), ylim=(lo, hi), aspect='equal')
    fig.colorbar(density, ax=ax, label='Count')
    save(fig, folder, 'affinity_parity')

    # Signed affinity differences for every evaluated enantiomer pair.
    delta_true = pairs.delta_true
    delta_pred = pairs.delta_pred
    limit = max(abs(delta_true).max(), abs(delta_pred).max(), 0.1)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.scatter(delta_true, delta_pred, s=8, alpha=0.3)
    ax.plot([-limit, limit], [-limit, limit], 'k--', lw=1)
    ax.axhline(0, color='gray', lw=0.5)
    ax.axvline(0, color='gray', lw=0.5)
    ax.set(xlabel='Experimental affinity difference (pKi)',
           ylabel='Predicted affinity difference (pKi)',
           xlim=(-limit, limit), ylim=(-limit, limit))
    save(fig, folder, 'pair_difference_parity')

    # Choose examples at evenly spaced experimental gap ranks, not by model error.
    ordered = pairs.sort_values([
        'abs_delta_true', 'protein_id', 'drug_id_x', 'drug_id_Px'
    ])
    ranks = np.unique(
        np.linspace(0, len(ordered) - 1, min(8, len(ordered))).astype(int)
    )
    examples = ordered.iloc[ranks]
    examples.to_csv(folder / 'pair_examples.csv', index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for position, row in enumerate(examples.itertuples()):
        values = [
            (-0.13, row.y_x, row.y_Px, '#2563eb', 'Experimental'),
            (0.13, row.pred_x, row.pred_Px, '#059669', 'Predicted'),
        ]
        for offset, x, px, color, label in values:
            y = position + offset
            ax.plot([x, px], [y, y], color=color,
                    label=label if position == 0 else None)
            ax.scatter(x, y, color=color, marker='o')
            ax.scatter(px, y, color=color, marker='s')

    labels = [
        f'{row.drug_id_x}/{row.drug_id_Px} · {row.protein_id}'
        for row in examples.itertuples()
    ]
    ax.set_yticks(range(len(examples)), labels, fontsize=8)
    ax.set(xlabel='pKi', ylabel='Drug pair · protein ID')
    ax.legend(frameon=False)
    save(fig, folder, 'paired_affinities')


def summary_plots(summary, folder):
    """Compare test affinity RMSE and concordance across splits."""
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
    metrics = [
        ('test_rmse', 'Test affinity RMSE (pKi)'),
        ('test_ci', 'Concordance index'),
    ]
    for ax, (column, label) in zip(axes, metrics):
        ax.bar(summary.split, summary[column])
        ax.set_ylabel(label)
        ax.tick_params(axis='x', rotation=15)
        for i, value in enumerate(summary[column]):
            ax.text(i, value, f'{value:.3f}', ha='center', va='bottom')
        ax.set_ylim(0, max(summary[column].max() * 1.2, 0.1))
    save(fig, folder, 'selected_test_metrics')
