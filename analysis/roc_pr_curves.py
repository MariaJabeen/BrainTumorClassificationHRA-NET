"""One-vs-rest ROC and precision-recall curves.

Runs the evaluation notebook's model-loading cells (no XAI) to get the test-set probabilities,
then plots the curves. Usage, from the repository root:

    python analysis/roc_pr_curves.py figshare
    python analysis/roc_pr_curves.py kaggle
"""
import json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1]
os.chdir(os.path.join(REPO, name))
nb = json.load(open('02_evaluation_xai.ipynb'))
g = {}
for c in nb['cells']:
    if c['cell_type'] != 'code' or 'xai' in c.get('metadata', {}).get('tags', []):
        continue
    src = ''.join(c['source']).replace('model.summary()', '')
    src = '\n'.join(l for l in src.split('\n') if not l.strip().startswith(('!', '%')))
    exec(src, g)
    if 'model.predict(' in src:
        break
p, y, cats = g['preds'], g['true_classes'], [c.replace('notumor', 'no tumor') for c in g['categories']]

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, roc_auc_score
from sklearn.preprocessing import label_binarize

Y = label_binarize(y, classes=range(len(cats)))
cols = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e']
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
ins = ax[0].inset_axes([0.35, 0.3, 0.4, 0.4])
res = {}
for k, c in enumerate(cats):
    f, t, _ = roc_curve(Y[:, k], p[:, k]); a = auc(f, t)
    pr, rc, _ = precision_recall_curve(Y[:, k], p[:, k]); ap = average_precision_score(Y[:, k], p[:, k])
    ax[0].plot(f, t, color=cols[k], lw=1.8, label=f'{c} (AUC = {a:.4f})'); ins.plot(f, t, color=cols[k], lw=1.4)
    ax[1].plot(rc, pr, color=cols[k], lw=1.8, label=f'{c} (AP = {ap:.4f})')
    ax[1].axhline(Y[:, k].mean(), color=cols[k], ls=':', lw=0.8)
    res[c] = {'auc': a, 'ap': ap}
res['macro_auc'] = roc_auc_score(Y, p, average='macro'); res['macro_ap'] = average_precision_score(Y, p, average='macro')
ax[0].plot([0, 1], [0, 1], 'k--', lw=0.8)
ax[0].set(xlabel='False positive rate', ylabel='True positive rate', title=f'(a) ROC curves (macro AUC = {res["macro_auc"]:.4f})', xlim=(-0.01, 1), ylim=(0, 1.01))
ax[1].set(xlabel='Recall', ylabel='Precision', title=f'(b) Precision-recall curves (macro AP = {res["macro_ap"]:.4f})', xlim=(0, 1.01), ylim=(0, 1.02))
ax[0].legend(loc='lower right', fontsize=9); ax[1].legend(loc='lower left', fontsize=9)
for a_ in ax: a_.grid(alpha=0.3)
ins.set_xlim(0, 0.15); ins.set_ylim(0.8, 1.0); ins.tick_params(labelsize=7); ins.grid(alpha=0.3)
out = os.path.join(REPO, 'results', 'roc_pr'); os.makedirs(out, exist_ok=True)
fig.tight_layout(); fig.savefig(os.path.join(out, f'roc_pr_{name}.png'), dpi=300)
print(f'accuracy {(p.argmax(1) == y).mean():.4f}'); print(json.dumps(res, indent=1))
