import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

model = 'hermes_py_050'
df = pd.read_csv(f'/gscratch/stf/gvisan01/hermes_inference/hermes_experiments/megascale_test_set/results/{model}/test_targets-{model}-use_mt_structure=0.csv')
pred_col = 'log_proba_mt__minus__log_proba_wt'

vals = df[pred_col].dropna().values

# vertical line locations
lines = {
    'min': np.min(vals),
    '5th pct': np.percentile(vals, 5),
    '0': 0.0,
    '95th pct': np.percentile(vals, 95),
    'max': np.max(vals),
}
line_colors = {'min': 'black', '5th pct': 'tab:blue', '0': 'tab:red',
               '95th pct': 'tab:blue', 'max': 'black'}

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(vals, bins=100, color='lightgray', edgecolor='gray', density=True)

for label, x in lines.items():
    ax.axvline(x, color=line_colors[label], linestyle='--', linewidth=1.8)
    ax.text(x, ax.get_ylim()[1] * 0.98, f'{label}\n{x:.2f}', rotation=90,
            va='top', ha='right', fontsize=10, color=line_colors[label])

ax.set_xlabel(pred_col)
ax.set_ylabel('density')
ax.set_title(f'{model}: distribution of {pred_col}  (n={len(vals)})')

fig.tight_layout()
out_path = f'pred_col_distribution__{model}.png'
fig.savefig(out_path, dpi=150, bbox_inches='tight')
print(f'saved figure to {os.path.abspath(out_path)}')
print({k: float(v) for k, v in lines.items()})
