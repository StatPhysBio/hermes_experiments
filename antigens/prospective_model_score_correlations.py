
'''
Cross-model score comparison on the RSV-F + DENV-E *prospective* Rosetta set.

The mutations are exactly those scored with Rosetta in the prospective analysis
(hermes_amortized_suggestions/rosetta_analysis/prospective_analysis/), i.e. the
HERMES-amortized suggested mutations scored on the pre- and post-fusion structures of
RSV-F (4jhw_trimer, 3rrr) and DENV-E (1OAN, 1ok8).

For each such mutation we collect four scores (all oriented "higher = better"):
  - HERMES-amortized : logit_mt - logit_wt   (hermes_py_050_ft_casp12_perc0p5_relaxed_pred)
  - HERMES-fixed     : logit_mt - logit_wt   (hermes_py_050)
  - ProteinMPNN      : log_p_mt__minus__log_p_wt   (proteinmpnn_v_48_030)
  - Rosetta          : -(top13_avg)  where top13_avg = mean of the 13 smallest (best) REU
                       replicates (Rosetta is lower-is-better, so we negate).

Outputs (in this directory):
  - prospective_model_scores.csv        : the merged per-mutation score table
  - prospective_model_spearman.csv      : Spearman rho per pair, per antigen and global
  - prospective_model_scatter.{png,pdf} : scatterplots for every pair, colored by antigen
'''

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from itertools import combinations

RA = 'hermes_amortized_suggestions/rosetta_analysis/prospective_analysis'

# prospective PRE-FUSION structure -> canonical pdb (as used in results_all_sites) and antigen
STRUCTURES = [
    ('4jhw', '4jhw_trimer', 'rsv_f'),
    ('1oan', '1OAN',        'denv_e'),
]

AMORTIZED = 'hermes_py_050_ft_casp12_perc0p5_relaxed_pred'
FIXED = 'hermes_py_050'
PROTEINMPNN = 'proteinmpnn_v_48_030'

TOP_K = 13  # top13_avg = mean of the 13 smallest (best) REU replicates

MODELS = ['rosetta', 'hermes_amortized', 'hermes_fixed', 'proteinmpnn']
MODEL_LABEL = {
    'rosetta': 'Rosetta\n' + r'$-\Delta REU$',
    'hermes_amortized': r'HERMES-$\mathit{amortized}$' + '\n' + r'$\Delta \log p$',
    'hermes_fixed': r'HERMES-$\mathit{fixed}$' + '\n' + r'$\Delta \log p$',
    'proteinmpnn': 'ProteinMPNN\n' + r'$\Delta \log p$',
}
ANTIGEN_COLOR = {'rsv_f': 'tab:blue', 'denv_e': 'tab:orange'}
ANTIGEN_PRETTY = {'rsv_f': 'RSV-F', 'denv_e': 'DENV-E'}


def rosetta_prospective_table():
    '''One row per prospective mutation with the WT-relative Rosetta score.

    Rosetta score = -(top13_avg(mutant) - top13_avg(WT)), i.e. mutant-minus-WT ddG,
    negated so that higher = more stabilizing (REU is lower-is-better). The WT reference
    is the single wild-type-sequence relaxation present in each structure's prospective set.
    '''
    rows = []
    for tag, pdb, antigen in STRUCTURES:
        d = pd.read_csv(f'{RA}/{tag}_raw_data_50_replicates.csv')
        top13 = d.groupby('base_name')['Rosetta_REU'].apply(lambda x: x.nsmallest(TOP_K).mean())

        parsed = {bn: re.match(r'^(.*)_([A-Z])(\d+)([A-Z])$', bn) for bn in top13.index}
        wt_refs = [top13[bn] for bn, m in parsed.items() if m.group(2) == m.group(4)]
        assert len(wt_refs) == 1, f'expected exactly one WT reference for {pdb}, found {len(wt_refs)}'
        wt_ref = wt_refs[0]

        for bn, score in top13.items():
            m = parsed[bn]
            wt, resnum, mt = m.group(2), int(m.group(3)), m.group(4)
            if wt == mt:
                continue
            rows.append((antigen, pdb, wt, resnum, mt, f'{wt}{resnum}{mt}', -(score - wt_ref)))
    return pd.DataFrame(rows, columns=['antigen', 'pdb', 'wt', 'resnum', 'mt', 'mutation', 'rosetta'])


def hermes_delta_lookup(model):
    '''(pdb, resnum, wt, mt) -> mean over chains of (logit_mt - logit_wt).'''
    lut = {}
    for ag in ['rsv_f', 'denv_e']:
        df = pd.read_csv(f'{ag}/results_all_sites/{model}.csv')
        logit_cols = [c for c in df.columns if c.startswith('logit_')]
        # average logits across symmetric chains for each (pdb, resnum, resname)
        g = df.groupby(['pdb', 'resnum', 'resname'])[logit_cols].mean()
        lut[ag] = g
    return lut


def add_hermes(table, model, colname):
    lut = hermes_delta_lookup(model)
    vals = []
    for _, r in table.iterrows():
        g = lut[r['antigen']]
        key = (r['pdb'], r['resnum'], r['wt'])
        if key in g.index:
            row = g.loc[key]
            vals.append(row[f'logit_{r["mt"]}'] - row[f'logit_{r["wt"]}'])
        else:
            vals.append(np.nan)
    table[colname] = vals


def add_proteinmpnn(table):
    lut = {}
    for ag in ['rsv_f', 'denv_e']:
        pm = pd.read_csv(f'{ag}/results_all_sites/{PROTEINMPNN}.csv')
        lut[ag] = pm.groupby(['pdb', 'mutation'])['log_p_mt__minus__log_p_wt'].mean()
    vals = []
    for _, r in table.iterrows():
        s = lut[r['antigen']]
        key = (r['pdb'], r['mutation'])
        vals.append(s[key] if key in s.index else np.nan)
    table['proteinmpnn'] = vals


def spearman_table(table):
    recs = []
    for a, b in combinations(MODELS, 2):
        rec = {'model_x': a, 'model_y': b}
        for grp, sub in [('rsv_f', table[table['antigen'] == 'rsv_f']),
                         ('denv_e', table[table['antigen'] == 'denv_e']),
                         ('global', table)]:
            s = sub[[a, b]].dropna()
            if len(s) >= 3:
                rho, p = spearmanr(s[a], s[b])
                rec[f'rho_{grp}'] = rho
                rec[f'p_{grp}'] = p
                rec[f'n_{grp}'] = len(s)
            else:
                rec[f'rho_{grp}'] = np.nan; rec[f'p_{grp}'] = np.nan; rec[f'n_{grp}'] = len(s)
        recs.append(rec)
    return pd.DataFrame(recs)


def make_scatter(table, sp):
    pairs = list(combinations(MODELS, 2))
    ncols, nrows = 3, 2
    fig, axs = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 6.6 * nrows))
    axs = axs.flatten()

    fs = 25  # base font size, bumped up a lot

    for idx, (a, b) in enumerate(pairs):
        ax = axs[idx]
        for ag in ['rsv_f', 'denv_e']:
            sub = table[table['antigen'] == ag][[a, b]].dropna()
            ax.scatter(sub[a], sub[b], s=20, alpha=0.45, color=ANTIGEN_COLOR[ag],
                       edgecolors='none', label=ANTIGEN_PRETTY[ag])
        ax.set_xlabel(MODEL_LABEL[a], fontsize=fs)
        ax.set_ylabel(MODEL_LABEL[b], fontsize=fs)
        ax.tick_params(labelsize=fs - 4)
        ax.grid(True, linestyle='--', alpha=0.4)

        row = sp[(sp['model_x'] == a) & (sp['model_y'] == b)].iloc[0]
        txt = (r'$\rho_{global}$' + f"={row['rho_global']:.2f} (n={int(row['n_global'])})\n"
               + f"RSV-F: {row['rho_rsv_f']:.2f}\n"
               + f"DENV-E: {row['rho_denv_e']:.2f}")
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va='top', ha='left', fontsize=fs - 5,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='0.7'))
        if idx == 0:
            ax.legend(loc='lower right', fontsize=fs - 3, framealpha=0.9, markerscale=2.5)

    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(f'prospective_model_scatter.{ext}', dpi=200, bbox_inches='tight')
        print(f'wrote prospective_model_scatter.{ext}')
    plt.close(fig)


if __name__ == '__main__':
    table = rosetta_prospective_table()
    add_hermes(table, AMORTIZED, 'hermes_amortized')
    add_hermes(table, FIXED, 'hermes_fixed')
    add_proteinmpnn(table)

    table.to_csv('prospective_model_scores.csv', index=False)
    print(f'{len(table)} prospective mutations; non-null per model:')
    for m in MODELS:
        print(f'   {m}: {table[m].notna().sum()}')

    sp = spearman_table(table)
    sp.to_csv('prospective_model_spearman.csv', index=False)
    print('\nSpearman correlations:')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(sp[['model_x', 'model_y', 'rho_rsv_f', 'rho_denv_e', 'rho_global',
                  'n_rsv_f', 'n_denv_e', 'n_global']].to_string(index=False))

    make_scatter(table, sp)
