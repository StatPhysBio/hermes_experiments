
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm, colors

ANTIGENS = ['rsv_f', 'ha', 'hmpv_f', 'denv_e', 'sars_cov_2']
ANTIGEN_NAMES = {
    'rsv_f': 'RSV-F',
    'hmpv_f': 'hMPV-F',
    'denv_e': 'DENV-E',
    'ha': 'HA',
    'sars_cov_2': 'SARS-Cov-2',
}
VALUE_COL = 'ca_ca_distance'
VALUE_LABEL = 'CA-CA Distance (Å)'
CMAP = 'viridis_r'

# ---- font sizes ----------------------------------------------------------
FS_TICK = 17
FS_ANNOT = 15
FS_TITLE = 21
FS_CBAR = 28
FS_CBAR_TICK = 22
FS_SUPTITLE = 28

# ---- geometry (inches) ---------------------------------------------------
CELL = 0.98        # side length of a single heatmap cell -> constant across panels
LABEL_W = 0.90     # room on the left for y tick labels
LABEL_H = 0.80     # room on the bottom for x tick labels
LINE_H = 0.30      # height of one title line
TITLE_PAD = 0.18   # gap between title and heatmap
COL_GAP = 0.65     # horizontal gap between panels
ROW_GAP = 0.40     # vertical gap between panels
MARGIN = 0.6       # outer figure margin
MAX_ROW_W = 15.5   # wrap panels to a new shelf past this content width
CBAR_W = 1.6       # width reserved on the right for the shared colorbar


def build_matrix(group_df):
    """Return (resnums, NxN matrix) of VALUE_COL, symmetric, 0 on the diagonal."""
    resnums = sorted(set(group_df['center_resnum']) | set(group_df['other_resnum']))
    idx = {r: i for i, r in enumerate(resnums)}
    n = len(resnums)
    mat = np.full((n, n), np.nan)
    for row in group_df.itertuples():
        i, j = idx[row.center_resnum], idx[row.other_resnum]
        mat[i, j] = getattr(row, VALUE_COL)
    for i in range(n):
        mat[i, i] = 0.0
    return resnums, mat


def main():
    outdir = os.path.dirname(os.path.abspath(__file__))

    # ---- gather every (antigen, label) panel and the global value range ----
    panels = []
    vmax = 0.0
    for antigen in ANTIGENS:
        path = f'{antigen}/residue_residue_distances.csv'
        if not os.path.exists(path):
            print(f'WARNING: missing {path}, skipping')
            continue
        df = pd.read_csv(path)
        for label, gdf in df.groupby('label'):
            resnums, mat = build_matrix(gdf)
            panels.append({
                'antigen': antigen,
                'label': label,
                'resnums': resnums,
                'mat': mat,
                'n': len(resnums),
            })
            vmax = max(vmax, np.nanmax(mat))

    if not panels:
        raise SystemExit('No panels to plot.')

    vmax = np.ceil(vmax / 5.0) * 5.0           # round up to a tidy tick
    norm = colors.Normalize(vmin=0.0, vmax=vmax)
    cmap = matplotlib.colormaps[CMAP]

    # ---- shelf-pack the panels, keeping each antigen's panels together -----
    for p in panels:
        pretty = ANTIGEN_NAMES.get(p['antigen'], p['antigen'])
        p['title'] = '\n'.join([pretty] + textwrap.wrap(str(p['label']), width=11))
        p['n_title_lines'] = p['title'].count('\n') + 1
        p['w'] = LABEL_W + p['n'] * CELL
        p['content_h'] = p['n'] * CELL + LABEL_H   # heatmap + x labels (title excluded)

    # group panels by antigen (in ANTIGENS order); within a group, largest first
    groups = []
    for antigen in ANTIGENS:
        idxs = [k for k, p in enumerate(panels) if p['antigen'] == antigen]
        if idxs:
            idxs.sort(key=lambda k: panels[k]['content_h'], reverse=True)
            groups.append(idxs)

    # pass 1: assign each panel an x position and a shelf index
    x = 0.0
    shelf = 0
    total_w = 0.0
    order = []
    for idxs in groups:
        group_w = sum(panels[k]['w'] for k in idxs) + COL_GAP * (len(idxs) - 1)
        # start the antigen on a fresh shelf if its panels won't fit in the row
        if x > 0 and x + group_w > MAX_ROW_W:
            shelf += 1
            x = 0.0
        for k in idxs:
            p = panels[k]
            if x > 0 and x + p['w'] > MAX_ROW_W:
                shelf += 1
                x = 0.0
            p['x'] = x
            p['shelf'] = shelf
            x += p['w'] + COL_GAP
            total_w = max(total_w, x - COL_GAP)
            order.append(k)
    n_shelves = shelf + 1

    # pass 2: each shelf reserves only as much title room as its tallest title,
    # and is only as tall as its tallest heatmap -> no wasted vertical space
    shelf_title_h = [0.0] * n_shelves
    shelf_content_h = [0.0] * n_shelves
    for p in panels:
        s = p['shelf']
        shelf_title_h[s] = max(shelf_title_h[s],
                               p['n_title_lines'] * LINE_H + TITLE_PAD)
        shelf_content_h[s] = max(shelf_content_h[s], p['content_h'])

    shelf_top = [0.0] * n_shelves
    y = 0.0
    for s in range(n_shelves):
        shelf_top[s] = y
        y += shelf_title_h[s] + shelf_content_h[s] + ROW_GAP
    total_h = y - ROW_GAP

    fig_w = MARGIN * 2 + total_w + CBAR_W
    fig_h = MARGIN * 2 + total_h + 0.4  # a little extra for the suptitle
    fig = plt.figure(figsize=(fig_w, fig_h))

    def to_frac(x_in, y_top_in, w_in, h_in):
        """Convert an inches box (y measured from the top) to figure fractions."""
        left = (MARGIN + x_in) / fig_w
        bottom = 1.0 - (MARGIN + 0.4 + y_top_in + h_in) / fig_h
        return [left, bottom, w_in / fig_w, h_in / fig_h]

    for k in order:
        p = panels[k]
        n = p['n']
        s = p['shelf']
        # heatmap top = shelf top + that shelf's reserved title room (tops align)
        y_top = shelf_top[s] + shelf_title_h[s]
        rect = to_frac(p['x'] + LABEL_W, y_top, n * CELL, n * CELL)
        ax = fig.add_axes(rect)

        ax.imshow(p['mat'], cmap=cmap, norm=norm, aspect='equal',
                  interpolation='nearest')

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(p['resnums'], fontsize=FS_TICK, rotation=90)
        ax.set_yticklabels(p['resnums'], fontsize=FS_TICK)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # annotate every cell with the distance to one decimal
        for i in range(n):
            for j in range(n):
                v = p['mat'][i, j]
                if np.isnan(v):
                    continue
                r, g, b, _ = cmap(norm(v))
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                ax.text(j, i, f'{v:.1f}', ha='center', va='center',
                        fontsize=FS_ANNOT,
                        color='white' if lum < 0.55 else 'black')

        ax.set_title(p['title'], fontsize=FS_TITLE, pad=5, loc='left')

    # ---- shared colorbar ---------------------------------------------------
    cbar_left = (MARGIN + total_w + 0.35) / fig_w
    cbar_bottom = MARGIN / fig_h
    cbar_h = total_h / fig_h
    cax = fig.add_axes([cbar_left, cbar_bottom, 0.22 / fig_w, cbar_h])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(VALUE_LABEL, fontsize=FS_CBAR)
    cb.ax.tick_params(labelsize=FS_CBAR_TICK)

    fig.suptitle('Residue–residue CA-CA distances per antigen / label',
                 fontsize=FS_SUPTITLE, x=MARGIN / fig_w, ha='left', y=1 - 0.15 / fig_h)

    png = os.path.join(outdir, 'residue_residue_distances.png')
    pdf = os.path.join(outdir, 'residue_residue_distances.pdf')
    fig.savefig(png, dpi=200)
    fig.savefig(pdf)
    print(f'Wrote {png}\nWrote {pdf}')


if __name__ == '__main__':
    main()
