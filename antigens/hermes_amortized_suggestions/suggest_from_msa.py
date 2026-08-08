


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse

IDX_TO_AA = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_IDX = {aa: i for i, aa in enumerate(IDX_TO_AA)}

ANTIGEN_TO_SYM_UNIT = {
    'rsv_f': {
        'pre': ('4jhw_trimer', ['A']),
        'post': ('3rrr', ['A', 'B']),
    },
    'denv_e': {
        'pre': ('1OAN', ['A']),
        'post': ('1ok8', ['A']),
    },
}

ANTIGEN_TO_NATIVE_SEQ = {
    'rsv_f': 'MELLILKANAITTILTAVTFCFASGQNITEEFYQSTCSAVSKGYLSALRTGWYTSVITIELSNIKENKCNGTDAKVKLIKQELDKYKNAVTELQLLMQSTPPTNNRARRELPRFMNYTLNNAKKTNVTLSKKRKRRFLGFLLGVGSAIASGVAVSKVLHLEGEVNKIKSALLSTNKAVVSLSNGVSVLTSKVLDLKNYIDKQLLPIVNKQSCSISNIETVIEFQQKNNRLLEITREFSVNAGVTTPVSTYMLTNSELLSLINDMPITNDQKKLMSNNVQIVRQQSYSIMSIIKEEVLAYVVQLPLYGVIDTPCWKLHTSPLCTTNTKEGSNICLTRTDRGWYCDNAGSVSFFPQAETCKVQSNRVFCDTMNSLTLPSEINLCNVDIFNPKYDCKIMTSKTDVSSSVITSLGAIVSCYGKTKCTASNKNRGIIKTFSNGCDYVSNKGMDTVSVGNTLYYVNKQEGKSLYVKGEPIINFYDPLVFPSDEFDASISQVNEKINQSLAFIRKSDELLHNVNAGKSTTNIMITTIIIVIIVILLSLIAVGLLLYCKARSTPVTLSKDQLSGINNIAFSN',
    'denv_e': 'MRCIGISNRDFVEGVSGGSWVDIVLEHGSCVTTMAKNKPTLDFELIKTEAKQPATLRKYCIEAKLTNTTTESRCPTQGEPTLNEEQDKRFVCKHSMVDRGWGNGCGLFGKGGIVTCAMFTCKKNMEGKIVQPENLEYTVVITPHSGEEHAVGNDTGKHGKEVKITPQSSITEAELTGYGTVTMECSPRTGLDFNEMVLLQMKDKAWLVHRQWFLDLPLPWLPGADTQGSNWIQKETLVTFKNPHAKKQDVVVLGSQEGAMHTALTGATEIQMSSGNLLFTGHLKCRLRMDKLQLKGMSYSMCTGKFKVVKEIAETQHGTIVIRVQYEGDGSPCKIPFEIMDLEKRHVLGRLITVNPIVTEKDSPVNIEAEPPFGDSYIIIGVEPGQLKLNWFKK',
}

def read_fasta(filepath):
    sequences = []
    seq = []
    with open(filepath) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if seq:
                    sequences.append("".join(seq))
                    seq = []
            else:
                seq.append(line)
        if seq:
            sequences.append("".join(seq))
    return sequences


def build_pwm(sequences):
    n = len(sequences[0])
    pwm = np.zeros((n, len(AA_TO_IDX)), dtype=int)
    for seq in sequences:
        for i, aa in enumerate(seq):
            if aa in AA_TO_IDX:
                pwm[i, AA_TO_IDX[aa]] += 1
    return pwm

def pwm_to_probs(pwm):
    counts = pwm[:, :20]  # drop X column (last)
    return counts / counts.sum(axis=1, keepdims=True)


from matplotlib.patches import Rectangle

def plot_pwm_heatmap(probs, xticks, wildtype):
    fontsize = 16
    fig, ax = plt.subplots(figsize=(max(4, probs.shape[0] * 0.35), 10))
    im = ax.imshow(probs.T, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(np.arange(len(xticks)))
    ax.set_xticklabels(xticks)
    ax.set_yticks(range(20))
    ax.set_yticklabels(list(IDX_TO_AA)[:-1])
    ax.tick_params(axis='x', labelsize=fontsize, rotation=90)
    ax.tick_params(axis='y', labelsize=fontsize+4)

    aa_list = list(IDX_TO_AA)[:-1]
    aa_to_idx = {aa: i for i, aa in enumerate(aa_list)}
    for i, wt in enumerate(wildtype):
        if wt in aa_to_idx:
            ax.add_patch(Rectangle((i - 0.5, aa_to_idx[wt] - 0.5), 1, 1,
                                   linewidth=3, edgecolor="red", facecolor="none"))

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('antigen', type=str, choices=ANTIGEN_TO_SYM_UNIT.keys())
    args = parser.parse_args()
    antigen = args.antigen

    pdbid_pre = ANTIGEN_TO_SYM_UNIT[antigen]['pre'][0]
    native_seq = ANTIGEN_TO_NATIVE_SEQ[antigen]

    pwm = build_pwm(read_fasta(f'{antigen}/{antigen}_msa_80.txt'))

    assert pwm.shape[0] == len(native_seq), "MSA length does not match native sequence length"

    df_info = pd.read_csv(f'{antigen}/{antigen}_structural_info.csv')
    df_info_pre = df_info.loc[df_info['pdb'] == pdbid_pre]

    is_core_mask = np.zeros(pwm.shape[0], dtype=int)
    for _, row in df_info_pre.iterrows():
        is_core_mask[row['resnum']-1] = int(row['sasa'] <= 1) # resnum is 1-indexed
    is_core_mask = is_core_mask.astype(bool)
    
    resnums = np.arange(1, pwm.shape[0]+1)
    native_aas = np.array(list(native_seq))

    probs = pwm_to_probs(pwm)
    fig = plot_pwm_heatmap(probs, resnums, native_aas)
    plt.savefig(f'{antigen}/{antigen}_probs.png')
    
    pwm_core = pwm[is_core_mask, :]
    resnums_core = resnums[is_core_mask]
    native_aas_core = native_aas[is_core_mask]

    probs_core = pwm_to_probs(pwm_core)
    fig = plot_pwm_heatmap(probs_core, resnums_core, native_aas_core)
    plt.savefig(f'{antigen}/{antigen}_core_probs.png')


