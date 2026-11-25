from pathlib import Path as _Path
REPO = str(_Path(__file__).resolve().parents[2])   # repo root
MC = str(_Path(__file__).resolve().parents[0])     # exploratory/missed_compounds
for _d in ('tables', 'clustermaps_mfp', 'clustermaps_p', 'clustermaps_thr', 'grids', 'umap_fp/consistent_fn', 'umap_fp/fp_scaffold_analysis', 'moe_vs_mfp', 'cluster_first', 'grids_mfp', 'clustermaps_nek5_ext_marked18', 'heatmaps'):
    _Path(MC, _d).mkdir(parents=True, exist_ok=True)
import numpy as np, pandas as pd, seaborn as sns
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem, DataStructs
from rdkit.Chem import Draw, rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
OUT = f"{MC}"
T = pd.read_csv(f"{OUT}/tables/nek5_external_18_shared.csv")      # ordered as in the earlier grid (similarity dendrogram order)
T['called_active_ge10of12_at_0.5'] = T.default05 >= 10
T['called_active_12of12_at_MCC'] = T.MCC == 12
T = T.drop(columns=[c for c in ('wrong_at_0.5_in_ge10of12', 'wrong_in_all12_at_BA_and_MCC') if c in T])
T.to_csv(f"{OUT}/tables/nek5_external_18_shared.csv", index=False)
a, b = T['called_active_ge10of12_at_0.5'], T['called_active_12of12_at_MCC']
lst = lambda m: [f"{r.model_file_id} ({r.original_id}; 0.5 calls {r.default05}/12)" for r in T[m].itertuples()]
print(f"(a) >=10/12 at 0.5: {a.sum()}; (b) 12/12 at MCC: {b.sum()}; both {(a & b).sum()}; only (a) {(a & ~b).sum()}; only (b) {(~a & b).sum()}; neither {(~a & ~b).sum()}")
print('BA 12/12 for all 18:', bool((T.BA == 12).all()), '| MCC 12/12 compounds are all within the 18 by construction (the 18 = BA and MCC >=10)')
print('both:', lst(a & b)); print('only MCC 12/12:', lst(~a & b)); print('only 0.5 >=10/12:', lst(a & ~b)); print('neither:', lst(~a & ~b))
COL = {'both': '#7b3294', 'mcc': '#e07b00', 'p05': '#1b9e77', 'none': None}
cat = np.where(a & b, 'both', np.where(b, 'mcc', np.where(a, 'p05', 'none')))
legs = []
for (_, r), c in zip(T.iterrows(), cat):
    rel = r.NEK5_relation if isinstance(r.NEK5_relation, str) else ''
    sym = ('[a] ' if r['called_active_ge10of12_at_0.5'] else '') + ('[b] ' if r['called_active_12of12_at_MCC'] else '')
    legs.append(f"{sym}{r.model_file_id} | {r.original_id}\nNEK5 pIC50 {rel}{r.NEK5_pIC50:.2f} | calls BA {r.BA}/MCC {r.MCC}/0.5 {r.default05} of 12")
opts = rdMolDraw2D.MolDrawOptions(); opts.legendFontSize = 16
W, H = 380, 330
img = Draw.MolsToGridImage([Chem.MolFromSmiles(s) for s in T.smiles], molsPerRow=6, subImgSize=(W, H), legends=legs, drawOptions=opts).convert('RGB')
dr = ImageDraw.Draw(img)
for i, c in enumerate(cat):
    if COL[c]:
        x, y = (i % 6) * W, (i // 6) * H; dr.rectangle([x + 3, y + 3, x + W - 4, y + H - 4], outline=tuple(int(COL[c][k:k + 2], 16) for k in (1, 3, 5)), width=8)
# key strip
key_h = 70; out = Image.new('RGB', (img.width, img.height + key_h), 'white'); out.paste(img, (0, 0)); d2 = ImageDraw.Draw(out)
try: f = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 22)
except Exception: f = ImageFont.load_default()
x = 20
for c, label in (('both', f'purple: both [a] and [b] (n={int((a & b).sum())})'), ('mcc', f'orange: [b] only (n={int((~a & b).sum())})'), ('p05', f'green: [a] only (n={int((a & ~b).sum())})'), ('none', f'no frame: neither (n={int((~a & ~b).sum())})')):
    if COL[c]: d2.rectangle([x, img.height + 20, x + 40, img.height + 50], outline=tuple(int(COL[c][k:k + 2], 16) for k in (1, 3, 5)), width=6)
    d2.text((x + 50, img.height + 22), label, fill='black', font=f); x += 520
d2.text((20, img.height + 2), '[a] = called active by >=10/12 MFP models at the raw 0.5 call;  [b] = called active by 12/12 MFP models at the MCC threshold', fill='black', font=f)
out.save(f"{OUT}/grids_mfp/nek5_external_inactives_18_shared_marked.png")

# Tanimoto clustermap with flag bars
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048); fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in T.smiles]
Sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps]); Z = linkage(squareform(1 - Sim, checks=False), 'average')
names = [f"{r.model_file_id} ({r.original_id})" for r in T.itertuples()]
yn = lambda v: '#1b9e77' if v else '#eeeeee'
bars = pd.DataFrame({'0.5 call >=10/12 (a)': [yn(v) for v in a], 'MCC 12/12 (b)': [yn(v) for v in b], 'series group': [plt.cm.Set2(int(g) - 1) for g in T.series_group]}, index=names)
cm = sns.clustermap(pd.DataFrame(Sim, index=names, columns=names), row_linkage=Z, col_linkage=Z, row_colors=bars, col_colors=bars, cmap='viridis', vmin=0, vmax=1, annot=True, fmt='.2f', annot_kws={'size': 5}, figsize=(12, 11), cbar_kws={'label': 'Tanimoto (Morgan r2, 2048)'})
cm.ax_heatmap.tick_params(labelsize=7); cm.fig.suptitle('Tanimoto among the 18 shared high-p inactives (NEK5 binding external); bars: green = flag true, grey = false; series group colours (Set2)', fontsize=9, y=1.0)
cm.savefig(f"{OUT}/grids_mfp/nek5_external_18_shared_tanimoto_clustermap_marked.png", dpi=130, bbox_inches='tight')
