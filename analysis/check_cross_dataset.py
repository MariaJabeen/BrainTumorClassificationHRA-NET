"""Cross-dataset overlap: how many Kaggle images are derived from Figshare images?
Usage (from the repository root): python analysis/check_cross_dataset.py"""
import glob, os, json, collections
import numpy as np, cv2
from scipy.stats import rankdata
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'results', 'data_audit'); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(REPO, 'figshare', 'data3064')
K7 = os.path.join(REPO, 'kaggle', 'kaggel_7023')
def rvec(img, n=24):
    v = rankdata(cv2.resize(img.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).ravel())
    v -= v.mean(); return v / np.linalg.norm(v)
def crop(img):
    # crop to the head bounding box so that re-cropped / re-padded copies line up
    m = img > max(10, 0.1 * img.max())
    ys, xs = np.where(m)
    if len(ys) < 50: return img
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
def load(root):
    fl = sorted(glob.glob(f'{root}/*/*/*.jpg'))
    return fl, np.stack([rvec(crop(cv2.imread(p, 0))) for p in fl])
ff, FV = load(FIG); kf, _ = load(K7)
# Kaggle stores many Figshare slices rotated/transposed -> take the best of all 8 orientations
TF = [lambda a: a, lambda a: a.T, lambda a: a[:, ::-1], lambda a: a[::-1], lambda a: np.rot90(a),
      lambda a: np.rot90(a, 3), lambda a: a[::-1, ::-1], lambda a: a[::-1, ::-1].T]
kimgs = [crop(cv2.imread(p, 0)) for p in kf]
S = np.max(np.stack([np.stack([rvec(t(i)) for i in kimgs]) @ FV.T for t in TF]), axis=0)
best = S.argmax(1); bs = S.max(1)
np.save(os.path.join(OUT, '_k_best.npy'), np.stack([best, bs]))
print('score histogram:', np.histogram(bs, bins=[0, .85, .9, .95, .97, .98, .99, .995, 1.01])[0])
THR = 0.98
part = lambda p: p.split('/')[-3]; cls = lambda p: p.split('/')[-2]
m = bs >= THR
rows = [(kf[i], ff[best[i]], float(bs[i])) for i in np.where(m)[0]]
res = dict(threshold=THR, kaggle_images=len(kf), kaggle_images_from_figshare=int(m.sum()),
    unique_figshare_images_found=len({r[1] for r in rows}),
    label_agreement=f'{sum(cls(a) == cls(b) for a, b, _ in rows)}/{len(rows)}',
    by_kaggle_split={s: dict(total=sum(part(p) == s for p in kf), from_figshare=sum(part(a) == s for a, _, _ in rows)) for s in ['train', 'val', 'test']},
    by_kaggle_class={c: dict(total=sum(cls(p) == c for p in kf), from_figshare=sum(cls(a) == c for a, _, _ in rows)) for c in sorted({cls(p) for p in kf})},
    figshare_split_of_matches=dict(collections.Counter(f'kaggle_{part(a)}<-figshare_{part(b)}' for a, b, _ in rows)))
json.dump(res, open(os.path.join(OUT, 'cross_dataset_results.json'), 'w'), indent=1)
json.dump([os.path.relpath(a, K7) for a, _, _ in rows], open(os.path.join(OUT, 'kaggle_images_from_figshare.json'), 'w'), indent=0)
print(json.dumps(res, indent=1))
