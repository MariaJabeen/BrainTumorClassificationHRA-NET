"""Patient-level split audit and duplicate check (exact MD5 duplicates and near-duplicates) for both datasets.
Usage (from the repository root, after the preparation scripts): python analysis/check_leakage.py"""
import os, glob, hashlib, json, collections
import numpy as np, cv2, h5py
from scipy.stats import rankdata

def rvec(img, n=24):
    # rank-normalised thumbnail: robust to the different intensity scaling of the jpg export
    v = rankdata(cv2.resize(img.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).ravel())
    v -= v.mean(); return v / np.linalg.norm(v)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'results', 'data_audit'); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(REPO, 'figshare', 'data3064')
MAT = os.path.join(REPO, 'data', 'figshare_mat')
K7  = os.path.join(REPO, 'kaggle', 'kaggel_7023')
SPLITS = ['train', 'val', 'test']
out = {}

def files(root):
    r = []
    for s in SPLITS:
        for p in sorted(glob.glob(f'{root}/{s}/*/*')):
            if p.lower().endswith(('.jpg', '.jpeg', '.png')):
                r.append((s, p.split('/')[-2], p))
    return r

def vec(img, n=32):
    v = cv2.resize(img.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).ravel()
    v -= v.mean(); return v / (np.linalg.norm(v) + 1e-8)

def dhash(img):
    s = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())

def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()

def dup_report(name, fl):
    imgs = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for _, _, p in fl]
    md = [md5(p) for _, _, p in fl]
    V = np.stack([vec(i) for i in imgs]); H = np.stack([dhash(i) for i in imgs])
    sp = np.array([s for s, _, _ in fl])
    exact = collections.defaultdict(list)
    for i, h in enumerate(md): exact[h].append(i)
    exact_cross = [g for g in exact.values() if len(set(sp[g])) > 1]
    exact_within = [g for g in exact.values() if len(g) > 1 and len(set(sp[g])) == 1]
    # near-duplicates: cosine sim >= 0.99 on 32x32 normalised thumbnails AND dHash hamming <= 6
    pairs = collections.Counter(); examples = []
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        ia, ib = np.where(sp == a)[0], np.where(sp == b)[0]
        S = V[ia] @ V[ib].T
        for x, y in zip(*np.where(S >= 0.99)):
            i, j = ia[x], ib[y]
            ham = np.unpackbits(H[i] ^ H[j]).sum()
            if ham <= 6:
                pairs[f'{a}-{b}'] += 1
                if len(examples) < 30:
                    examples.append((fl[i][2].split(name)[-1], fl[j][2].split(name)[-1], round(float(S[x, y]), 4), int(ham)))
    test_idx = set(np.where(sp == 'test')[0]); val_idx = set(np.where(sp == 'val')[0])
    leaked_test = {j for g in exact_cross for j in g if j in test_idx}
    r = dict(n=len(fl), exact_dup_groups_cross_split=len(exact_cross),
             exact_dup_groups_within_split=len(exact_within),
             test_images_with_exact_dup_in_train_or_val=len(leaked_test),
             near_dup_pairs=dict(pairs), near_dup_examples=examples)
    # test images that have ANY near/exact twin in train
    itr, ite = np.where(sp == 'train')[0], np.where(sp == 'test')[0]
    S = V[ite] @ V[itr].T
    r['test_images_with_near_dup_in_train'] = int((S.max(1) >= 0.99).sum())
    r['_test_twin_in_train'] = [fl[i][2] for i, m in zip(ite, S.max(1)) if m >= 0.99]
    return r

# ---------- Figshare: recover patient IDs from .mat ----------
mats = sorted(glob.glob(f'{MAT}/**/*.mat', recursive=True))
mv, mpid, mlab = [], [], []
LBL = {1: 'meningioma', 2: 'glioma', 3: 'pituitary'}
for m in mats:
    with h5py.File(m, 'r') as f:
        c = f['cjdata']; im = np.array(c['image']).astype(np.float32)
        mpid.append(''.join(chr(int(x)) for x in c['PID'][:].flatten()))
        mlab.append(LBL[int(np.array(c['label'])[0][0])])
    mv.append(rvec(im))
MV = np.stack(mv)
fl = files(FIG)
V = np.stack([rvec(cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for _, _, p in fl])
S = V @ MV.T; best = S.argmax(1); bs = S.max(1)
pid = [mpid[b] for b in best]
lab_ok = sum(mlab[b] == c for b, (_, c, _) in zip(best, fl))
per_split = {s: {p for p, (ss, _, _) in zip(pid, fl) if ss == s} for s in SPLITS}
pats = collections.defaultdict(set)
for p, (s, _, _) in zip(pid, fl): pats[p].add(s)
img_per_split = collections.Counter(s for s, _, _ in fl)
test_from_shared = sum(1 for p, (s, _, _) in zip(pid, fl) if s == 'test' and 'train' in pats[p])
out['figshare'] = dict(
    match_min_similarity=round(float(bs.min()), 4), match_label_agreement=f'{lab_ok}/{len(fl)}',
    unique_mat_matched=len(set(best)), n_matches_below_0_98=int((bs<0.98).sum()), images_per_split=dict(img_per_split),
    total_patients=len(pats), patients_per_split={s: len(v) for s, v in per_split.items()},
    patients_train_and_test=len(per_split['train'] & per_split['test']),
    patients_train_and_val=len(per_split['train'] & per_split['val']),
    patients_val_and_test=len(per_split['val'] & per_split['test']),
    patients_in_all_three=len(per_split['train'] & per_split['val'] & per_split['test']),
    patients_only_one_split=sum(len(v) == 1 for v in pats.values()),
    test_images_whose_patient_is_in_train=test_from_shared)
json.dump({os.path.relpath(p, FIG): q for (_, _, p), q in zip(fl, pid)},
          open(os.path.join(OUT, 'figshare_image_to_patient.json'), 'w'), indent=0)
out['figshare']['duplicates'] = dup_report('data3064', fl)
# ---------- Kaggle 7023 ----------
fk = files(K7)
out['kaggle7023'] = dict(images_per_split=dict(collections.Counter(s for s, _, _ in fk)),
    source_prefix={s: dict(collections.Counter(os.path.basename(p)[:2] for ss, _, p in fk if ss == s)) for s in SPLITS})
out['kaggle7023']['duplicates'] = dup_report('kaggel_7023', fk)
json.dump(out, open(os.path.join(OUT, 'leakage_results.json'), 'w'), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'duplicates'} | {'duplicates': {a: b for a, b in v['duplicates'].items() if not a.startswith('_') and a != 'near_dup_examples'}} for k, v in out.items()}, indent=1))
