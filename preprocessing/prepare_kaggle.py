"""Rebuild the Kaggle train/val/test split used in the paper.

Download Version 1 of the Kaggle "Brain Tumor MRI Dataset" (7,023 images; folders
Training/ and Testing/ with glioma, meningioma, notumor, pituitary), then run:

    python preprocessing/prepare_kaggle.py --kaggle_dir data/kaggle_brain_mri --out kaggle/kaggel_7023

The Kaggle Training folder forms our training set (5,712 images); the Kaggle Testing folder
(1,311 images) was divided, stratified by class, into our validation (656) and test (655) sets. The assignment of
every image is read from splits/split_kaggle7023.csv. Images are copied unchanged.
"""
import argparse, csv, glob, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kaggle_dir', required=True)
    ap.add_argument('--out', default='kaggle/kaggel_7023')
    ap.add_argument('--split_csv', default=os.path.join(HERE, 'splits', 'split_kaggle7023.csv'))
    a = ap.parse_args()
    src = {}
    for p in glob.glob(os.path.join(a.kaggle_dir, '**', '*.*'), recursive=True):
        cls = os.path.basename(os.path.dirname(p))
        src[(cls, os.path.basename(p))] = p
    rows = list(csv.DictReader(open(a.split_csv)))
    missing = [r['relative_path'] for r in rows if (r['class'], os.path.basename(r['relative_path'])) not in src]
    if missing:
        raise SystemExit(f'{len(missing)} images not found in {a.kaggle_dir}, e.g. {missing[:3]}')
    for r in rows:
        dst = os.path.join(a.out, r['relative_path'])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src[(r['class'], os.path.basename(r['relative_path']))], dst)
    print(f'copied {len(rows)} images to {a.out}')

if __name__ == '__main__':
    main()
