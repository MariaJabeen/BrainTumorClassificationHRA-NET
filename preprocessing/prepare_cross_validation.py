"""Merge the train/val/test folders of a dataset into one folder per class for 5-fold cross-validation.

Run after prepare_figshare.py / prepare_kaggle.py, from the repository root:

    python preprocessing/prepare_cross_validation.py --src figshare/data3064 --out figshare/data3064_cros
    python preprocessing/prepare_cross_validation.py --src kaggle/kaggel_7023 --out kaggle/archive5_cros
"""
import argparse, glob, os, shutil

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='folder with train/, val/ and test/')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out) and os.listdir(a.out):
        raise SystemExit(f'{a.out} is not empty')
    n = 0
    for split in ('train', 'val', 'test'):
        files = sorted(glob.glob(os.path.join(a.src, split, '*', '*.jpg')))
        if not files:
            raise SystemExit(f'no images found in {os.path.join(a.src, split)}')
        for p in files:
            dst = os.path.join(a.out, os.path.basename(os.path.dirname(p)), os.path.basename(p))
            if os.path.exists(dst):
                raise SystemExit(f'duplicate file name: {dst}')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(p, dst)
            n += 1
    print(f'copied {n} images to {a.out}')

if __name__ == '__main__':
    main()
