"""Rebuild the Figshare train/val/test split used in the paper from the original .mat files.

Download the dataset of Cheng et al. (https://doi.org/10.6084/m9.figshare.1512427.v8),
unzip the four brainTumorDataPublic_*.zip archives into one folder, then run:

    python preprocessing/prepare_figshare.py --mat_dir data/figshare_mat --out figshare/data3064

Each slice is min-max normalised to 0-255 and saved as an 8-bit JPEG (quality 75), which
reproduces the images used in the paper exactly. The split assignment
of every image is read from splits/split_figshare3064.csv (70/15/15, stratified by class,
split-folders seed 42), so the partition is identical to the one used in the paper.
"""
import argparse, csv, glob, os
import numpy as np, cv2, h5py

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = {1: 'meningioma', 2: 'glioma', 3: 'pituitary'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mat_dir', required=True, help='folder containing the 3,064 .mat files (searched recursively)')
    ap.add_argument('--out', default='figshare/data3064')
    ap.add_argument('--split_csv', default=os.path.join(HERE, 'splits', 'split_figshare3064.csv'))
    a = ap.parse_args()
    mats = {os.path.basename(p): p for p in glob.glob(os.path.join(a.mat_dir, '**', '*.mat'), recursive=True)}
    rows = list(csv.DictReader(open(a.split_csv)))
    missing = [r['mat_file'] for r in rows if r['mat_file'] not in mats]
    if missing:
        raise SystemExit(f'{len(missing)} .mat files not found in {a.mat_dir}, e.g. {missing[:3]}')
    for r in rows:
        with h5py.File(mats[r['mat_file']], 'r') as f:
            img = np.array(f['cjdata']['image']).astype(np.float32)
            label = LABELS[int(np.array(f['cjdata']['label'])[0][0])]
        assert label == r['class'], (r, label)
        img = 255 * (img - img.min()) / (img.max() - img.min())
        dst = os.path.join(a.out, r['relative_path'])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cv2.imwrite(dst, img.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 75])
    print(f'wrote {len(rows)} images to {a.out}')

if __name__ == '__main__':
    main()
