"""Rebuild the lab's data files offline (Python standard library only).

Instructor use only. Students do not need Python.

Outputs in data/:
  wedge_2d.csv      synthetic 2-D two-class example (Part 1)
  seeds_lab.csv     wheat seeds, fixed stratified train/validation/test split (Part 2)
  mnist_digits.mat  MNIST subset, uint8 pixels: 4000 training, 1000 validation, 1000 test (Part 3)

Sources: data/source/seeds.csv (bundled) and the MNIST CSV archive of the
original Lab 3 (../L3_MultilayerNetworks/MNISTdata.zip, not duplicated here).
"""
import csv
import io
import random
import struct
import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
SEEDS_SOURCE = DATA / 'source' / 'seeds.csv'
MNIST_ZIP = ROOT.parent / 'L3_MultilayerNetworks' / 'MNISTdata.zip'

WEDGE_N, WEDGE_FLIP, WEDGE_SEED = 200, 0.05, 3
SEEDS_SPLIT_SEED = 2033
MNIST_TRAIN, MNIST_TEST, MNIST_SEED = 5000, 1000, 2026
MNIST_VAL = 1000  # taken from the MNIST_TRAIN sampled training images

SEEDS_HEADER = ['area', 'perimeter', 'compactness', 'kernel_length',
                'kernel_width', 'asymmetry', 'groove_length',
                'variety', 'split', 'source_row']


def wedge_class(x1, x2):
    """Class 1 inside the wedge bounded by two lines (two hidden neurons)."""
    return int(x2 < x1 + 0.3 and x2 > -0.5 * x1 - 0.8)


def wedge_rows():
    rng = random.Random(WEDGE_SEED)
    rows = []
    for _ in range(WEDGE_N):
        x1, x2 = rng.uniform(-3, 3), rng.uniform(-3, 3)
        label = wedge_class(x1, x2)
        if rng.random() < WEDGE_FLIP:
            label = 1 - label  # label noise: a few points on the "wrong" side
        rows.append([f'{x1:.4f}', f'{x2:.4f}', label])
    return rows


def seeds_rows():
    with SEEDS_SOURCE.open(newline='') as handle:
        reader = csv.reader(handle)
        header = next(reader)
        source = list(reader)
    if len(header) != 8 or header[-1] != 'Type':
        raise ValueError('Seeds source: expected 7 measurements and a Type column.')
    if len(source) != 199:
        raise ValueError('Seeds source: expected 199 rows.')
    for row in source:
        if row[7] not in ('1', '2', '3') or len(row) != 8:
            raise ValueError('Seeds source: invalid row.')
        [float(v) for v in row[:7]]
    rng = random.Random(SEEDS_SPLIT_SEED)
    split = {}
    for variety in ('1', '2', '3'):
        idx = [i for i, row in enumerate(source) if row[7] == variety]
        rng.shuffle(idx)
        n_eval = round(0.2 * len(idx))
        for k, i in enumerate(idx):
            split[i] = 2 if k < n_eval else (3 if k < 2 * n_eval else 1)
    return [row[:7] + [row[7], split[i], i + 1] for i, row in enumerate(source)]


def read_mnist(archive, name):
    with archive.open(name) as raw:
        rows = []
        for line in io.TextIOWrapper(raw, encoding='ascii'):
            values = [int(v) for v in line.split(',')]
            if len(values) != 785 or not 0 <= values[0] <= 9:
                raise ValueError(f'MNIST {name}: bad row.')
            rows.append(values)
    return rows


def mnist_subsets():
    with zipfile.ZipFile(MNIST_ZIP) as archive:
        train = read_mnist(archive, 'mnist_train.csv')
        test = read_mnist(archive, 'mnist_test.csv')
    if (len(train), len(test)) != (60000, 10000):
        raise ValueError('MNIST: expected 60000 training and 10000 test rows.')
    rng = random.Random(MNIST_SEED)
    pick_train = sorted(rng.sample(range(len(train)), MNIST_TRAIN))
    pick_test = sorted(rng.sample(range(len(test)), MNIST_TEST))
    sampled = [train[i] for i in pick_train]
    val_pos = set(random.Random(MNIST_SEED + 1).sample(range(MNIST_TRAIN), MNIST_VAL))
    fit = [row for k, row in enumerate(sampled) if k not in val_pos]
    val = [row for k, row in enumerate(sampled) if k in val_pos]
    return fit, val, [test[i] for i in pick_test]


def _mat_element(dtype, payload):
    pad = (-len(payload)) % 8
    return struct.pack('<II', dtype, len(payload)) + payload + b'\0' * pad


def _mat_uint8(name, matrix):
    """One compressed uint8 matrix variable in MAT-file v5 format."""
    nrows, ncols = len(matrix), len(matrix[0])
    column_major = bytes(matrix[r][c] for c in range(ncols) for r in range(nrows))
    body = (_mat_element(6, struct.pack('<II', 9, 0))          # mxUINT8_CLASS
            + _mat_element(5, struct.pack('<ii', nrows, ncols))
            + _mat_element(1, name.encode('ascii'))
            + _mat_element(2, column_major))                    # miUINT8 data
    matrix_element = struct.pack('<II', 14, len(body)) + body   # miMATRIX
    compressed = zlib.compress(matrix_element, 9)
    return struct.pack('<II', 15, len(compressed)) + compressed  # miCOMPRESSED


def mat_file(variables):
    text = b'MATLAB 5.0 MAT-file, created by prepare_data.py (ML Lab 3)'
    header = text.ljust(116, b' ') + b'\0' * 8 + struct.pack('<H', 0x0100) + b'IM'
    return header + b''.join(_mat_uint8(name, m) for name, m in variables)


def write_csv(path, header, rows):
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def build(out_dir, with_mnist=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / 'wedge_2d.csv', ['x1', 'x2', 'class'], wedge_rows())
    write_csv(out_dir / 'seeds_lab.csv', SEEDS_HEADER, seeds_rows())
    if with_mnist:
        train, val, test = mnist_subsets()
        variables = [
            ('XtrainDigits', [r[1:] for r in train]),
            ('ytrainDigits', [[r[0]] for r in train]),
            ('XvalDigits', [r[1:] for r in val]),
            ('yvalDigits', [[r[0]] for r in val]),
            ('XtestDigits', [r[1:] for r in test]),
            ('ytestDigits', [[r[0]] for r in test]),
        ]
        (out_dir / 'mnist_digits.mat').write_bytes(mat_file(variables))


if __name__ == '__main__':
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    build(target, with_mnist=MNIST_ZIP.exists())
    print(f'Wrote data files to {target}')
