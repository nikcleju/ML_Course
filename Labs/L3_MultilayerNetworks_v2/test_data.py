"""Offline integrity and reproducibility checks for the Lab 3 v2 data (instructor use)."""
import csv
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import prepare_data

DATA = Path(__file__).resolve().parent / 'data'


def read_csv(path):
    with Path(path).open(newline='') as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def read_mat(path):
    """Minimal reader for the compressed uint8 matrices written by prepare_data.py."""
    raw = Path(path).read_bytes()
    if raw[126:128] != b'IM' or struct.unpack('<H', raw[124:126])[0] != 0x0100:
        raise ValueError('Not a little-endian MAT-file v5.')
    data, variables = raw[128:], {}
    while data:
        dtype, size = struct.unpack('<II', data[:8])
        if dtype != 15:
            raise ValueError('Expected compressed elements only.')
        element = zlib.decompress(data[8:8 + size])
        data = data[8 + size:]
        body = element[8:]
        mx_class = struct.unpack('<I', body[8:12])[0] & 0xFF
        nrows, ncols = struct.unpack('<ii', body[24:32])
        name_len = struct.unpack('<I', body[36:40])[0]
        name = body[40:40 + name_len].decode('ascii')
        offset = 40 + name_len + (-name_len) % 8
        values_len = struct.unpack('<I', body[offset + 4:offset + 8])[0]
        values = body[offset + 8:offset + 8 + values_len]
        if mx_class != 9 or values_len != nrows * ncols:
            raise ValueError(f'{name}: expected a uint8 matrix.')
        variables[name] = (nrows, ncols, values)
    return variables


class WedgeTests(unittest.TestCase):
    def test_shape_and_noise(self):
        header, rows = read_csv(DATA / 'wedge_2d.csv')
        self.assertEqual(header, ['x1', 'x2', 'class'])
        self.assertEqual(len(rows), 200)
        labels = [int(r[2]) for r in rows]
        self.assertTrue(set(labels) == {0, 1})
        noisy = sum(prepare_data.wedge_class(float(r[0]), float(r[1])) != int(r[2]) for r in rows)
        self.assertTrue(0 < noisy <= 20, 'label noise should be a small minority')
        self.assertTrue(all(-3 <= float(v) <= 3 for r in rows for v in r[:2]))


class SeedsTests(unittest.TestCase):
    def setUp(self):
        self.header, self.rows = read_csv(DATA / 'seeds_lab.csv')

    def test_split_sizes_and_stratification(self):
        self.assertEqual(self.header, prepare_data.SEEDS_HEADER)
        counts = {}
        for row in self.rows:
            key = (int(row[8]), int(row[7]))
            counts[key] = counts.get(key, 0) + 1
        sizes = [sum(v for (s, _), v in counts.items() if s == split) for split in (1, 2, 3)]
        self.assertEqual(sizes, [119, 40, 40])
        for split in (2, 3):
            self.assertEqual([counts[(split, c)] for c in (1, 2, 3)], [13, 14, 13])

    def test_rows_match_source_and_are_unique(self):
        _, source = read_csv(prepare_data.SEEDS_SOURCE)
        self.assertEqual(len(self.rows), len(source))
        ids = [int(r[9]) for r in self.rows]
        self.assertEqual(sorted(ids), list(range(1, len(source) + 1)))
        for row in self.rows:
            self.assertEqual(row[:8], source[int(row[9]) - 1])


class MnistTests(unittest.TestCase):
    def test_variables(self):
        mat = read_mat(DATA / 'mnist_digits.mat')
        self.assertEqual({k: v[:2] for k, v in mat.items()}, {
            'XtrainDigits': (4000, 784), 'ytrainDigits': (4000, 1),
            'XvalDigits': (1000, 784), 'yvalDigits': (1000, 1),
            'XtestDigits': (1000, 784), 'ytestDigits': (1000, 1)})
        train_rows = {mat['XtrainDigits'][2][j::4000] for j in range(4000)}
        val_rows = {mat['XvalDigits'][2][j::1000] for j in range(1000)}
        self.assertEqual(len(train_rows & val_rows), 0, 'training and validation images overlap')
        for name in ('ytrainDigits', 'yvalDigits', 'ytestDigits'):
            labels = mat[name][2]
            self.assertTrue(set(labels) == set(range(10)))
            self.assertTrue(min(labels.count(d) for d in range(10)) > 0.07 * len(labels))


class RegenerationTests(unittest.TestCase):
    def test_bitwise_reproducible(self):
        with tempfile.TemporaryDirectory() as tmp:
            with_mnist = prepare_data.MNIST_ZIP.exists()
            prepare_data.build(tmp, with_mnist=with_mnist)
            names = ['wedge_2d.csv', 'seeds_lab.csv'] + (['mnist_digits.mat'] if with_mnist else [])
            for name in names:
                self.assertEqual((Path(tmp) / name).read_bytes(), (DATA / name).read_bytes(), name)


if __name__ == '__main__':
    unittest.main()
