"""Read pinned ESA-ADB archives in their original observation order."""
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def frozen_spec(mission):
    return json.loads((PACKAGE_ROOT / 'config/frozen_esa.json').read_text())['missions'][mission]


class ESAArchive:
    def __init__(self, path, spec):
        self.path = Path(path).resolve()
        self.spec = spec
        self.root = Path(spec['archive_name']).stem

    @staticmethod
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def open(self, verified_identity=None):
        stream = self.path.open('rb')
        try:
            self.verified_identity = self.identity(os.fstat(stream.fileno()))
            if verified_identity is None:
                checksum = file_digest(stream, 'sha256').hexdigest()
                if checksum != self.spec['archive_sha256']:
                    raise ValueError(f'Archive SHA-256 mismatch for {self.path.name}. Download ESA v2 from the documented DOI.')
                if self.verified_identity != self.identity(os.fstat(stream.fileno())):
                    raise ValueError(f'Archive changed during verification: {self.path.name}')
            elif self.verified_identity != verified_identity:
                raise ValueError(f'Archive changed after parent verification: {self.path.name}')
            self.archive = ZipFile(stream)
        except BaseException:
            stream.close()
            raise
        self.stream = stream
        return self

    def __enter__(self):
        return self.open()

    def __exit__(self, *_):
        self.archive.close()
        self.stream.close()

    def member(self, relative):
        name = f'{self.root}/{relative}'
        if self.identity(os.fstat(self.stream.fileno())) != self.verified_identity:
            raise ValueError(f'Archive changed after verification: {self.path.name}')
        try:
            return self.archive.read(name)
        except NotImplementedError:
            if self.identity(self.path.stat()) != self.verified_identity:
                raise ValueError(f'Archive path changed after verification: {self.path.name}')
            return subprocess.check_output(['unzip', '-p', str(self.path), name])

    def channel(self, name):
        with ZipFile(BytesIO(self.member(f'channels/{name}.zip'))) as inner:
            files = [entry for entry in inner.infolist() if not entry.is_dir()]
            if len(files) != 1:
                raise ValueError(f'Expected one telemetry file for {name}')
            with inner.open(files[0]) as stream:
                data = pd.read_pickle(stream)
        times = pd.to_datetime(data.index, utc=True).astype('datetime64[ns, UTC]').asi8
        return checked_channel(times, data[name].to_numpy(), name)

    def labels(self):
        labels = pd.read_csv(BytesIO(self.member('labels.csv')))
        for key in ('StartTime', 'EndTime'):
            labels[key] = pd.to_datetime(labels[key], utc=True).dt.tz_localize(None).astype('datetime64[ns]')
        return labels


def checked_channel(times, values, name):
    times = np.ascontiguousarray(times, dtype=np.int64)
    with np.errstate(over='ignore', invalid='ignore'):
        values = np.ascontiguousarray(values, dtype=np.float32)
    if (times.ndim != 1 or values.shape != times.shape or not len(times)
            or times[0] == np.iinfo(np.int64).min or times[-1] == np.iinfo(np.int64).max
            or np.any(times[1:] < times[:-1]) or not np.isfinite(values).all()):
        raise ValueError(f'{name}: expected finite values in nondecreasing channel timestamp order')
    return times, values

