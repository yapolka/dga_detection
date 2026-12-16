"""F5_hpo_19: score-only, offline, one model, no deployment threshold."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from dga.domain import DomainParser
from dga.v46_features import COLUMNS, Extractor
from dga.v461_features import REPAIR, RepairExtractor

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class Detector:
    def __init__(self):
        self.manifest = read(ROOT / 'model/manifest.json')
        for path, digest in read(ROOT / 'model/checksums.json').items():
            if sha(ROOT / path) != digest:
                raise ValueError(f'Checksum mismatch: {path}')
        for package, expected in self.manifest['versions'].items():
            if version(package) != expected:
                raise ValueError(f'Incompatible {package}: expected {expected}')
        self.columns = self.manifest['columns']
        self.parser = DomainParser(True)
        state = read(ROOT / 'model/language.json')
        self.base = Extractor(self.parser, read(ROOT / 'model/old_feature_state.json'), state)
        self.repair = RepairExtractor(self.parser, state, read(ROOT / 'model/boundary.json'))
        self.model = XGBClassifier(n_jobs=4)
        self.model.load_model(str(ROOT / 'model/model.json'))
        self.model.set_params(n_jobs=4)
        if self.model.get_booster().feature_names != self.columns:
            raise ValueError('Model feature names/order mismatch')

    def transform(self, names):
        old = [c for c in self.columns if c in COLUMNS]
        new = [c for c in self.columns if c in REPAIR]
        vals = dict(zip(old, self.base.transform(names, old).T, strict=True))
        vals.update(zip(new, self.repair.transform(names, new).T, strict=True))
        x = np.column_stack([vals[c] for c in self.columns])
        if x.dtype != np.float32 or np.isinf(x).any():
            raise ValueError('Invalid feature matrix')
        return x

    def predict(self, names):
        result = []
        valid = []
        for name in names:
            p = self.parser.parse(name)
            result.append({'domain': name, 'status': p.status, 'score': None})
            if p.status == 'ok':
                valid.append(len(result)-1)
        if valid:
            x = self.transform([names[i] for i in valid])
            scores = self.model.predict_proba(pd.DataFrame(x, columns=self.columns))[:,1]
            if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ValueError('Invalid score')
            for i, score in zip(valid, scores, strict=True):
                result[i]['score'] = float(score)
        return result

    def verify(self):
        golden = read(ROOT / 'model/golden.json')
        actual = self.predict(golden['domains'])
        np.testing.assert_array_equal([x['score'] for x in actual], golden['scores'])
        if self.predict(['127.0.0.1'])[0]['score'] is not None:
            raise ValueError('Invalid route')
        return {'status': 'PASS', 'model': self.manifest['name'], 'features': len(self.columns), 'probes': len(actual)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['verify', 'predict'])
    p.add_argument('--domain', action='append', default=[])
    a = p.parse_args()
    model = Detector()
    if a.command == 'verify':
        print(json.dumps(model.verify(), ensure_ascii=False))
    else:
        if not a.domain:
            p.error('provide --domain')
        print(json.dumps(model.predict(a.domain), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
