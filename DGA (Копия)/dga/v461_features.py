"""Finite 2/3-gram scores with explicit boundary and short-label backoff."""

# ruff: noqa: E501
import math
from collections import Counter
from functools import lru_cache

import idna
import numpy as np

from dga.features import ALPHABET, Features, alphabet_text, grams

LANG = ('nll_0_2', 'nll_1_2', 'nll_0_3', 'nll_1_3', 'llr_2', 'llr_3',
        'prefix_suffix_nll_diff')
BOUNDARY = tuple('boundary__' + c for c in LANG)
BACKOFF = tuple('backoff__' + c for c in LANG)
AGG_LANG = ('llr_2', 'llr_3', 'nll_0_3', 'nll_1_3')
AGG_BOUNDARY = tuple(f'boundary_all_{s}__{c}' for c in AGG_LANG
                     for s in ('min', 'max', 'mean'))
REPAIR = BOUNDARY + BACKOFF + AGG_BOUNDARY


def tokens(text, order):
    if order not in (2, 3) or not text:
        raise ValueError('Nonempty label and order 2/3 required')
    return grams('^' * (order - 1) + alphabet_text(text) + '$', order)


class BoundaryModel:
    def __init__(self, counts=None):
        self.counts = Counter(counts or {})
        self.prefixes = Counter()
        for g, count in self.counts.items():
            self.prefixes[g[:-1]] += count

    def update(self, text, order):
        for g in tokens(text, order):
            self.counts[g] += 1
            self.prefixes[g[:-1]] += 1

    def nll(self, text, order):
        if not self.counts:
            raise ValueError('Empty boundary language model')
        # ^ is a context symbol only; $ is a predicted symbol.
        size = len(ALPHABET) + 1
        return sum(math.log2(self.prefixes[g[:-1]] + size)
                   - math.log2(self.counts[g] + 1)
                   for g in tokens(text, order)) / (len(alphabet_text(text)) + 1)


def fragments(text, prefix_length):
    # For short labels use two nonempty halves; singleton is compared to itself.
    if len(text) == 1:
        return text, text
    split = min(prefix_length, max(1, len(text) // 2)) if len(text) <= prefix_length else prefix_length
    return text[:split], text[split:]


class RepairExtractor:
    def __init__(self, parser, original, boundary):
        self.parser = parser
        self.original = Features.restore(parser, original)
        self.boundary = {k: BoundaryModel(v) for k, v in boundary['counts'].items()}
        self.prefix_length = self.original.prefix_length
        self.label = lru_cache(maxsize=16384)(self._label)

    def nll(self, text, target, order, backoff=False):
        if backoff:
            use_order = min(len(alphabet_text(text)), order)
            if use_order >= 2:
                value = self.original.nll(text, target, use_order)
                if math.isfinite(value):
                    return value
        return self.boundary[f'{target}_{order}'].nll(text, order)

    def _label(self, text, backoff):
        values = {f'nll_{t}_{n}': self.nll(text, t, n, backoff)
                  for n in (2, 3) for t in (0, 1)}
        for n in (2, 3):
            values[f'llr_{n}'] = values[f'nll_0_{n}'] - values[f'nll_1_{n}']
        a, b = fragments(text, self.prefix_length)
        values['prefix_suffix_nll_diff'] = self.nll(a, 0, 2, backoff) - self.nll(b, 0, 2, backoff)
        return tuple(values[k] for k in LANG)

    def values(self, domain, columns=REPAIR):
        if domain.status != 'ok':
            raise ValueError(f'Unsupported v461 domain: {domain.status}')
        wanted = set(columns)
        result = {}
        if wanted.intersection(BOUNDARY + AGG_BOUNDARY):
            base = self.label(domain.unicode_label, False)
            result.update(zip(BOUNDARY, base, strict=True))
            if wanted.intersection(AGG_BOUNDARY):
                rows = [base] + [self.label(idna.decode(s), False) for s in domain.subdomains]
                values = []
                for name in AGG_LANG:
                    a = [r[LANG.index(name)] for r in rows]
                    values.extend((min(a), max(a), sum(a) / len(a)))
                result.update(zip(AGG_BOUNDARY, values, strict=True))
        if wanted.intersection(BACKOFF):
            result.update(zip(BACKOFF, self.label(domain.unicode_label, True), strict=True))
        return tuple(result[c] for c in columns)

    def transform(self, names, columns):
        return np.asarray([self.values(self.parser.parse(n), columns) for n in names], dtype=np.float32)

    def clear(self):
        self.label.cache_clear()
        self.parser.parse.cache_clear()
