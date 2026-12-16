"""Versioned lexical FQDN representation; no source or DNS metadata in features."""

import math
from functools import lru_cache

import idna
import numpy as np

from dga.features import VOWELS, Features, char_kind

BASE = (
    'length', 'digit_ratio', 'vowel_ratio', 'consonant_ratio', 'unique_ratio',
    'hyphen_ratio', 'entropy', 'renyi_3', 'min_entropy', 'index_coincidence',
    'max_vowel_run', 'max_consonant_run', 'type_transitions', 'conditional_entropy',
    'nll_0_2', 'nll_1_2', 'nll_0_3', 'nll_1_3', 'hex_ratio', 'is_label_idn',
    'unicode_script_count', 'prefix_suffix_entropy_diff', 'prefix_suffix_nll_diff',
    'llr_2', 'llr_3',
)
CLEAN = tuple(c for c in BASE if c != 'is_label_idn')
AGG_BASE = ('length', 'digit_ratio', 'vowel_ratio', 'unique_ratio', 'hyphen_ratio',
            'entropy', 'hex_ratio', 'llr_2', 'llr_3', 'nll_0_3', 'nll_1_3')
AGG = tuple(f'all_{stat}__{c}' for c in AGG_BASE for stat in ('min', 'max', 'mean'))
EXTRA = ('digit_position_mean', 'longest_hex_run_ratio', 'digit_position_std',
         'prefix_suffix_consonant_diff', 'prefix_suffix_vowel_diff',
         'prefix_digit_ratio', 'adjacent_repeat_ratio', 'suffix_digit_length',
         'digit_letter_transition_ratio', 'prefix_suffix_digit_diff',
         'prefix_digit_length',
         'is_hex_only', 'is_hash_length_like', 'has_numeric_suffix',
         'has_mixed_identifier_segments')
OLD = tuple('old__' + c for c in BASE)
COLUMNS = OLD + BASE + AGG + EXTRA
CANDIDATES = CLEAN + AGG + EXTRA


def positional(text):
    """Existing v45 positional definitions, plus support-gated machine flags."""
    n = len(text)
    digits = [i / max(n - 1, 1) for i, c in enumerate(text) if c.isdigit()]
    left, right = text[:n // 2], text[-(n // 2):]
    if n == 1:
        left = right = text

    def ratio(value, predicate):
        return sum(predicate(c) for c in value) / max(len(value), 1)

    def edge(value):
        return next((i for i, c in enumerate(value) if not c.isdigit()), len(value))

    def diff(predicate):
        return ratio(left, predicate) - ratio(right, predicate)

    run = longest = 0
    for c in text:
        run = run + 1 if c in '0123456789abcdef' else 0
        longest = max(longest, run)
    is_hex = longest == n
    seg = text.split('-')
    return (
        float(np.mean(digits)) if digits else math.nan, longest / n,
        float(np.std(digits)) if digits else math.nan,
        diff(lambda c: char_kind(c) == 2), diff(lambda c: c in VOWELS),
        ratio(left, str.isdigit),
        sum(a == b for a, b in zip(text, text[1:])) / max(n - 1, 1),
        edge(text[::-1]),
        sum((a.isdigit() and b.isalpha()) or (a.isalpha() and b.isdigit())
            for a, b in zip(text, text[1:])) / max(n - 1, 1),
        diff(str.isdigit), edge(text), int(is_hex),
        int(is_hex and n in (16, 20, 32, 40, 56, 64)), int(text[-1].isdigit()),
        int(any(t.isalpha() for t in seg) and any(
            any(c.isdigit() for c in t) for t in seg)),
    )


def label_features(features, label, text):
    base = features.base(text)
    base.update(features.extended_label(text, label, base))
    return tuple(base[c] for c in BASE)


def aggregate(rows):
    """Apex has exactly one observed label, never a fabricated missing subdomain."""
    result = []
    for i in range(len(AGG_BASE)):
        values = [r[i] for r in rows if math.isfinite(r[i])]
        if values:
            result.extend((min(values), max(values), sum(values) / len(values)))
        else:
            result.extend((math.nan,) * 3)
    return tuple(result)


class Extractor:
    def __init__(self, parser, old_state, new_state):
        self.parser = parser
        self.old = Features.restore(parser, old_state)
        self.new = Features.restore(parser, new_state)
        # Per-extractor bounded caches; labels are never learned from these caches.
        self.old_label = lru_cache(maxsize=16384)(
            lambda a, u: label_features(self.old, a, u))
        self.new_label = lru_cache(maxsize=16384)(
            lambda a, u: label_features(self.new, a, u))
        self.agg_indices = tuple(BASE.index(c) for c in AGG_BASE)

    def values(self, domain, columns=COLUMNS):
        if domain.status != 'ok':
            raise ValueError(f'Unsupported v46 domain: {domain.status}')
        wanted = set(columns)
        result = {}
        if wanted.intersection(OLD):
            result.update(zip(OLD, self.old_label(domain.label, domain.unicode_label),
                              strict=True))
        if wanted.intersection(BASE + AGG):
            base = self.new_label(domain.label, domain.unicode_label)
            result.update(zip(BASE, base, strict=True))
            if wanted.intersection(AGG):
                rows = [tuple(base[i] for i in self.agg_indices)]
                for label in domain.subdomains:
                    values = self.new_label(label, idna.decode(label))
                    rows.append(tuple(values[i] for i in self.agg_indices))
                result.update(zip(AGG, aggregate(rows), strict=True))
        if wanted.intersection(EXTRA):
            result.update(zip(EXTRA, positional(domain.unicode_label), strict=True))
        return tuple(result[c] for c in columns)

    def transform(self, names, columns):
        matrix = np.empty((len(names), len(columns)), dtype=np.float32)
        for i, name in enumerate(names):
            matrix[i] = self.values(self.parser.parse(name), columns)
        return matrix

    def clear(self):
        self.old_label.cache_clear()
        self.new_label.cache_clear()
        self.parser.parse.cache_clear()
