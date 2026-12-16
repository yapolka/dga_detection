"""Базовые и новые признаки, условные N-граммы и аудит корреляций."""

import math
import unicodedata
from collections import Counter
from pathlib import Path

import idna
import numpy as np
import pandas as pd

from dga.domain import DomainParser

ALPHABET = frozenset(
    "abcdefghijklmnopqrstuvwxyz0123456789-"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя?"
)
VOWELS = frozenset("aeiouаеёиоуыэюя")
ORDERS = (2, 3)
MISSING = float("nan")


def entropy(counts: Counter) -> float:
    """Вычислить энтропию Шеннона распределения в битах."""
    total = sum(counts.values())
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def grams(text: str, order: int):
    """Перечислить символьные N-граммы строки."""
    return (text[i:i + order] for i in range(len(text) - order + 1))


def alphabet_text(text: str) -> str:
    """Привести символы к фиксированному языковому алфавиту."""
    return "".join(c if c in ALPHABET else "?" for c in text.lower())


def char_kind(char: str) -> int:
    """Определить класс символа для статистики серий."""
    if char.isdigit():
        return 0
    if char in VOWELS:
        return 1
    if char.isalpha():
        return 2
    return 3


def runs(text: str) -> tuple[list[int], int]:
    """Найти максимальные серии типов символов и число переходов."""
    maximum = [0] * 4
    last = -1
    length = transitions = 0
    for char in text:
        kind = char_kind(char)
        transitions += int(last != -1 and kind != last)
        length = length + 1 if kind == last else 1
        maximum[kind] = max(maximum[kind], length)
        last = kind
    return maximum, transitions


def lexical(text: str) -> dict[str, float]:
    """Рассчитать базовые статистики основной метки без точных дублей."""
    counts = Counter(text)
    n = len(text)
    denom = max(n, 1)
    probabilities = [v / denom for v in counts.values()]
    bigrams = Counter(grams(text, 2))
    prefixes = Counter()
    for gram, count in bigrams.items():
        prefixes[gram[0]] += count
    maximum, transitions = runs(text)
    return {
        "length": n,
        "digit_ratio": sum(c.isdigit() for c in text) / denom,
        "vowel_ratio": sum(c in VOWELS for c in text) / denom,
        "consonant_ratio": sum(char_kind(c) == 2 for c in text) / denom,
        "unique_ratio": len(counts) / denom,
        "hyphen_ratio": text.count("-") / denom,
        "entropy": entropy(counts),
        "renyi_half": 2 * math.log2(sum(math.sqrt(p) for p in probabilities))
        if n else 0,
        "renyi_2": -math.log2(sum(p * p for p in probabilities)) if n else 0,
        "renyi_3": -0.5 * math.log2(sum(p**3 for p in probabilities)) if n else 0,
        "min_entropy": -math.log2(max(probabilities)) if n else 0,
        "index_coincidence": sum(v * (v - 1) for v in counts.values())
        / max(n * (n - 1), 1),
        "max_digit_run": maximum[0],
        "max_vowel_run": maximum[1],
        "max_consonant_run": maximum[2],
        "type_transitions": transitions,
        "bigram_entropy": entropy(bigrams),
        "trigram_entropy": entropy(Counter(grams(text, 3))),
        "conditional_entropy": max(0.0, entropy(bigrams) - entropy(prefixes)),
    }


def scripts(text: str) -> int:
    """Оценить число письменностей по именам Unicode букв (приближённо)."""
    return len({
        unicodedata.name(c, "UNKNOWN").split()[0]
        for c in text if c.isalpha()
    })


class LanguageModel:
    """Условные вероятности N-грамм с лапласовским сглаживанием."""

    def __init__(self, counts: dict[str, int] | None = None):
        """Восстановить счётчики и префиксы языковой модели."""
        self.counts = Counter(counts or {})
        self.prefixes: Counter = Counter()
        for gram, count in self.counts.items():
            self.prefixes[gram[:-1]] += count

    def update(self, text: str, order: int):
        """Добавить статистику строки из выделенного языкового корпуса."""
        for gram in grams(alphabet_text(text), order):
            self.counts[gram] += 1
            self.prefixes[gram[:-1]] += 1

    def nll(self, text: str, order: int) -> float:
        """Вернуть условный NLL или NaN при отсутствии нужных N-грамм."""
        text = alphabet_text(text)
        n = len(text) - order + 1
        if n <= 0 or not self.counts:
            return MISSING
        size = len(ALPHABET)
        return sum(
            math.log2(self.prefixes[g[:-1]] + size)
            - math.log2(self.counts[g] + 1)
            for g in grams(text, order)
        ) / n


def load_words(path: str) -> set[str]:
    """Загрузить необязательный пользовательский словарь для сегментации."""
    if not path:
        return set()
    return {
        word.strip().lower()
        for word in Path(path).read_text(encoding="utf-8").splitlines()
        if len(word.strip()) >= 3 and word.strip().isalpha()
    }


def word_coverage(text: str, words: set[str]) -> tuple[float, float]:
    """Найти максимальное непересекающееся покрытие словарными словами."""
    if not words or not text:
        return MISSING, MISSING
    dp = [(0, 0)] * (len(text) + 1)
    for end in range(1, len(text) + 1):
        best = dp[end - 1]
        for start in range(end - 2):
            if text[start:end] in words:
                covered, count = dp[start]
                candidate = (covered + end - start, count + 1)
                if (candidate[0], -candidate[1]) > (best[0], -best[1]):
                    best = candidate
        dp[end] = best
    return dp[-1][0] / len(text), float(dp[-1][1])


class Features:
    """Единый вычислитель признаков для offline и inference."""

    def __init__(self, parser: DomainParser, cfg: dict):
        """Создать языковые модели и настроить расширенные признаки."""
        self.parser = parser
        self.prefix_length = cfg.get("prefix_length", 4)
        self._columns: dict[str, list[str]] = {}
        self.words = load_words(cfg.get("dictionary_path", ""))
        self.models = {
            f"{label}_{order}": LanguageModel()
            for label in (0, 1, "sub_legit") for order in ORDERS
        }

    def fit(self, frame: pd.DataFrame):
        """Обучить N-граммы только на изолированной language-выборке."""
        for raw, target in frame[["raw", "target"]].itertuples(index=False):
            domain = self.parser.parse(raw)
            for order in ORDERS:
                self.models[f"{target}_{order}"].update(domain.unicode_label, order)
                if target == 0:
                    for sub in domain.subdomains:
                        self.models[f"sub_legit_{order}"].update(
                            idna.decode(sub), order
                        )
        return self

    def nll(self, text: str, label: int | str, order: int) -> float:
        """Рассчитать языковую оценку для заданного корпуса."""
        return self.models[f"{label}_{order}"].nll(text, order)

    def base(self, text: str) -> dict[str, float]:
        """Вернуть базовые лексические и языковые признаки."""
        result = lexical(text)
        for order in ORDERS:
            for label in (0, 1):
                result[f"nll_{label}_{order}"] = self.nll(text, label, order)
        return result

    def extended_label(self, text: str, label: str, base: dict) -> dict:
        """Добавить признаки основной метки без зависимости от FQDN-формата."""
        prefix, suffix = text[:self.prefix_length], text[self.prefix_length:]
        coverage, count = word_coverage(text, self.words)
        result = {
            "hex_ratio": sum(c in "0123456789abcdef" for c in text) / max(len(text), 1),
            "is_label_idn": int(label.startswith("xn--")),
            "unicode_script_count": scripts(text),
            "prefix_suffix_entropy_diff": (
                entropy(Counter(prefix)) - entropy(Counter(suffix))
            ),
            "prefix_suffix_nll_diff": self.nll(prefix, 0, 2) - self.nll(suffix, 0, 2),
            "dictionary_coverage": coverage,
            "word_count": count,
        }
        for order in ORDERS:
            result[f"llr_{order}"] = base[f"nll_0_{order}"] - base[f"nll_1_{order}"]
        return result

    def components(self, domain) -> dict:
        """Посчитать структурные признаки и аномальность субдоменов."""
        subs = tuple(idna.decode(s) for s in domain.subdomains)
        stats = [lexical(s) for s in subs]
        scores = [self.nll(s, "sub_legit", 3) for s in subs]
        valid = [(i, s) for i, s in enumerate(scores) if math.isfinite(s)]
        return {
            "subdomain_count": len(subs),
            "fqdn_length": len(domain.fqdn),
            "is_fqdn_idn": int(domain.is_idn),
            "suffix_depth": len(domain.suffix.split(".")),
            "max_subdomain_length": max((len(s) for s in subs), default=0),
            "mean_subdomain_length": sum(map(len, subs)) / max(len(subs), 1),
            "max_subdomain_entropy": max((s["entropy"] for s in stats), default=0),
            "max_subdomain_digit_ratio": max(
                (s["digit_ratio"] for s in stats), default=0
            ),
            "max_subdomain_nll": max((s for _, s in valid), default=MISSING),
            "suspicious_label_position": max(valid, key=lambda x: x[1])[0]
            / max(len(subs) - 1, 1) if valid else MISSING,
            "subdomain_length_ratio": sum(map(len, subs)) / max(len(domain.label), 1),
        }

    def one(self, raw: str, mode: str) -> dict:
        """Извлечь признаки в стабильном порядке для выбранного режима."""
        domain = self.parser.parse(raw)
        if domain.status not in {"ok", "bare"}:
            raise ValueError(f"Имя не предназначено для ML: {domain.status}")
        result = self.base(domain.unicode_label)
        if mode in {"extended_label", "components"}:
            result.update(
                self.extended_label(domain.unicode_label, domain.label, result)
            )
        if mode == "components":
            if domain.status != "ok":
                raise ValueError("Компонентным признакам требуется FQDN")
            result.update(self.components(domain))
        if mode not in {"base", "extended_label", "components"}:
            raise ValueError(f"Неизвестный режим признаков: {mode}")
        return result

    def transform(self, values, mode: str) -> pd.DataFrame:
        """Построить плотную float32-матрицу без промежуточного списка словарей."""
        if mode not in self._columns:
            self._columns[mode] = list(self.one("example.net", mode))
        names = self._columns[mode]
        matrix = np.empty((len(values), len(names)), dtype=np.float32)
        for i, raw in enumerate(values):
            matrix[i] = tuple(self.one(raw, mode).values())
        return pd.DataFrame(matrix, columns=names)

    def export(self) -> dict:
        """Сохранить параметры и N-граммы для воспроизводимого inference."""
        return {
            "prefix_length": self.prefix_length,
            "alphabet": "".join(sorted(ALPHABET)),
            "dictionary_words": sorted(self.words),
            "language_counts": {
                key: dict(model.counts) for key, model in self.models.items()
            },
        }

    @classmethod
    def restore(cls, parser: DomainParser, manifest: dict):
        """Восстановить вычислитель из экспортированных статистик."""
        if manifest["alphabet"] != "".join(sorted(ALPHABET)):
            raise ValueError("Несовместимый алфавит N-грамм")
        obj = cls(parser, {"prefix_length": manifest["prefix_length"]})
        obj.words = set(manifest["dictionary_words"])
        obj.models = {
            key: LanguageModel(counts)
            for key, counts in manifest["language_counts"].items()
        }
        return obj


def correlation(frame: pd.DataFrame, limit: float) -> dict:
    """Найти Pearson/Spearman-пары и константы на train без test."""
    result = {"sample_rows": len(frame)}
    for method in ("pearson", "spearman"):
        matrix = frame.corr(method=method)
        result[method] = [
            {"a": a, "b": b, "r": float(matrix.loc[a, b]),
             "joint_rows": int(frame[[a, b]].dropna().shape[0])}
            for i, a in enumerate(matrix.columns) for b in matrix.columns[i + 1:]
            if abs(matrix.loc[a, b]) >= limit
        ]
    result["constant"] = [c for c in frame if frame[c].nunique() <= 1]
    return result
