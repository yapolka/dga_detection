"""Детерминированное выделение public suffix по локальному PSL."""

from importlib.resources import files

import idna


class PublicSuffixList:
    """Поддерживать точные, wildcard и exception-правила PSL."""

    def __init__(self, include_private: bool = True):
        """Загрузить фиксированный список в ASCII-форме."""
        self.exact: set[str] = set()
        self.wildcard: set[str] = set()
        self.exceptions: set[str] = set()
        resource = files("dga").joinpath("resources/psl.dat")
        with resource.open(encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("//"):
                    continue
                section, rule = line.strip().split(" ", 1)
                if section == "P" and not include_private:
                    continue
                if rule.startswith("!"):
                    target, rule = self.exceptions, rule[1:]
                elif rule.startswith("*."):
                    target, rule = self.wildcard, rule[2:]
                else:
                    target = self.exact
                target.add(idna.encode(rule, uts46=True).decode("ascii"))

    def suffix(self, labels: list[str]) -> str:
        """Найти наиболее специфичное правило или вернуть пустую зону."""
        length = len(labels)
        best = 0
        for i in range(length):
            value = ".".join(labels[i:])
            if value in self.exceptions:
                return ".".join(labels[i + 1:])
            if value in self.exact:
                best = max(best, length - i)
            if i > 0 and value in self.wildcard:
                best = max(best, length - i + 1)
        return ".".join(labels[-best:]) if best else ""
