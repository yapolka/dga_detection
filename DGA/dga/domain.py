"""Нормализация и разбор DNS-имён без внешних запросов."""

import ipaddress
import re
from dataclasses import dataclass
from functools import lru_cache

import idna

from dga.psl import PublicSuffixList


@dataclass(frozen=True, slots=True)
class Domain:
    """Хранить каноническое имя, компоненты и маршрут обработки."""

    fqdn: str
    label: str
    suffix: str
    registrable: str
    subdomains: tuple[str, ...]
    unicode_label: str
    is_idn: bool
    status: str


class DomainParser:
    """Разбирать FQDN и исторические одночастные записи."""

    def __init__(self, private_suffix: bool = True):
        """Создать парсер с заданной политикой private suffix."""
        self.psl = PublicSuffixList(private_suffix)

    @staticmethod
    def special(value: str, status: str) -> Domain:
        """Вернуть результат для имени вне области лексического детектора."""
        return Domain(value, "", "", "", (), "", False, status)

    @lru_cache(maxsize=16384)
    def parse(self, raw: str) -> Domain:
        """Привести имя к IDNA ASCII, проверить длины и выделить eTLD+1."""
        value = raw.strip().translate(str.maketrans("。．｡", "...")).removesuffix(".")
        try:
            ipaddress.ip_address(value)
        except ValueError:
            pass
        else:
            return self.special(value, "address")
        parts = value.split(".")
        service = any(part.startswith("_") for part in parts)
        try:
            labels = []
            for part in parts:
                if re.fullmatch(r"_[a-zA-Z0-9-]{1,62}", part):
                    labels.append(part.lower())
                else:
                    labels.append(idna.encode(part, uts46=True).decode("ascii"))
            fqdn = ".".join(labels)
            if len(fqdn) > 253:
                raise ValueError("Длина DNS-имени превышена")
        except (idna.IDNAError, ValueError):
            return self.special(value, "invalid")
        if fqdn.endswith((".in-addr.arpa", ".ip6.arpa")):
            return self.special(fqdn, "reverse_dns")
        suffix = self.psl.suffix(labels)
        is_idn = any(part.startswith("xn--") for part in labels)
        if service:
            return self.special(fqdn, "service")
        if len(labels) == 1:
            return Domain(
                fqdn, fqdn, "", "", (), idna.decode(fqdn), is_idn, "bare"
            )
        if not suffix:
            return self.special(fqdn, "unsupported")
        index = len(labels) - len(suffix.split(".")) - 1
        if index < 0:
            return self.special(fqdn, "public_suffix_only")
        label = labels[index]
        return Domain(
            fqdn,
            label,
            suffix,
            ".".join(labels[index:]),
            tuple(labels[:index]),
            idna.decode(label),
            is_idn,
            "ok",
        )
