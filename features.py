"""Extractor de características léxicas de una URL.

Replica las definiciones del dataset de Tamal et al. (2024), deducidas del propio CSV
(el artículo no las detalla). Lo usan train.py y app.py, para que entrenamiento y
prototipo calculen exactamente igual.
"""
import math
from collections import Counter
from urllib.parse import urlparse

FEATURES = [
    "url_length", "number_of_dots_in_url", "number_of_digits_in_url",
    "number_of_special_char_in_url", "number_of_hyphens_in_url",
    "number_of_underline_in_url", "number_of_slash_in_url",
    "number_of_questionmark_in_url", "number_of_equal_in_url", "number_of_at_in_url",
    "domain_length", "having_digits_in_domain", "number_of_subdomains",
    "path_length", "having_query", "entropy_of_url", "entropy_of_domain",
]


def entropia(texto):
    """Entropía de Shannon (log2) de los caracteres del texto."""
    n = len(texto)
    return -sum(c / n * math.log2(c / n) for c in Counter(texto).values()) if n else 0.0


def extraer(url):
    p = urlparse(url)
    host = p.netloc
    digitos = sum(ch.isdigit() for ch in url)
    return {
        "url_length": len(url),
        "number_of_dots_in_url": url.count("."),
        "number_of_digits_in_url": digitos,
        "number_of_special_char_in_url": sum(not ch.isalnum() for ch in url),
        "number_of_hyphens_in_url": url.count("-"),
        "number_of_underline_in_url": url.count("_"),
        "number_of_slash_in_url": url.count("/"),
        "number_of_questionmark_in_url": url.count("?"),
        "number_of_equal_in_url": url.count("="),
        "number_of_at_in_url": url.count("@"),
        "domain_length": len(host),
        # En el dataset esta columna se calculó sobre la URL completa, no sobre el dominio.
        "having_digits_in_domain": int(digitos > 0),
        "number_of_subdomains": host.count("."),
        # En el dataset "path_length" cuenta las diagonales de la ruta, no sus caracteres.
        "path_length": p.path.count("/"),
        "having_query": int(bool(p.query)),
        "entropy_of_url": entropia(url),
        "entropy_of_domain": entropia(host),
    }
