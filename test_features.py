"""Comprobación del extractor con una URL contada a mano. Uso: python test_features.py"""
from features import FEATURES, extraer, entropia

f = extraer("http://login.cuenta.pago-ejemplo.xyz/verificar.php?id=8841")
esperado = {
    "url_length": 58, "number_of_dots_in_url": 4, "number_of_digits_in_url": 4,
    "number_of_special_char_in_url": 11,  # : / / . . . - / . ? =
    "number_of_hyphens_in_url": 1, "number_of_underline_in_url": 0,
    "number_of_slash_in_url": 3, "number_of_questionmark_in_url": 1,
    "number_of_equal_in_url": 1, "number_of_at_in_url": 0, "domain_length": 29,
    "having_digits_in_domain": 1, "number_of_subdomains": 3, "path_length": 1, "having_query": 1,
}
for k, v in esperado.items():
    assert f[k] == v, f"{k}: {f[k]} != {v}"
assert list(f) == FEATURES
# Relaciones que cumple el 95 % de las filas del dataset de Tamal.
assert f["number_of_slash_in_url"] - f["path_length"] == 2
assert entropia("aabb") == 1.0 and entropia("") == 0.0
print("OK: extractor verificado")
