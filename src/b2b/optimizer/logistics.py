from __future__ import annotations

from typing import Final

_INN_REGION_TO_ZONE: Final[dict[str, int]] = {
    **{r: 1 for r in ["77", "50", "40", "33", "62", "71", "67", "69", "76", "37",
                       "44", "57", "32", "46", "52", "36"]},
    **{r: 2 for r in ["78", "47", "10", "11", "29", "35", "60", "51", "83", "53"]},
    **{r: 3 for r in ["23", "61", "34", "01", "08", "26", "07", "05", "06",
                       "09", "15", "91", "92"]},
    **{r: 4 for r in ["02", "16", "13", "17", "21", "56", "58", "63", "64",
                       "18", "43", "12", "73"]},
    **{r: 5 for r in ["66", "74", "72", "45", "86", "89"]},
    **{r: 6 for r in ["55", "54", "42", "70", "38", "03", "04", "19",
                       "24", "75", "14", "49", "27", "65", "25", "41", "28",
                       "79", "87"]},
}

_ZONE_COST: Final[dict[tuple[int, int], float]] = {
    (1, 1): 0.00, (1, 2): 0.05, (1, 3): 0.10, (1, 4): 0.12, (1, 5): 0.20, (1, 6): 0.30,
    (2, 2): 0.00, (2, 3): 0.12, (2, 4): 0.10, (2, 5): 0.18, (2, 6): 0.28,
    (3, 3): 0.00, (3, 4): 0.10, (3, 5): 0.22, (3, 6): 0.35,
    (4, 4): 0.00, (4, 5): 0.10, (4, 6): 0.20,
    (5, 5): 0.00, (5, 6): 0.12,
    (6, 6): 0.00,
}

_DEFAULT_ZONE = 4
_DEFAULT_COST = 0.15


def inn_to_zone(inn: str) -> int:
    prefix = str(inn).strip()[:2]
    return _INN_REGION_TO_ZONE.get(prefix, _DEFAULT_ZONE)


def logistics_cost(supplier_inn: str, buyer_inn: str) -> float:
    sz = inn_to_zone(supplier_inn)
    bz = inn_to_zone(buyer_inn)
    key = (min(sz, bz), max(sz, bz))
    return _ZONE_COST.get(key, _DEFAULT_COST)
