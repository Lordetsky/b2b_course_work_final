from __future__ import annotations

import json
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from .procurement_copilot import (
    ProcurementStrategyEngine,
    normalize_supplier_offers,
    parse_user_query_rules,
)
from .procurement_models import (
    CopilotExplanation,
    ParsedProcurementRequest,
    ProcurementAllocation,
    ProcurementItem,
    ProcurementPlan,
    SupplierOffer,
)
from .retrieval_service import DATA_SOURCE_DEMO, build_source_snapshot
from .scoring import matching_mode_weights, strategy_weights
from .text_utils import normalize_text as _normalize_text
from .text_utils import safe_float_or_none

logger = logging.getLogger(__name__)


STRATEGY_LABELS = {
    "balanced": "Balanced strategy",
    "cheapest": "Lowest total cost",
    "fastest": "Fastest delivery",
    "highest_quality": "Highest quality",
    "split_strategy": "Split across multiple suppliers",
}

MATCHING_MODE_LABELS = {
    "semantic": "Semantic matching",
    "keyword": "Keyword matching",
    "history": "Historical analogs",
    "mixed": "Mixed ranking: text plus history",
    "popular": "Popular suppliers",
}

QUALITY_TIER_TO_THRESHOLD = {
    "budget": "low",
    "standard": "medium",
    "premium": "high",
    "low": "low",
    "medium": "medium",
    "high": "high",
}

PROJECT_TYPE_PATTERNS = {
    "residential_complex": ["жил", "residential complex", "жк"],
    "industrial_construction": ["завод", "industrial", "производств"],
    "general_construction": ["стро", "construction", "объект"],
}

MAX_REQUEST_TEXT_LENGTH: int = 2000
MAX_ITEM_SEARCH_CATALOG_ROWS: int = 800


class RequestTooLongError(ValueError):
    pass

REGION_CONTEXT_PATTERN = re.compile(
    r"(?:в|во|по|in|to|delivery\s+to|deliver\s+to)\s+"
    r"(?P<region>[a-zа-яё][a-zа-яё\s().-]{1,80})",
    re.IGNORECASE,
)

REGION_ALIASES: dict[str, list[str]] = {
    "Москва": ["москва", "москве", "москву", "moscow"],
    "Московская область": ["московская область", "московской области", "подмосковье", "moscow region", "moscow oblast"],
    "Санкт-Петербург": ["санкт-петербург", "санкт петербург", "петербург", "питере", "спб", "saint petersburg", "st petersburg", "spb"],
    "Казань": ["казань", "казани", "казань", "kazan"],
    "Екатеринбург": ["екатеринбург", "екатеринбурге", "екатеринбург", "yekaterinburg", "ekaterinburg"],
    "Новосибирск": ["новосибирск", "новосибирске", "novosibirsk"],
    "Краснодарский край": ["краснодарский край", "краснодарском крае", "krasnodar krai"],
    "Краснодар": ["краснодар", "краснодаре", "krasnodar"],
    "Нижний Новгород": ["нижний новгород", "нижнем новгороде", "nizhny novgorod"],
    "Нижегородская область": ["нижегородская область", "нижегородской области", "nizhny novgorod oblast"],
    "Рязань": ["рязань", "рязани", "ryazan"],
    "Рязанская область": ["рязанская область", "рязанской области", "ryazan oblast"],
    "Тула": ["тула", "туле", "тулу", "tula"],
    "Тульская область": ["тульская область", "тульской области", "tula oblast"],
    "Амурская область": ["амурская область", "амурской области", "амур", "amur", "amur oblast"],
    "Алтайский край": ["алтайский край", "алтайском крае", "altai krai"],
    "Архангельская область": ["архангельская область", "архангельской области", "arkhangelsk oblast"],
    "Астраханская область": ["астраханская область", "астраханской области", "astrakhan oblast"],
    "Белгородская область": ["белгородская область", "белгородской области", "belgorod oblast"],
    "Владимирская область": ["владимирская область", "владимирской области", "vladimir oblast"],
    "Волгоградская область": ["волгоградская область", "волгоградской области", "volgograd oblast"],
    "Вологодская область": ["вологодская область", "вологодской области", "vologda oblast"],
    "Воронежская область": ["воронежская область", "воронежской области", "voronezh oblast"],
    "Забайкальский край": ["забайкальский край", "забайкальском крае", "zabaykalsky krai"],
    "Ивановская область": ["ивановская область", "ивановской области", "ivanovo oblast"],
    "Иркутская область": ["иркутская область", "иркутской области", "irkutsk oblast"],
    "Калининградская область": ["калининградская область", "калининградской области", "kaliningrad oblast"],
    "Калужская область": ["калужская область", "калужской области", "kaluga oblast"],
    "Камчатский край": ["камчатский край", "камчатском крае", "kamchatka krai"],
    "Кемеровская область - Кузбасс": ["кемеровская область", "кузбасс", "kemerovo oblast", "kuzbass"],
    "Кировская область": ["кировская область", "кировской области", "kirov oblast"],
    "Костромская область": ["костромская область", "костромской области", "kostroma oblast"],
    "Красноярский край": ["красноярский край", "красноярском крае", "krasnoyarsk krai"],
    "Курганская область": ["курганская область", "курганской области", "kurgan oblast"],
    "Курская область": ["курская область", "курской области", "kursk oblast"],
    "Липецкая область": ["липецкая область", "липецкой области", "lipetsk oblast"],
    "Магаданская область": ["магаданская область", "магаданской области", "magadan oblast"],
    "Мурманская область": ["мурманская область", "мурманской области", "murmansk oblast"],
    "Новгородская область": ["новгородская область", "новгородской области", "novgorod oblast"],
    "Новосибирская область": ["новосибирская область", "новосибирской области", "novosibirsk oblast"],
    "Омская область": ["омская область", "омской области", "omsk oblast"],
    "Оренбургская область": ["оренбургская область", "оренбургской области", "orenburg oblast"],
    "Орловская область": ["орловская область", "орловской области", "oryol oblast", "orel oblast"],
    "Пензенская область": ["пензенская область", "пензенской области", "penza oblast"],
    "Пермский край": ["пермский край", "пермском крае", "perm krai"],
    "Приморский край": ["приморский край", "приморском крае", "primorsky krai"],
    "Псковская область": ["псковская область", "псковской области", "pskov oblast"],
    "Республика Татарстан (Татарстан)": ["республика татарстан", "татарстан", "tatarstan"],
    "Республика Башкортостан": ["республика башкортостан", "башкортостан", "bashkortostan"],
    "Республика Бурятия": ["республика бурятия", "бурятия", "buryatia"],
    "Республика Дагестан": ["республика дагестан", "дагестан", "dagestan"],
    "Республика Карелия": ["республика карелия", "карелия", "karelia"],
    "Республика Коми": ["республика коми", "коми", "komi"],
    "Республика Крым": ["республика крым", "крым", "crimea"],
    "Республика Марий Эл": ["республика марий эл", "марий эл", "mari el"],
    "Республика Мордовия": ["республика мордовия", "мордовия", "mordovia"],
    "Республика Саха (Якутия)": ["республика саха", "якутия", "yakutia", "sakha"],
    "Ростовская область": ["ростовская область", "ростовской области", "rostov oblast"],
    "Самарская область": ["самарская область", "самарской области", "samara oblast"],
    "Саратовская область": ["саратовская область", "саратовской области", "saratov oblast"],
    "Сахалинская область": ["сахалинская область", "сахалинской области", "sakhalin oblast"],
    "Свердловская область": ["свердловская область", "свердловской области", "sverdlovsk oblast"],
    "Смоленская область": ["смоленская область", "смоленской области", "smolensk oblast"],
    "Ставропольский край": ["ставропольский край", "ставропольском крае", "stavropol krai"],
    "Тамбовская область": ["тамбовская область", "тамбовской области", "tambov oblast"],
    "Тверская область": ["тверская область", "тверской области", "tver oblast"],
    "Томская область": ["томская область", "томской области", "tomsk oblast"],
    "Тюменская область": ["тюменская область", "тюменской области", "tyumen oblast"],
    "Удмуртская Республика": ["удмуртская республика", "удмуртия", "udmurtia"],
    "Ульяновская область": ["ульяновская область", "ульяновской области", "ulyanovsk oblast"],
    "Хабаровский край": ["хабаровский край", "хабаровском крае", "khabarovsk krai"],
    "Челябинская область": ["челябинская область", "челябинской области", "chelyabinsk oblast"],
    "Чувашская Республика - Чувашия": ["чувашская республика", "чувашия", "chuvashia"],
    "Ярославская область": ["ярославская область", "ярославской области", "yaroslavl oblast"],
}

CYRILLIC_TO_LATIN = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "е": "e",
        "ё": "e",
        "ж": "zh",
        "з": "z",
        "и": "i",
        "й": "y",
        "к": "k",
        "л": "l",
        "м": "m",
        "н": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "kh",
        "ц": "ts",
        "ч": "ch",
        "ш": "sh",
        "щ": "shch",
        "ъ": "",
        "ы": "y",
        "ь": "",
        "э": "e",
        "ю": "yu",
        "я": "ya",
    }
)

ENGLISH_PLACE_ALIASES: dict[str, list[str]] = {
    "Нижний Новгород": ["nizhny novgorod", "nizhniy novgorod"],
    "Санкт-Петербург": ["saint petersburg", "st petersburg", "spb"],
    "Екатеринбург": ["yekaterinburg", "ekaterinburg"],
    "Рязань": ["ryazan"],
    "Татарстан": ["tatarstan"],
    "Башкортостан": ["bashkortostan", "bashkiria"],
    "Якутия": ["yakutia", "sakha"],
    "Чувашия": ["chuvashia"],
    "Марий Эл": ["mari el"],
    "Северная Осетия": ["north ossetia"],
    "Ханты-Мансийский автономный округ": ["khanty-mansi autonomous okrug", "khanty mansi", "yugra"],
    "Ямало-Ненецкий автономный округ": ["yamalo-nenets autonomous okrug", "yamalo nenets", "yamal"],
    "Еврейская автономная область": ["jewish autonomous oblast"],
}

RUSSIAN_REGION_SUBJECTS: list[tuple[str, str, list[str]]] = [
    ("Алтайский край", "Барнаул", ["altai krai", "barnaul"]),
    ("Амурская область", "Благовещенск", ["amur oblast", "amur", "blagoveshchensk"]),
    ("Архангельская область", "Архангельск", ["arkhangelsk oblast", "arkhangelsk"]),
    ("Астраханская область", "Астрахань", ["astrakhan oblast", "astrakhan"]),
    ("Белгородская область", "Белгород", ["belgorod oblast", "belgorod"]),
    ("Брянская область", "Брянск", ["bryansk oblast", "bryansk"]),
    ("Владимирская область", "Владимир", ["vladimir oblast", "vladimir"]),
    ("Волгоградская область", "Волгоград", ["volgograd oblast", "volgograd"]),
    ("Вологодская область", "Вологда", ["vologda oblast", "vologda"]),
    ("Воронежская область", "Воронеж", ["voronezh oblast", "voronezh"]),
    ("Донецкая Народная Республика", "Донецк", ["donetsk"]),
    ("Еврейская автономная область", "Биробиджан", ["jewish autonomous oblast", "birobidzhan"]),
    ("Забайкальский край", "Чита", ["zabaykalsky krai", "zabaikalsky krai", "chita"]),
    ("Запорожская область", "Мелитополь", ["zaporizhzhia oblast", "zaporozhye oblast", "melitopol"]),
    ("Ивановская область", "Иваново", ["ivanovo oblast", "ivanovo"]),
    ("Иркутская область", "Иркутск", ["irkutsk oblast", "irkutsk"]),
    ("Кабардино-Балкарская Республика", "Нальчик", ["kabardino-balkaria", "nalchik"]),
    ("Калининградская область", "Калининград", ["kaliningrad oblast", "kaliningrad"]),
    ("Калужская область", "Калуга", ["kaluga oblast", "kaluga"]),
    ("Камчатский край", "Петропавловск-Камчатский", ["kamchatka krai", "petropavlovsk-kamchatsky"]),
    ("Карачаево-Черкесская Республика", "Черкесск", ["karachay-cherkessia", "cherkessk"]),
    ("Кемеровская область - Кузбасс", "Кемерово", ["kemerovo oblast", "kuzbass", "kemerovo"]),
    ("Кировская область", "Киров", ["kirov oblast", "kirov"]),
    ("Костромская область", "Кострома", ["kostroma oblast", "kostroma"]),
    ("Краснодарский край", "Краснодар", ["krasnodar krai", "krasnodar"]),
    ("Красноярский край", "Красноярск", ["krasnoyarsk krai", "krasnoyarsk"]),
    ("Курганская область", "Курган", ["kurgan oblast", "kurgan"]),
    ("Курская область", "Курск", ["kursk oblast", "kursk"]),
    ("Ленинградская область", "Санкт-Петербург", ["leningrad oblast", "lenoblast"]),
    ("Липецкая область", "Липецк", ["lipetsk oblast", "lipetsk"]),
    ("Луганская Народная Республика", "Луганск", ["lugansk", "luhansk"]),
    ("Магаданская область", "Магадан", ["magadan oblast", "magadan"]),
    ("Москва", "Москва", ["moscow"]),
    ("Московская область", "Москва", ["moscow region", "moscow oblast", "podmoskovye"]),
    ("Мурманская область", "Мурманск", ["murmansk oblast", "murmansk"]),
    ("Ненецкий автономный округ", "Нарьян-Мар", ["nenets autonomous okrug", "naryan-mar"]),
    ("Нижегородская область", "Нижний Новгород", ["nizhny novgorod oblast", "nizhny novgorod"]),
    ("Новгородская область", "Великий Новгород", ["novgorod oblast", "veliky novgorod"]),
    ("Новосибирская область", "Новосибирск", ["novosibirsk oblast", "novosibirsk"]),
    ("Омская область", "Омск", ["omsk oblast", "omsk"]),
    ("Оренбургская область", "Оренбург", ["orenburg oblast", "orenburg"]),
    ("Орловская область", "Орел", ["oryol oblast", "orel oblast", "oryol", "orel"]),
    ("Пензенская область", "Пенза", ["penza oblast", "penza"]),
    ("Пермский край", "Пермь", ["perm krai", "perm"]),
    ("Приморский край", "Владивосток", ["primorsky krai", "vladivostok"]),
    ("Псковская область", "Псков", ["pskov oblast", "pskov"]),
    ("Республика Адыгея (Адыгея)", "Майкоп", ["adygea", "maykop"]),
    ("Республика Алтай", "Горно-Алтайск", ["altai republic", "gorno-altaysk"]),
    ("Республика Башкортостан", "Уфа", ["bashkortostan", "bashkiria", "ufa"]),
    ("Республика Бурятия", "Улан-Удэ", ["buryatia", "ulan-ude"]),
    ("Республика Дагестан", "Махачкала", ["dagestan", "makhachkala"]),
    ("Республика Ингушетия", "Магас", ["ingushetia", "magas"]),
    ("Республика Калмыкия", "Элиста", ["kalmykia", "elista"]),
    ("Республика Карелия", "Петрозаводск", ["karelia", "petrozavodsk"]),
    ("Республика Коми", "Сыктывкар", ["komi", "syktyvkar"]),
    ("Республика Крым", "Симферополь", ["crimea", "simferopol"]),
    ("Республика Марий Эл", "Йошкар-Ола", ["mari el", "yoshkar-ola"]),
    ("Республика Мордовия", "Саранск", ["mordovia", "saransk"]),
    ("Республика Саха (Якутия)", "Якутск", ["sakha", "yakutia", "yakutsk"]),
    ("Республика Северная Осетия-Алания", "Владикавказ", ["north ossetia", "vladikavkaz"]),
    ("Республика Татарстан (Татарстан)", "Казань", ["tatarstan", "kazan"]),
    ("Республика Тыва", "Кызыл", ["tuva", "tyva", "kyzyl"]),
    ("Республика Хакасия", "Абакан", ["khakassia", "abakan"]),
    ("Ростовская область", "Ростов-на-Дону", ["rostov oblast", "rostov-on-don", "rostov on don"]),
    ("Рязанская область", "Рязань", ["ryazan oblast", "ryazan"]),
    ("Самарская область", "Самара", ["samara oblast", "samara"]),
    ("Санкт-Петербург", "Санкт-Петербург", ["saint petersburg", "st petersburg", "spb"]),
    ("Саратовская область", "Саратов", ["saratov oblast", "saratov"]),
    ("Сахалинская область", "Южно-Сахалинск", ["sakhalin oblast", "yuzhno-sakhalinsk"]),
    ("Свердловская область", "Екатеринбург", ["sverdlovsk oblast", "yekaterinburg", "ekaterinburg"]),
    ("Севастополь", "Севастополь", ["sevastopol"]),
    ("Смоленская область", "Смоленск", ["smolensk oblast", "smolensk"]),
    ("Ставропольский край", "Ставрополь", ["stavropol krai", "stavropol"]),
    ("Тамбовская область", "Тамбов", ["tambov oblast", "tambov"]),
    ("Тверская область", "Тверь", ["tver oblast", "tver"]),
    ("Томская область", "Томск", ["tomsk oblast", "tomsk"]),
    ("Тульская область", "Тула", ["tula oblast", "tula"]),
    ("Тюменская область", "Тюмень", ["tyumen oblast", "tyumen"]),
    ("Удмуртская Республика", "Ижевск", ["udmurtia", "izhevsk"]),
    ("Ульяновская область", "Ульяновск", ["ulyanovsk oblast", "ulyanovsk"]),
    ("Хабаровский край", "Хабаровск", ["khabarovsk krai", "khabarovsk"]),
    ("Ханты-Мансийский автономный округ - Югра (Тюменская область)", "Ханты-Мансийск", ["khanty-mansi", "yugra"]),
    ("Херсонская область", "Геническ", ["kherson oblast", "kherson", "henichesk"]),
    ("Челябинская область", "Челябинск", ["chelyabinsk oblast", "chelyabinsk"]),
    ("Чеченская Республика", "Грозный", ["chechnya", "grozny"]),
    ("Чувашская Республика - Чувашия", "Чебоксары", ["chuvashia", "cheboksary"]),
    ("Чукотский автономный округ", "Анадырь", ["chukotka", "anadyr"]),
    ("Ямало-Ненецкий автономный округ", "Салехард", ["yamalo-nenets", "yamal", "salekhard"]),
    ("Ярославская область", "Ярославль", ["yaroslavl oblast", "yaroslavl"]),
]


def _ascii_transliterate(value: str) -> str:
    return _normalize_text(value).translate(CYRILLIC_TO_LATIN).replace("'", "")


def _russian_case_aliases(value: str) -> set[str]:
    text_l = _normalize_text(value)
    aliases = {text_l}
    if not text_l:
        return aliases
    aliases.add(text_l.replace("-", " "))
    aliases.add(text_l.replace("ё", "е"))
    if text_l.endswith("ая область"):
        aliases.add(text_l.replace("ая область", "ой области"))
        aliases.add(text_l.replace("ая область", "ую область"))
    if text_l.endswith("ская область"):
        aliases.add(text_l.replace("ская область", "скую область"))
    if text_l.endswith("ий край"):
        aliases.add(text_l.replace("ий край", "ом крае"))
    if text_l.endswith("ая республика"):
        aliases.add(text_l.replace("ая республика", "ой республике"))
    if text_l.endswith("ий автономный округ"):
        aliases.add(text_l.replace("ий автономный округ", "ом автономном округе"))
    if text_l.endswith("а"):
        aliases.add(text_l[:-1] + "е")
        aliases.add(text_l[:-1] + "у")
    elif text_l.endswith("ь"):
        aliases.add(text_l[:-1] + "и")
    elif text_l.endswith(("ск", "рг", "рд", "ов", "ин", "ан", "он", "ец", "ич", "од", "еж", "ай")):
        aliases.add(text_l + "е")
    elif re.search(r"[бвгджзклмнпрстфхцчшщ]$", text_l):
        aliases.add(text_l + "е")
    return {alias for alias in aliases if alias}


def _english_aliases(value: str) -> set[str]:
    text_l = _normalize_text(value)
    aliases = set(ENGLISH_PLACE_ALIASES.get(value, []))
    translit = _ascii_transliterate(value)
    if translit:
        aliases.add(translit)
        aliases.add(translit.replace("-", " "))
    if text_l.endswith("ская область") or text_l.endswith("цкая область") or text_l.endswith("ая область"):
        stem = re.sub(r"(ская|цкая|ая) область$", "", text_l).strip()
        stem_translit = _ascii_transliterate(stem)
        if stem_translit:
            aliases.add(f"{stem_translit} oblast")
            aliases.add(f"{stem_translit} region")
    if text_l.endswith("ский край") or text_l.endswith("ой край"):
        stem = re.sub(r"(ский|ой) край$", "", text_l).strip()
        stem_translit = _ascii_transliterate(stem)
        if stem_translit:
            aliases.add(f"{stem_translit} krai")
            aliases.add(f"{stem_translit} region")
    return {alias for alias in aliases if alias}


def _extend_region_aliases() -> None:
    explicit_city_canonicals = {_normalize_text(canonical) for canonical in REGION_ALIASES}
    for canonical, capital, aliases in RUSSIAN_REGION_SUBJECTS:
        bucket = REGION_ALIASES.setdefault(canonical, [])
        has_explicit_capital = _normalize_text(capital) != _normalize_text(canonical) and _normalize_text(capital) in explicit_city_canonicals
        capital_aliases = _russian_case_aliases(capital) | _english_aliases(capital)
        generated: set[str] = set(aliases)
        if has_explicit_capital:
            generated = {alias for alias in generated if _normalize_text(alias) not in {_normalize_text(item) for item in capital_aliases}}
        generated.update(_russian_case_aliases(canonical))
        generated.update(_english_aliases(canonical))
        if not has_explicit_capital:
            generated.update(capital_aliases)
        for alias in sorted(generated):
            if alias and alias not in bucket:
                bucket.append(alias)


_extend_region_aliases()

REGION_ALIAS_TO_CANONICAL: dict[str, str] = {
    _normalize_text(alias): canonical
    for canonical, aliases in REGION_ALIASES.items()
    for alias in aliases + [canonical]
}
REGION_ALIAS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"(?<![a-zа-яё]){re.escape(token)}(?![a-zа-яё])"), canonical)
    for token, canonical in sorted(REGION_ALIAS_TO_CANONICAL.items(), key=lambda item: len(item[0]), reverse=True)
]


def _known_region_from_text(value: str | None) -> str | None:
    text_l = _normalize_text(value)
    if not text_l:
        return None
    direct = REGION_ALIAS_TO_CANONICAL.get(text_l)
    if direct:
        return direct
    for pattern, canonical in REGION_ALIAS_PATTERNS:
        if pattern.search(text_l):
            return canonical
    return None


REGION_LOGISTICS_ZONES: dict[str, str] = {
    "москва": "central",
    "московская область": "central",
    "тула": "central",
    "тульская область": "central",
    "рязань": "central",
    "рязанская область": "central",
    "нижегородская область": "volga",
    "нижний новгород": "volga",
    "томская область": "siberia",
    "томск": "siberia",
    "новосибирская область": "siberia",
    "новосибирск": "siberia",
    "кемеровская область - кузбасс": "siberia",
    "красноярский край": "siberia",
    "приморский край": "far_east",
    "владивосток": "far_east",
    "магаданская область": "far_east",
    "магадан": "far_east",
    "санкт-петербург": "northwest",
    "ленинградская область": "northwest",
}


def _region_zone(value: Any) -> str | None:
    canonical = _known_region_from_text(str(value or ""))
    key = _normalize_text(canonical or value)
    return REGION_LOGISTICS_ZONES.get(key)


def _region_fit_value(requested_region: str | None, offer_region: Any) -> float:
    requested = _known_region_from_text(requested_region) or str(requested_region or "").strip()
    offered = _known_region_from_text(str(offer_region or "")) or str(offer_region or "").strip()
    requested_l = _normalize_text(requested)
    offered_l = _normalize_text(offered)
    if not requested_l:
        return 0.55
    if requested_l and offered_l and requested_l == offered_l:
        return 1.0
    requested_zone = _region_zone(requested_l)
    offered_zone = _region_zone(offered_l)
    if requested_zone and offered_zone and requested_zone == offered_zone:
        return 0.78
    if not offered_l:
        return 0.35
    return 0.12


def _fallback_region_candidate(value: str | None) -> str | None:
    cleaned = re.sub(r"\s+", " ", str(value or "").strip(" ,.;:!?()"))
    text_l = _normalize_text(cleaned)
    if not text_l or len(text_l) < 2 or re.search(r"\d", text_l):
        return None
    blocked_tokens = {
        "and",
        "or",
        "less",
        "than",
        "under",
        "budget",
        "spend",
        "want",
        "need",
        "days",
        "day",
        "rubles",
        "rub",
        "quality",
        "concrete",
        "bricks",
        "brick",
        "tons",
        "ton",
        "pieces",
        "шт",
        "дней",
        "дня",
        "день",
        "бюджет",
        "меньше",
        "потратить",
        "бетон",
        "кирпич",
        "кирпичей",
    }
    words = set(re.findall(r"[a-zа-яё]+", text_l))
    if not words or words & blocked_tokens:
        return None
    if re.fullmatch(r"[a-z][a-z\s.-]{1,40}", cleaned, flags=re.IGNORECASE):
        return " ".join(part.capitalize() if part else part for part in re.split(r"(\s+|-)", cleaned))
    if re.fullmatch(r"[а-яё][а-яё\s.-]{1,40}", text_l, flags=re.IGNORECASE):
        return " ".join(part.capitalize() if part and part not in {"-", " "} else part for part in re.split(r"(\s+|-)", text_l))
    return None

BUDGET_PATTERN = re.compile(
    r"(?:бюджет|budget|spend|потратить|стоимость|less\s+than|under|up\s+to|не\s+более|меньше)"
    r"[^\d]{0,30}(?P<amount>\d[\d\s.,]*)\s*"
    r"(?P<multiplier>million|mln|m|млн|миллион(?:а|ов)?)?\s*"
    r"(?P<currency>rubles?|roubles?|rub|rur|₽|руб(?:\.|лей|ля|ль)?)?",
    re.IGNORECASE,
)
BUDGET_TRAILING_PATTERN = re.compile(
    r"(?:за|for)\s+(?P<amount>\d[\d\s.,]*)\s*"
    r"(?P<multiplier>million|mln|m|млн|миллион(?:а|ов)?)?\s*"
    r"(?P<currency>rubles?|roubles?|rub|rur|₽|руб(?:\.|лей|ля|ль)?)?"
    r"\s*(?:$|[,.;!?])",
    re.IGNORECASE,
)
DEADLINE_PATTERN = re.compile(
    r"(?:до|deadline|срок|within|in|за|need\s+in|deliver(?:y)?\s+within)[^\d]{0,15}"
    r"(\d{1,3})\s*(?:дн|day|days|день|дня|дней)",
    re.IGNORECASE,
)
REBAR_PATTERN = re.compile(
    r"(?:арматур[аыуы]?|rebar)[^,.;\n]{0,40}?(\d[\d\s.,]{0,24})\s*(?:тонн|тонны|тонну|тонна|т|tons?)|(\d[\d\s.,]{0,24})\s*(?:тонн|тонны|тонну|тонна|т|tons?)\s+(?:арматур[аыуы]?|rebar)",
    re.IGNORECASE,
)
REBAR_QUANTITY_PATTERN = re.compile(
    r"(?:арматур[аыуы]?|rebar)[^,.;\n]{0,40}?"
    r"(?P<amount_after>\d[\d\s.,]{0,24})\s*(?P<unit_after>тонн|тонны|тонну|тонна|т|tons?|kg|кг)"
    r"|(?P<amount_before>\d[\d\s.,]{0,24})\s*(?P<unit_before>тонн|тонны|тонну|тонна|т|tons?|kg|кг)\s+"
    r"(?:арматур[аыуы]?|rebar)",
    re.IGNORECASE,
)
BRICK_PATTERN = re.compile(
    r"(\d[\d\s.,]{0,24})\s*(?:штук|шт|pieces?|pcs?)?\s+(?:кирпич(?:ей|и)?|brick[s]?)"
    r"|(?:кирпич(?:ей|и)?|brick[s]?)[^,.;\n]{0,40}?(\d[\d\s.,]{0,24})\s*(?:штук|шт|pieces?|pcs)",
    re.IGNORECASE,
)

MATERIAL_TYPE_SEARCH_TERMS: dict[str, list[str]] = {
    "brick": [
        "brick",
        "bricks",
        "кирпич",
        "кирпичи",
        "кирпичей",
        "керамический кирпич",
        "ceramic brick",
        "рядовой кирпич",
        "облицовочный кирпич",
    ],
    "rebar": [
        "rebar",
        "арматура",
        "арматурная сталь",
        "steel rebar",
        "a500",
        "a500c",
        "стержень",
    ],
    "cement": [
        "cement",
        "портландцемент",
        "цемент",
        "цемента",
        "цемент м400",
        "цемент м500",
    ],
}

USE_CASE_SEARCH_TERMS: dict[str, list[str]] = {
    "general": ["general construction", "bulk supply", "массовая поставка"],
    "internal_walls": ["internal walls", "внутренние стены", "перегородки", "рядовой кирпич"],
    "facade": ["facade", "облицовка", "облицовочный", "наружные работы", "facing brick"],
    "load_bearing": ["несущие стены", "load bearing", "повышенная прочность"],
    "construction_frame": ["каркас", "frame", "армирование", "reinforcement"],
    "dry_mix": ["dry mix", "сухая смесь", "цементный раствор", "строительные смеси"],
    "wood_structures": ["wood frame", "опалубка", "обрешетка", "стропила"],
}

QUALITY_TIER_SEARCH_TERMS: dict[str, list[str]] = {
    "budget": ["budget", "эконом", "бюджетный", "lower-cost"],
    "standard": ["standard", "обычный", "standard quality"],
    "premium": ["premium", "высокое качество", "морозостойкий", "certified"],
}

CONSTRUCTION_MATERIAL_SPECS: dict[str, dict[str, Any]] = {
    "rebar": {
        "item_name": "rebar",
        "unit": "т",
        "aliases": ["арматура", "арматуры", "арматурная сталь", "rebar", "steel rebar"],
        "materials": ["сталь", "steel", "rebar"],
        "product_types": ["арматура", "rebar", "steel rebar"],
        "use_case": "construction_frame",
        "search_terms": ["армирование", "каркас", "reinforcement", "a500", "a500c"],
    },
    "brick": {
        "item_name": "bricks",
        "unit": "шт",
        "aliases": ["кирпич", "кирпичи", "кирпичей", "brick", "bricks"],
        "materials": ["керамика", "ceramic", "brick"],
        "product_types": ["кирпич", "brick", "ceramic brick"],
        "use_case": "general",
        "search_terms": ["кладка", "masonry", "керамический кирпич"],
    },
    "concrete": {
        "item_name": "concrete mix",
        "unit": "м³",
        "aliases": ["бетон", "бетона", "бетонная смесь", "concrete", "ready mix", "ready-mix"],
        "materials": ["бетон", "concrete"],
        "product_types": ["бетон", "concrete mix", "ready-mix concrete"],
        "use_case": "monolithic_construction",
        "search_terms": ["монолит", "фундамент", "плита", "m300", "m350", "b25", "b30"],
    },
    "cement": {
        "item_name": "cement",
        "unit": "т",
        "aliases": ["цемент", "цемента", "цементный порошок", "портландцемент", "cement", "portland cement"],
        "materials": ["цемент", "cement"],
        "product_types": ["цемент", "портландцемент", "cement", "portland cement"],
        "use_case": "dry_mix",
        "search_terms": ["мешки", "bags", "m400", "m500", "pc500", "сухая смесь"],
    },
    "lumber": {
        "item_name": "lumber boards",
        "unit": "м³",
        "aliases": ["доска", "доски", "досок", "пиломатериал", "пиломатериалы", "брус", "дерево", "древесина", "wood", "timber", "lumber", "board", "boards", "wooden boards"],
        "materials": ["дерево", "wood", "timber"],
        "product_types": ["доска", "пиломатериалы", "брус", "lumber", "timber"],
        "use_case": "wood_structures",
        "search_terms": ["обрешетка", "опалубка", "каркас", "сухая доска", "строганая доска"],
    },
    "metal": {
        "item_name": "metal products",
        "unit": "т",
        "aliases": ["металл", "металла", "металлопрокат", "сталь", "стального", "лист стальной", "металлические листы", "metal", "steel"],
        "materials": ["сталь", "металл", "steel"],
        "product_types": ["металлопрокат", "лист стальной", "metal products", "steel sheet"],
        "use_case": "metal_structures",
        "search_terms": ["лист", "профиль", "уголок", "швеллер", "оцинкованный", "09г2с"],
    },
    "pipe": {
        "item_name": "steel pipes",
        "unit": "м",
        "aliases": ["труба", "трубы", "труб", "профильная труба", "steel pipe", "pipe"],
        "materials": ["сталь", "металл", "steel"],
        "product_types": ["труба", "профильная труба", "steel pipe"],
        "use_case": "utility_networks",
        "search_terms": ["водоснабжение", "каркас", "профиль", "оцинкованная труба"],
    },
}

MATERIAL_ALIAS_TO_TYPE: dict[str, str] = {
    _normalize_text(alias): material_type
    for material_type, spec in CONSTRUCTION_MATERIAL_SPECS.items()
    for alias in spec["aliases"]
}

GENERIC_QUANTITY_MATERIAL_PATTERN = re.compile(
    r"(?P<before>\d[\d\s.,]{0,24})\s*"
    r"(?P<unit>м3|м\^3|м³|куб(?:\.|ов|а|ический метр|ических метров)?|тонн(?:ы|а|у)?|т|кг|"
    r"tons?|tonnes?|cubic\s+meters?|meters?|bags?|boards?|меш(?:ок|ка|ков)?|штук|штуки|штука|шт|pieces?|pcs?|м2|м\^2|м²|кв\.?\s*м|пог\.?\s*м|метров|метра|м)\s+"
    r"(?P<material_after>[a-zа-яё0-9 \-]{2,80})"
    r"|(?P<material_before>[a-zа-яё0-9 \-]{2,80}?)\s+"
    r"(?P<after>\d[\d\s.,]{0,24})\s*"
    r"(?P<unit_after>м3|м\^3|м³|куб(?:\.|ов|а|ический метр|ических метров)?|тонн(?:ы|а|у)?|т|кг|"
    r"tons?|tonnes?|meters?|штук|штуки|штука|шт|pieces?|pcs?|м2|м\^2|м²|кв\.?\s*м|пог\.?\s*м|метров|метра|м)",
    re.IGNORECASE,
)

QUANTITY_UNIT_PATTERN = re.compile(
    r"(?P<quantity>\d[\d\s.,]{0,24})\s*"
    r"(?P<unit>м3|м\^3|м³|куб(?:\.|ов|а|ический метр|ических метров)?|тонн(?:ы|а|у)?|т|кг|"
    r"tons?|tonnes?|cubic\s+meters?|meters?|bags?|boards?|меш(?:ок|ка|ков)?|штук|штуки|штука|шт|pieces?|pcs?|м2|м\^2|м²|кв\.?\s*м|пог\.?\s*м|метров|метра|м)",
    re.IGNORECASE,
)


def _safe_float(value: Any) -> float | None:
    return safe_float_or_none(value)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", _normalize_text(value).replace("ё", "е"))
    return slug.strip("_") or "item"


def _project_type(text: str) -> str | None:
    text_l = _normalize_text(text)
    for project_type, patterns in PROJECT_TYPE_PATTERNS.items():
        if any(pattern in text_l for pattern in patterns):
            return project_type
    return None


def _canonical_region(value: str | None) -> str | None:
    return _known_region_from_text(value) or (str(value).strip() if value else None)


def _extract_region(text: str, filters: dict[str, Any]) -> str | None:
    if filters.get("region"):
        return _canonical_region(str(filters["region"]).strip())
    text_l = _normalize_text(text or "")
    known = _known_region_from_text(text_l)
    if known:
        return known
    for match in REGION_CONTEXT_PATTERN.finditer(text or ""):
        candidate = re.split(
            r"\s+(?:in|within|за|до|and|и|budget|spend|less|under|deadline|срок)\b|[,.;!?]",
            match.group("region").strip(),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()
        canonical = _known_region_from_text(candidate)
        if canonical:
            return canonical
        fallback = _fallback_region_candidate(candidate)
        if fallback:
            return fallback
    return None


def _extract_budget(text: str, filters: dict[str, Any]) -> float | None:
    if filters.get("budget"):
        return _safe_float(filters.get("budget"))
    if filters.get("budget_max"):
        return _safe_float(filters.get("budget_max"))
    match = BUDGET_PATTERN.search(text or "")
    if not match:
        matches = list(BUDGET_TRAILING_PATTERN.finditer(text or ""))
        match = matches[-1] if matches else None
    if not match:
        return None
    amount = _safe_float(match.group("amount"))
    if amount is None:
        return None
    multiplier = _normalize_text(match.group("multiplier") or "")
    if multiplier in {"million", "mln", "m", "млн"} or multiplier.startswith("миллион"):
        amount *= 1_000_000
    return amount


def _extract_rebar_quantity_unit(text: str) -> tuple[float, str] | None:
    match = REBAR_QUANTITY_PATTERN.search(text or "")
    if not match:
        return None
    quantity = _safe_float(match.group("amount_after") or match.group("amount_before"))
    if quantity is None:
        return None
    unit = match.group("unit_after") or match.group("unit_before") or "т"
    return quantity, _normalize_unit_for_item(unit, "т")


def _extract_deadline(text: str, filters: dict[str, Any]) -> int | None:
    if filters.get("deadline_days") not in [None, ""]:
        return int(float(filters["deadline_days"]))
    match = DEADLINE_PATTERN.search(text or "")
    return int(match.group(1)) if match else None


def _parse_quantity(match: re.Match[str]) -> float | None:
    for group in match.groups():
        value = _safe_float(group)
        if value is not None:
            return value
    return None


def _extract_rebar_properties(text: str) -> dict[str, Any]:
    diameter_match = re.search(r"(\d{1,2})\s*мм", text, re.IGNORECASE)
    strength_match = re.search(r"(a\d{3}[a-zа-я]?)", text, re.IGNORECASE)
    props: dict[str, Any] = {}
    if diameter_match:
        props["diameter"] = f"{diameter_match.group(1)} мм"
    if strength_match:
        props["strength_class"] = strength_match.group(1).upper()
    return props


def _normalize_unit_for_item(unit: str, default: str) -> str:
    unit_l = _normalize_text(unit)
    if unit_l in {"м3", "м^3", "м³"} or unit_l.startswith("куб"):
        return "м³"
    if unit_l in {"cubic meter", "cubic meters"}:
        return "м³"
    if unit_l in {"м2", "м^2", "м²"} or "кв" in unit_l:
        return "м²"
    if "пог" in unit_l:
        return "пог.м"
    if unit_l.startswith("тон") or unit_l in {"т", "ton", "tons", "tonne", "tonnes"}:
        return "т"
    if unit_l in {"шт", "штук", "штуки", "штука", "piece", "pieces", "pc", "pcs"}:
        return "шт"
    if unit_l in {"board", "boards"}:
        return "шт"
    if unit_l in {"bag", "bags", "мешок", "мешка", "мешков"}:
        return "мешок"
    if unit_l in {"кг", "килограмм", "килограмма", "килограммов"}:
        return "кг"
    if unit_l in {"м", "метр", "метра", "метров", "meter", "meters"}:
        return "м"
    return unit_l or default


def _material_type_from_text(text: str) -> str | None:
    text_l = _normalize_text(text)
    best: tuple[int, str] | None = None
    for alias, material_type in MATERIAL_ALIAS_TO_TYPE.items():
        if alias and alias in text_l:
            score = len(alias)
            if best is None or score > best[0]:
                best = (score, material_type)
    return best[1] if best else None


def _quality_tier_from_text(text: str) -> str:
    text_l = _normalize_text(text)
    if any(token in text_l for token in ["бюджетн", "дешев", "эконом", "low-cost", "lower-cost"]):
        return "budget"
    if any(token in text_l for token in ["преми", "качеств", "сертифик", "мороз", "ответствен", "high quality"]):
        return "premium"
    return "standard"


def _use_case_from_text(text: str, material_type: str) -> str:
    text_l = _normalize_text(text)
    if any(token in text_l for token in ["фасад", "облицов", "наружн"]):
        return "facade"
    if any(token in text_l for token in ["внутрен", "перегород"]):
        return "internal_walls"
    if any(token in text_l for token in ["фундамент", "монолит", "плита", "перекрыт"]):
        return "monolithic_construction"
    if any(token in text_l for token in ["опалуб", "обрешет", "стропил", "каркас"]):
        return "wood_structures" if material_type == "lumber" else "construction_frame"
    return str(CONSTRUCTION_MATERIAL_SPECS.get(material_type, {}).get("use_case") or "general")


def _extract_generic_properties(text: str, material_type: str) -> dict[str, Any]:
    text_l = _normalize_text(text)
    props: dict[str, Any] = {}
    if material_type == "rebar":
        props.update(_extract_rebar_properties(text))
    if material_type == "brick":
        strength_grade = re.search(r"(m\d{2,3})", text_l, re.IGNORECASE)
        frost_grade = re.search(r"(f\d{2,3})", text_l, re.IGNORECASE)
        if "мороз" in text_l or "frost" in text_l:
            props["frost_resistance"] = frost_grade.group(1).upper() if frost_grade else "required"
        if strength_grade:
            props["strength_grade"] = strength_grade.group(1).upper()
    if material_type == "concrete":
        concrete_grade = re.search(r"(?<![a-zа-я])(b\d{2,3}|в\d{2,3}|m\d{2,4}|м\d{2,4})(?![a-zа-я])", text_l, re.IGNORECASE)
        if concrete_grade:
            props["strength_grade"] = concrete_grade.group(1).upper().replace("М", "M").replace("В", "B")
        if any(token in text_l for token in ["мороз", "frost"]):
            props["frost_resistance"] = "required"
    if material_type == "lumber":
        if any(token in text_l for token in ["сух", "камерн"]):
            props["drying"] = "kiln_dried"
        size_match = re.search(r"(\d{2,3})\s*[xх]\s*(\d{2,3})", text_l)
        if size_match:
            props["section"] = f"{size_match.group(1)}x{size_match.group(2)}"
    if material_type in {"metal", "pipe"}:
        grade_match = re.search(r"(09г2с|ст3|aisi\s*304|aisi\s*316)", text_l, re.IGNORECASE)
        if grade_match:
            props["steel_grade"] = grade_match.group(1).upper().replace(" ", "")
        if any(token in text_l for token in ["оцинк", "galvanized"]):
            props["coating"] = "galvanized"
    return props


def _item_from_generic_match(material_type: str, match_text: str, quantity: float, unit: str, index: int) -> ProcurementItem:
    spec = CONSTRUCTION_MATERIAL_SPECS[material_type]
    quality_tier = _quality_tier_from_text(match_text)
    use_case = _use_case_from_text(match_text, material_type)
    item_name = str(spec["item_name"])
    if quality_tier == "budget":
        item_name = f"budget {item_name}"
    elif quality_tier == "premium":
        item_name = f"premium {item_name}"
    required_properties = _extract_generic_properties(match_text, material_type)
    missing_fields = []
    if material_type == "concrete" and "strength_grade" not in required_properties:
        missing_fields.append("concrete strength grade")
    if material_type == "lumber" and "section" not in required_properties:
        missing_fields.append("board section")
    return ProcurementItem(
        item_id=f"{material_type}_{index}",
        item_name=item_name,
        material_type=material_type,
        quantity=quantity,
        unit=_normalize_unit_for_item(unit, str(spec["unit"])),
        quality_tier=quality_tier,
        use_case=use_case,
        required_properties=required_properties,
        optional_properties={},
        priority="high" if quality_tier == "premium" else "medium",
        missing_fields=missing_fields,
    )


def _extract_generic_material_items(text: str) -> list[ProcurementItem]:
    chunks = [
        chunk.strip()
        for chunk in re.split(r"[.!?;\n]|,\s*|\s+(?:и|and)\s+", text or "", flags=re.IGNORECASE)
        if chunk.strip()
    ]
    items: list[ProcurementItem] = []
    seen: set[tuple[str, float, str, str]] = set()
    for chunk in chunks:
        material_type = _material_type_from_text(chunk)
        if material_type is None or material_type in {"brick", "rebar"}:
            continue
        for match in QUANTITY_UNIT_PATTERN.finditer(chunk):
            quantity = _safe_float(match.group("quantity"))
            if quantity is None:
                continue
            unit = _normalize_unit_for_item(match.group("unit"), str(CONSTRUCTION_MATERIAL_SPECS[material_type]["unit"]))
            key = (material_type, round(quantity, 6), unit, _use_case_from_text(chunk, material_type))
            if key in seen:
                continue
            seen.add(key)
            items.append(_item_from_generic_match(material_type, chunk, quantity, unit, len(items) + 1))
        if material_type == "lumber":
            for match in re.finditer(r"(\d[\d\s.,]*)\s+(?:wooden\s+boards?|boards?|дос(?:ка|ки|ок)|доск(?:а|и))\b", chunk, re.IGNORECASE):
                quantity = _safe_float(match.group(1))
                if quantity is None:
                    continue
                key = (material_type, round(quantity, 6), "шт", _use_case_from_text(chunk, material_type))
                if key in seen:
                    continue
                seen.add(key)
                items.append(_item_from_generic_match(material_type, chunk, quantity, "шт", len(items) + 1))
    return items


def _brick_item_from_match(match_text: str, quantity: float, index: int) -> ProcurementItem:
    text_l = _normalize_text(match_text)
    quality_tier = "standard"
    if any(token in text_l for token in ["бюджетн", "дешев", "эконом"]):
        quality_tier = "budget"
    if any(token in text_l for token in ["преми", "качеств", "облицов", "фасад"]):
        quality_tier = "premium"

    use_case = "general"
    if any(token in text_l for token in ["внутрен", "перегород"]):
        use_case = "internal_walls"
    if any(token in text_l for token in ["фасад", "облицов"]):
        use_case = "facade"
    if any(token in text_l for token in ["несущ", "load bearing"]):
        use_case = "load_bearing"

    required_properties: dict[str, Any] = {}
    if "мороз" in text_l or "frost" in text_l:
        required_properties["frost_resistance"] = "required"
    strength_grade = re.search(r"(m\d{2,3})", text_l, re.IGNORECASE)
    if strength_grade:
        required_properties["strength_grade"] = strength_grade.group(1).upper()

    item_name = "кирпич"
    if quality_tier == "budget":
        item_name = "budget bricks"
    elif quality_tier == "premium":
        item_name = "premium frost-resistant bricks" if "frost_resistance" in required_properties else "premium bricks"

    missing_fields = []
    if "frost_resistance" in required_properties:
        missing_fields.append("exact frost resistance class")

    return ProcurementItem(
        item_id=f"brick_{index}",
        item_name=item_name,
        material_type="brick",
        quantity=quantity,
        unit="шт",
        quality_tier=quality_tier,
        use_case=use_case,
        required_properties=required_properties,
        optional_properties={},
        priority="high" if quality_tier == "premium" else "medium",
        missing_fields=missing_fields,
    )


def _extract_items(text: str) -> list[ProcurementItem]:
    if not text or not text.strip():
        return []
    items: list[ProcurementItem] = []
    text_l = _normalize_text(text)

    rebar_quantity = _extract_rebar_quantity_unit(text)
    if rebar_quantity:
        quantity, unit = rebar_quantity
        quality_tier = "premium" if any(token in text_l for token in ["a500", "ответствен", "critical"]) else "standard"
        items.append(
            ProcurementItem(
                item_id="rebar_1",
                item_name="rebar",
                material_type="rebar",
                quantity=quantity,
                unit=unit,
                quality_tier=quality_tier,
                use_case="construction_frame",
                required_properties=_extract_rebar_properties(text),
                optional_properties={},
                priority="high",
                missing_fields=[],
            )
        )

    brick_matches = list(BRICK_PATTERN.finditer(text or ""))
    segmented_bricks: list[ProcurementItem] = []
    for index, match in enumerate(brick_matches, start=1):
        quantity = _parse_quantity(match)
        if quantity is None:
            continue
        window = text[max(match.start() - 60, 0): min(match.end() + 90, len(text))]
        segmented_bricks.append(_brick_item_from_match(window, quantity, index))

    if "кирпич" in text_l or "brick" in text_l:
        clauses = [chunk.strip() for chunk in re.split(r"[.!?;\n]|,\s*", text) if chunk.strip()]
        for clause in clauses:
            if not re.search(r"\d", clause):
                continue
            clause_l = _normalize_text(clause)
            if not any(token in clause_l for token in ["кирпич", "brick"]):
                continue
            if not any(token in clause_l for token in ["внутрен", "фасад", "облицов", "мороз", "бюдж", "преми"]):
                continue
            quantity_match = re.search(r"(\d[\d\s.,]*)", clause)
            quantity = _safe_float(quantity_match.group(1)) if quantity_match else None
            if quantity is None:
                continue
            segmented_bricks.append(_brick_item_from_match(clause, quantity, len(segmented_bricks) + 1))

    generic_items = _extract_generic_material_items(text)

    if generic_items:
        items.extend(generic_items)

    if segmented_bricks:
        total_generic = max((item.quantity for item in segmented_bricks if item.use_case == "general"), default=0.0)
        specialized = [item for item in segmented_bricks if item.use_case != "general" or item.quality_tier != "standard"]
        specialized_qty = sum(item.quantity for item in specialized)
        if specialized and total_generic and total_generic >= specialized_qty:
            items.extend(specialized)
        else:
            items.extend(segmented_bricks)

    if items:
        deduped: list[ProcurementItem] = []
        seen: set[tuple[str, float, str, str | None]] = set()
        for item in items:
            key = (item.material_type, round(item.quantity, 6), item.quality_tier or "", item.use_case or "")
            if key not in seen:
                deduped.append(item)
                seen.add(key)
        brick_items = [item for item in deduped if item.material_type == "brick"]
        if len(brick_items) >= 3:
            largest = max(brick_items, key=lambda item: item.quantity)
            smaller_sum = sum(item.quantity for item in brick_items if item.item_id != largest.item_id)
            if smaller_sum >= largest.quantity * 0.95:
                deduped = [item for item in deduped if item.item_id != largest.item_id]
        return deduped

    parsed = parse_user_query_rules(text)
    quantity = float(parsed.get("quantity") or 100.0)
    parsed_type = (parsed.get("product_types") or parsed.get("materials") or ["general procurement"])[0]
    material_type = _material_type_from_text(str(parsed_type)) or _slugify(str(parsed_type))
    spec = CONSTRUCTION_MATERIAL_SPECS.get(material_type, {})
    return [
        ProcurementItem(
            item_id=f"{_slugify(material_type)}_1",
            item_name=str(spec.get("item_name") or parsed_type),
            material_type=material_type,
            quantity=quantity,
            unit=str(parsed.get("unit") or spec.get("unit") or "шт"),
            quality_tier={"low": "budget", "medium": "standard", "high": "premium"}.get(parsed.get("quality_threshold"), "standard"),
            use_case=str(spec.get("use_case") or "general"),
            required_properties={},
            optional_properties={},
            priority="medium",
            missing_fields=list(parsed.get("missing_fields", [])),
        )
    ]


def _dedupe_terms(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = _normalize_text(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(str(value).strip())
    return deduped


def _collect_item_search_terms(item: ProcurementItem, request_text: str, filters: dict[str, Any]) -> list[str]:
    spec = CONSTRUCTION_MATERIAL_SPECS.get(item.material_type, {})
    terms: list[str] = [
        item.item_name,
        item.material_type,
        str(filters.get("category") or ""),
        str(filters.get("region") or ""),
        item.unit,
        item.use_case or "",
        item.quality_tier or "",
        request_text,
    ]
    terms.extend(spec.get("aliases", []))
    terms.extend(spec.get("materials", []))
    terms.extend(spec.get("product_types", []))
    terms.extend(spec.get("search_terms", []))
    terms.extend(MATERIAL_TYPE_SEARCH_TERMS.get(item.material_type, []))
    if item.use_case:
        terms.extend(USE_CASE_SEARCH_TERMS.get(item.use_case, []))
    if item.quality_tier:
        terms.extend(QUALITY_TIER_SEARCH_TERMS.get(item.quality_tier, []))
    if item.material_type == "brick":
        terms.extend(["керамика", "ceramic", "masonry"])
        if item.quantity >= 5000 and item.unit == "шт":
            terms.extend(["фура", "truckload", "full truckload", "bulk"])
    if item.material_type == "rebar":
        terms.extend(["steel", "сталь", "армирование", "reinforcement"])
    if item.material_type == "cement":
        terms.extend(["сухая смесь", "мешки", "bags", "m400", "m500"])
    for key, value in item.required_properties.items():
        terms.append(f"{key} {value}")
        terms.append(str(value))
    return _dedupe_terms(terms)


def _seed_item_from_category(category: Any, quantity_hint: float | None = None) -> ProcurementItem | None:
    category_key = _normalize_text(category)
    if not category_key:
        return None
    quantity = float(quantity_hint or 100.0)
    presets = {
        "brick": ("bricks", "brick", "шт"),
        "кирпич": ("bricks", "brick", "шт"),
        "rebar": ("rebar", "rebar", "т"),
        "арматура": ("rebar", "rebar", "т"),
        "concrete": ("concrete mix", "concrete", "м³"),
        "бетон": ("concrete mix", "concrete", "м³"),
        "cement": ("cement", "cement", "т"),
        "цемент": ("cement", "cement", "т"),
        "lumber": ("lumber boards", "lumber", "м³"),
        "дерево": ("lumber boards", "lumber", "м³"),
        "доска": ("lumber boards", "lumber", "м³"),
        "metal": ("metal products", "metal", "т"),
        "металл": ("metal products", "metal", "т"),
        "pipe": ("steel pipes", "pipe", "м"),
        "труба": ("steel pipes", "pipe", "м"),
    }
    preset = presets.get(category_key)
    if preset is None:
        material_type = _material_type_from_text(category_key)
        if material_type:
            spec = CONSTRUCTION_MATERIAL_SPECS[material_type]
            preset = (str(spec["item_name"]), material_type, str(spec["unit"]))
    if preset is None:
        return None
    item_name, material_type, unit = preset
    return ProcurementItem(
        item_id=f"{_slugify(material_type)}_seed",
        item_name=item_name,
        material_type=material_type,
        quantity=quantity,
        unit=unit,
        quality_tier="standard",
        use_case="general",
        required_properties={},
        optional_properties={},
        priority="medium",
        missing_fields=[],
    )


def parse_complex_procurement_request(
    request_text: str,
    optional_filters: dict[str, Any] | None = None,
) -> ParsedProcurementRequest:
    if request_text and len(request_text) > MAX_REQUEST_TEXT_LENGTH:
        raise RequestTooLongError(
            f"Request text is {len(request_text)} chars; "
            f"maximum is {MAX_REQUEST_TEXT_LENGTH}."
        )
    filters = dict(optional_filters or {})
    items = _extract_items(request_text)
    if not items:
        quantity_hint = _safe_float(filters.get("quantity"))
        seeded = _seed_item_from_category(filters.get("category"), quantity_hint)
        if seeded is not None:
            items = [seeded]
    region = _extract_region(request_text, filters)
    deadline = _extract_deadline(request_text, filters)
    for item in items:
        item.optional_properties = dict(item.optional_properties or {})
        item.optional_properties["request_region"] = region or ""
        item.optional_properties["deadline_days"] = deadline
        item.optional_properties["search_terms"] = _collect_item_search_terms(item, request_text, filters)
    missing_information: list[str] = []
    if not items:
        missing_information.append("procurement items")
    if not region:
        missing_information.append("region")
    if deadline is None:
        missing_information.append("deadline")

    return ParsedProcurementRequest(
        project_type=_project_type(request_text),
        region=region,
        budget=_extract_budget(request_text, filters),
        deadline=deadline,
        items=items,
        allow_split_strategy=bool(filters.get("allow_split_strategy", filters.get("allow_split", True))),
        preferred_strategy=str(filters.get("priority") or filters.get("strategy") or filters.get("preferred_strategy") or "balanced"),
        raw_request=str(request_text or "").strip(),
        missing_information=missing_information,
    )


def parse_procurement_request(request_text: str, filters: dict[str, Any]) -> dict[str, Any]:
    return parse_complex_procurement_request(request_text, filters).to_dict()


def _catalog_from_snapshot(snapshot: dict[str, Any] | None, data_source: str) -> pd.DataFrame:
    source_snapshot = snapshot or build_source_snapshot(data_source or DATA_SOURCE_DEMO)
    catalog = source_snapshot.get("procurement_catalog", pd.DataFrame()).copy()
    if catalog.empty:
        return catalog
    if "is_active" in catalog.columns:
        catalog = catalog[catalog["is_active"].fillna(True).astype(bool)].copy()
    normalized_columns = {"product_name", "description", "material", "material_type", "price_per_unit", "offer_text"}
    if normalized_columns.issubset(set(catalog.columns)):
        return catalog.reset_index(drop=True)
    return normalize_supplier_offers(catalog)


def _item_query_text(item: ProcurementItem) -> str:
    parts = [item.item_name, item.material_type]
    if item.use_case:
        parts.append(item.use_case.replace("_", " "))
    if item.quality_tier:
        parts.append(item.quality_tier)
    for key, value in item.required_properties.items():
        parts.append(f"{key} {value}")
    parts.extend(list(item.optional_properties.get("search_terms") or [])[:14])
    return " ".join(part for part in parts if part)


def _item_request(item: ProcurementItem, region: str | None = None, deadline: int | None = None) -> dict[str, Any]:
    quality_threshold = QUALITY_TIER_TO_THRESHOLD.get(str(item.quality_tier or "standard").lower(), "medium")
    spec = CONSTRUCTION_MATERIAL_SPECS.get(item.material_type, {})
    if item.material_type == "rebar":
        product_types = _dedupe_terms(["арматура", "rebar", "steel rebar", item.item_name] + USE_CASE_SEARCH_TERMS.get(item.use_case or "", []))
        materials = _dedupe_terms(["сталь", "steel", item.material_type])
    elif item.material_type == "brick":
        product_types = _dedupe_terms(["кирпич", "brick", "ceramic brick", item.item_name] + USE_CASE_SEARCH_TERMS.get(item.use_case or "", []))
        materials = _dedupe_terms(["керамика", "ceramic", item.material_type])
    elif spec:
        product_types = _dedupe_terms(
            list(spec.get("product_types", []))
            + list(spec.get("aliases", []))
            + [item.item_name]
            + USE_CASE_SEARCH_TERMS.get(item.use_case or "", [])
        )
        materials = _dedupe_terms(list(spec.get("materials", [])) + [item.material_type])
    else:
        product_types = _dedupe_terms([item.item_name, item.material_type])
        materials = _dedupe_terms([item.material_type])
    search_terms = _dedupe_terms(list(item.optional_properties.get("search_terms") or []))
    return {
        "quantity": float(item.quantity),
        "unit": item.unit,
        "product_types": product_types,
        "materials": materials,
        "quality_threshold": quality_threshold,
        "delivery_region": region or str(item.optional_properties.get("request_region") or ""),
        "max_lead_days": deadline if deadline is not None else item.optional_properties.get("deadline_days"),
        "search_terms": search_terms,
        "use_case": item.use_case or "",
    }


def _prefilter_catalog_for_item(catalog: pd.DataFrame, item: ProcurementItem) -> pd.DataFrame:
    if catalog.empty or not item.material_type:
        return catalog
    spec = CONSTRUCTION_MATERIAL_SPECS.get(item.material_type, {})
    aliases = [
        _normalize_text(term)
        for term in [item.material_type]
        + list(spec.get("aliases", []))
        + list(spec.get("materials", []))
        + list(spec.get("product_types", []))
        if _normalize_text(term)
    ]
    searchable = (
        catalog.get("product_name", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("description", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("offer_text", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("material", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("material_type", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("category", pd.Series("", index=catalog.index)).fillna("").astype(str)
    ).map(_normalize_text)
    mask = (
        catalog.get("material_type", pd.Series("", index=catalog.index)).fillna("").astype(str).str.lower().eq(item.material_type.lower())
        | catalog.get("category", pd.Series("", index=catalog.index)).fillna("").astype(str).str.lower().eq(item.material_type.lower())
        | catalog.get("material", pd.Series("", index=catalog.index)).fillna("").astype(str).str.lower().eq(item.material_type.lower())
        | searchable.map(lambda text: any(alias in text for alias in aliases))
    )
    filtered = catalog[mask].copy()
    if not filtered.empty:
        return filtered

    if len(catalog) <= MAX_ITEM_SEARCH_CATALOG_ROWS:
        return catalog

    # Keep the local/backend fallback responsive on large synthetic catalogs even
    # when material aliases do not match any row exactly.
    token_set = {token for alias in aliases for token in alias.split() if len(token) >= 3}
    if token_set:
        scores = searchable.map(lambda text: sum(1 for token in token_set if token in text))
        scored = catalog.assign(_material_prefilter_score=scores)
        scored = scored.sort_values("_material_prefilter_score", ascending=False)
        return scored.head(MAX_ITEM_SEARCH_CATALOG_ROWS).drop(columns=["_material_prefilter_score"])
    return catalog.head(MAX_ITEM_SEARCH_CATALOG_ROWS).copy()


def _limit_catalog_for_item_search(catalog: pd.DataFrame, item: ProcurementItem) -> pd.DataFrame:
    if catalog.empty or len(catalog) <= MAX_ITEM_SEARCH_CATALOG_ROWS:
        return catalog
    query_terms = {
        token
        for token in _normalize_text(_item_query_text(item)).split()
        if len(token) >= 3
    }
    if not query_terms:
        return catalog.head(MAX_ITEM_SEARCH_CATALOG_ROWS).copy()
    searchable = (
        catalog.get("product_name", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("description", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("offer_text", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("material", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("material_type", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("category", pd.Series("", index=catalog.index)).fillna("").astype(str)
    ).map(_normalize_text)
    scores = searchable.map(lambda text: sum(1 for token in query_terms if token in text))
    limited = catalog.assign(_query_prefilter_score=scores).sort_values("_query_prefilter_score", ascending=False)
    return limited.head(MAX_ITEM_SEARCH_CATALOG_ROWS).drop(columns=["_query_prefilter_score"])


def _material_properties_from_row(row: pd.Series) -> dict[str, Any]:
    base: dict[str, Any] = {}
    raw_json = row.get("material_properties_json")
    if isinstance(raw_json, str) and raw_json.strip():
        try:
            base.update(json.loads(raw_json))
        except json.JSONDecodeError:
            pass
    for field in [
        "material_type",
        "use_case",
        "frost_resistance",
        "strength_grade",
        "diameter",
        "strength_class",
        "steel_grade",
        "concrete_class",
        "section",
        "drying",
        "coating",
    ]:
        value = row.get(field)
        if value not in [None, "", np.nan]:
            base[field] = value
    return base


def _first_present(row: pd.Series, *fields: str, default: Any = "") -> Any:
    for field in fields:
        if field not in row:
            continue
        value = row.get(field)
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null"}:
            continue
        return value
    return default


def _bool_value(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "да"}:
            return True
        if text in {"0", "false", "no", "n", "нет", "", "nan", "none"}:
            return False
    return bool(value)


def _property_match_score(item: ProcurementItem, material_properties: dict[str, Any]) -> tuple[float, list[str]]:
    if not item.required_properties:
        return 1.0, []
    matched = 0
    missing: list[str] = []
    for key, required_value in item.required_properties.items():
        actual_value = material_properties.get(key)
        if actual_value in [None, ""]:
            missing.append(key)
            continue
        if str(required_value).lower() == "required":
            matched += 1
            continue
        if str(required_value).lower() in str(actual_value).lower():
            matched += 1
        else:
            missing.append(key)
    return matched / max(len(item.required_properties), 1), missing


def _default_logistics_score(row: pd.Series, requested_region: str | None) -> float:
    base_value = _safe_float(row.get("logistics_score"))
    base = max(min(base_value, 1.0), 0.0) if base_value is not None else 0.65
    if requested_region and str(requested_region).strip():
        regional_fit = _region_fit_value(requested_region, row.get("region"))
        return max(min(0.35 * base + 0.65 * regional_fit, 1.0), 0.0)
    return base


def _quality_score(row: pd.Series) -> float:
    numeric = _safe_float(row.get("quality_score"))
    if numeric is not None:
        return max(min(numeric, 1.0), 0.0)
    label = _normalize_text(row.get("quality_label"))
    if label in {"high", "premium"}:
        return 0.88
    if label in {"low", "budget"}:
        return 0.52
    return 0.68


def _quality_tier(row: pd.Series) -> str:
    label = _normalize_text(row.get("quality_label"))
    if label in {"low", "budget"}:
        return "budget"
    if label in {"high", "premium"}:
        return "premium"
    return "standard"


def _material_candidate_mask(catalog: pd.DataFrame, item: ProcurementItem) -> pd.Series:
    spec = CONSTRUCTION_MATERIAL_SPECS.get(item.material_type, {})
    aliases = [
        _normalize_text(term)
        for term in [item.material_type] + list(spec.get("aliases", [])) + list(spec.get("product_types", []))
        if _normalize_text(term)
    ]
    searchable = (
        catalog.get("product_name", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("description", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("offer_text", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("material", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("material_type", pd.Series("", index=catalog.index)).fillna("").astype(str)
        + " | "
        + catalog.get("category", pd.Series("", index=catalog.index)).fillna("").astype(str)
    ).map(_normalize_text)
    return (
        catalog.get("material_type", pd.Series("", index=catalog.index)).fillna("").astype(str).str.lower().eq(item.material_type.lower())
        | catalog.get("category", pd.Series("", index=catalog.index)).fillna("").astype(str).str.lower().eq(item.material_type.lower())
        | searchable.map(lambda text: any(alias in text for alias in aliases))
    )


def _enrich_nearby_material_candidates(
    candidates: pd.DataFrame,
    catalog: pd.DataFrame,
    item: ProcurementItem,
    region: str | None,
    min_candidates: int = 5,
) -> pd.DataFrame:
    if catalog.empty or len(candidates) >= min_candidates:
        return candidates
    material_pool = catalog[_material_candidate_mask(catalog, item)].copy()
    if material_pool.empty:
        return candidates
    material_pool["region_fit_score"] = material_pool.get("region", pd.Series("", index=material_pool.index)).fillna("").astype(str).map(
        lambda value: _region_fit_value(region, value)
    )
    nearby = material_pool[material_pool["region_fit_score"] >= 0.78].copy()
    if nearby.empty:
        nearby = material_pool.sort_values("region_fit_score", ascending=False).head(min_candidates).copy()
    existing_ids = set(candidates.get("offer_id", pd.Series(dtype=str)).fillna("").astype(str))
    if "offer_id" in nearby.columns:
        nearby = nearby[~nearby["offer_id"].fillna("").astype(str).isin(existing_ids)]
    if nearby.empty:
        return candidates
    enriched = pd.concat([candidates, nearby], ignore_index=True)
    return enriched.drop_duplicates(
        subset=[column for column in ["supplier_inn", "product_name", "material_type", "region"] if column in enriched.columns],
        keep="first",
    ).reset_index(drop=True)


def retrieve_suppliers_for_item(
    item: ProcurementItem,
    data_source: str,
    top_k: int,
    snapshot: dict[str, Any] | None = None,
    region: str | None = None,
    deadline: int | None = None,
) -> list[SupplierOffer]:
    catalog = _catalog_from_snapshot(snapshot, data_source)
    if catalog.empty:
        return []

    catalog = _prefilter_catalog_for_item(catalog, item)
    catalog = _limit_catalog_for_item_search(catalog, item)
    engine = ProcurementStrategyEngine(purchases=pd.DataFrame(), supplier_offers=catalog, use_llm=False)
    query_text = _item_query_text(item)
    request = _item_request(item, region=region, deadline=deadline)
    candidates = engine.search_offers(query_text, request, top_k=max(top_k * 5, 40))
    if candidates.empty:
        candidates = catalog.copy()

    if item.material_type:
        mask = _material_candidate_mask(candidates, item)
        if mask.any():
            candidates = candidates[mask].copy()

    candidates = _enrich_nearby_material_candidates(candidates, catalog, item, region)

    offers: list[SupplierOffer] = []
    for _, row in candidates.head(max(top_k * 3, 12)).iterrows():
        material_properties = _material_properties_from_row(row)
        property_score, missing_properties = _property_match_score(item, material_properties)
        text_signal = _safe_float(row.get("ranking_score"))
        if text_signal is None:
            text_signal = _safe_float(row.get("text_score") if "text_score" in row else row.get("text_relevance_score"))
        if text_signal is None:
            text_signal = 0.0
        text_signal = max(0.0, min(float(text_signal), 1.0))
        offers.append(
            SupplierOffer(
                offer_id=str(row.get("offer_id", "")),
                supplier_name=str(row.get("supplier_name", "")),
                supplier_inn=str(row.get("supplier_inn", "")),
                offer_title=str(_first_present(row, "offer_title", "product_name")),
                offer_description=str(_first_present(row, "offer_description", "description")),
                material_type=str(_first_present(row, "material_type", "category", default=item.material_type)),
                category=str(_first_present(row, "category", "material", default=item.material_type)),
                region=str(row.get("region", "")),
                price=_safe_float(row.get("price") if "price" in row else row.get("price_per_unit")),
                unit=str(row.get("unit", "")),
                available_quantity=_safe_float(row.get("available_quantity")) or float(item.quantity),
                delivery_days=_safe_float(_first_present(row, "delivery_days", "lead_days", default=None)),
                quality_tier=_quality_tier(row),
                quality_score=_quality_score(row),
                logistics_score=_default_logistics_score(row, region),
                material_properties=material_properties,
                text_relevance_score=text_signal,
                why_matched="",
                is_active=_bool_value(row.get("is_active", True), default=True),
                is_proxy_offer=_bool_value(row.get("is_proxy_offer", False), default=False),
                source=str(_first_present(row, "source", "source_file", default=data_source)),
                missing_properties=missing_properties,
            )
        )
    return offers


def _normalize_offer_frame(supplier_offers: list[SupplierOffer] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(supplier_offers, pd.DataFrame):
        df = supplier_offers.copy()
    else:
        df = pd.DataFrame([offer.to_dict() if hasattr(offer, "to_dict") else offer for offer in supplier_offers])
    if df.empty:
        return df
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["delivery_days"] = pd.to_numeric(df["delivery_days"], errors="coerce")
    df["quality_score"] = pd.to_numeric(df["quality_score"], errors="coerce")
    df["logistics_score"] = pd.to_numeric(df["logistics_score"], errors="coerce")
    df["text_relevance_score"] = pd.to_numeric(df["text_relevance_score"], errors="coerce").clip(0.0, 1.0).fillna(0.0)
    df["available_quantity"] = pd.to_numeric(df["available_quantity"], errors="coerce")
    return df


def _score_components(df: pd.DataFrame, item: ProcurementItem) -> pd.DataFrame:
    scored = df.copy()
    priced = scored["price"].dropna()
    delivered = scored["delivery_days"].dropna()
    available = scored["available_quantity"].dropna()

    min_price = float(priced.min()) if not priced.empty else 0.0
    max_price = float(priced.max()) if not priced.empty else 1.0
    min_delivery = float(delivered.min()) if not delivered.empty else 0.0
    max_delivery = float(delivered.max()) if not delivered.empty else 1.0
    max_available = float(available.max()) if not available.empty else max(float(item.quantity), 1.0)

    price_range = max(max_price - min_price, 1e-9)
    delivery_range = max(max_delivery - min_delivery, 1e-9)

    scored["price_score"] = scored["price"].map(
        lambda value: 0.5 if pd.isna(value) else max(0.0, min(1.0, 1.0 - ((float(value) - min_price) / price_range)))
    )
    scored["delivery_score"] = scored["delivery_days"].map(
        lambda value: 0.5 if pd.isna(value) else max(0.0, min(1.0, 1.0 - ((float(value) - min_delivery) / delivery_range)))
    )
    scored["availability_score"] = scored["available_quantity"].map(
        lambda value: 0.4 if pd.isna(value) else max(0.0, min(1.0, float(value) / max(max_available, 1.0)))
    )
    requested_region = _normalize_text(item.optional_properties.get("request_region"))
    deadline_days = _safe_float(item.optional_properties.get("deadline_days"))
    search_terms = [_normalize_text(term) for term in item.optional_properties.get("search_terms", []) if _normalize_text(term)]
    scored["region_fit_score"] = scored.get("region", pd.Series("", index=scored.index)).fillna("").astype(str).map(
        lambda value: _region_fit_value(requested_region, value)
    )
    scored["deadline_fit_score"] = scored["delivery_days"].map(
        lambda value: 0.55
        if deadline_days is None or pd.isna(value)
        else 1.0
        if float(value) <= deadline_days
        else max(0.0, 1.0 - ((float(value) - deadline_days) / max(deadline_days, 1.0)))
    )
    scored["quantity_fit_score"] = scored["available_quantity"].map(
        lambda value: 0.4
        if pd.isna(value)
        else max(0.0, min(1.0, float(value) / max(float(item.quantity), 1.0)))
    )
    use_case_terms = [_normalize_text(term) for term in USE_CASE_SEARCH_TERMS.get(item.use_case or "", []) if _normalize_text(term)]
    offer_text = (
        scored.get("offer_title", pd.Series("", index=scored.index)).fillna("").astype(str)
        + " | "
        + scored.get("offer_description", pd.Series("", index=scored.index)).fillna("").astype(str)
        + " | "
        + scored.get("material", pd.Series("", index=scored.index)).fillna("").astype(str)
        + " | "
        + scored.get("category", pd.Series("", index=scored.index)).fillna("").astype(str)
        + " | "
        + scored.get("material_type", pd.Series("", index=scored.index)).fillna("").astype(str)
        + " | "
        + scored.get("offer_text", pd.Series("", index=scored.index)).fillna("").astype(str)
    ).map(_normalize_text)

    def _token_overlap_score(text: str, terms: list[str]) -> float:
        if not terms:
            return 0.5
        hits = sum(1 for term in terms if term and term in text)
        return max(0.0, min(1.0, hits / max(min(len(terms), 6), 1)))

    scored["query_term_score"] = offer_text.map(lambda text: _token_overlap_score(text, search_terms))
    scored["use_case_match_score"] = offer_text.map(lambda text: _token_overlap_score(text, use_case_terms))
    property_scores = []
    missing_lists: list[list[str]] = []
    for _, row in scored.iterrows():
        score, missing = _property_match_score(item, row.get("material_properties") or {})
        property_scores.append(score)
        missing_lists.append(missing)
    scored["property_match_score"] = property_scores
    scored["missing_properties"] = missing_lists
    scored["effective_quality_score"] = (
        0.7 * scored["quality_score"].fillna(0.6) + 0.3 * scored["property_match_score"].fillna(0.0)
    ).clip(0, 1)
    return scored


def _matching_mode_key(matching_mode: str) -> str:
    text = _normalize_text(matching_mode)
    label_to_key = { _normalize_text(label): key for key, label in MATCHING_MODE_LABELS.items() }
    return label_to_key.get(text, text if text in MATCHING_MODE_LABELS else "mixed")


def rank_suppliers_for_item(
    item: ProcurementItem,
    supplier_offers: list[SupplierOffer] | pd.DataFrame,
    matching_mode: str,
) -> list[SupplierOffer]:
    df = _normalize_offer_frame(supplier_offers)
    if df.empty:
        return []
    scored = _score_components(df, item)
    regional_pool = scored[pd.to_numeric(scored.get("region_fit_score"), errors="coerce").fillna(0.0) >= 0.78].copy()
    if not regional_pool.empty:
        scored = regional_pool
    mode = _matching_mode_key(matching_mode)

    scored["history_signal"] = (
        scored["source"].fillna("").astype(str)
        .map(lambda value: 0.35 if "proxy" in value.lower() else 0.75)
    )
    scored["logistics_score"] = scored["logistics_score"].fillna(0.55)

    weights = matching_mode_weights(mode)
    base_matching = pd.Series(0.0, index=scored.index, dtype=float)
    for column, weight in weights.items():
        if column in scored.columns:
            base_matching += weight * pd.to_numeric(scored[column], errors="coerce").fillna(0.0)
    scored["matching_score"] = (
        0.72 * base_matching
        + 0.10 * pd.to_numeric(scored["region_fit_score"], errors="coerce").fillna(0.0)
        + 0.06 * pd.to_numeric(scored["deadline_fit_score"], errors="coerce").fillna(0.0)
        + 0.05 * pd.to_numeric(scored["quantity_fit_score"], errors="coerce").fillna(0.0)
        + 0.04 * pd.to_numeric(scored["query_term_score"], errors="coerce").fillna(0.0)
        + 0.03 * pd.to_numeric(scored["use_case_match_score"], errors="coerce").fillna(0.0)
    )

    reasons: list[str] = []
    for _, row in scored.iterrows():
        row_reasons = []
        if float(row.get("property_match_score", 0.0) or 0.0) >= 0.99 and item.required_properties:
            row_reasons.append("matches required material properties")
        elif float(row.get("property_match_score", 0.0) or 0.0) > 0:
            row_reasons.append("partially matches required properties")
        if float(row.get("price_score", 0.0) or 0.0) >= 0.75:
            row_reasons.append("price is attractive versus alternatives")
        if float(row.get("delivery_score", 0.0) or 0.0) >= 0.75:
            row_reasons.append("short delivery window")
        if float(row.get("effective_quality_score", 0.0) or 0.0) >= 0.8:
            row_reasons.append("higher quality profile")
        if float(row.get("logistics_score", 0.0) or 0.0) >= 0.8:
            row_reasons.append("strong logistics fit")
        if float(row.get("region_fit_score", 0.0) or 0.0) >= 0.99:
            row_reasons.append("matches the requested region")
        if float(row.get("quantity_fit_score", 0.0) or 0.0) >= 0.99:
            row_reasons.append("can cover the full requested quantity")
        reasons.append(", ".join(row_reasons[:3]) or "selected by blended retrieval signals")
    scored["why_matched"] = reasons

    scored = scored.sort_values(
        ["matching_score", "effective_quality_score", "price_score"],
        ascending=False,
    ).reset_index(drop=True)

    ranked: list[SupplierOffer] = []
    for _, row in scored.iterrows():
        ranked.append(
            SupplierOffer(
                offer_id=str(_first_present(row, "offer_id")),
                supplier_name=str(_first_present(row, "supplier_name")),
                supplier_inn=str(_first_present(row, "supplier_inn")),
                offer_title=str(_first_present(row, "offer_title", "product_name")),
                offer_description=str(_first_present(row, "offer_description", "description")),
                material_type=str(_first_present(row, "material_type")),
                category=str(_first_present(row, "category", "material")),
                region=str(_first_present(row, "region")),
                price=_safe_float(row.get("price")),
                unit=str(_first_present(row, "unit")),
                available_quantity=_safe_float(row.get("available_quantity")),
                delivery_days=_safe_float(row.get("delivery_days")),
                quality_tier=str(row.get("quality_tier") or "standard"),
                quality_score=_safe_float(row.get("effective_quality_score")),
                logistics_score=_safe_float(row.get("logistics_score")),
                material_properties=row.get("material_properties") or {},
                text_relevance_score=float(row.get("text_relevance_score", 0.0) or 0.0),
                matching_score=float(row.get("matching_score", 0.0) or 0.0),
                why_matched=str(row.get("why_matched", "")),
                is_active=_bool_value(row.get("is_active", True), default=True),
                is_proxy_offer=_bool_value(row.get("is_proxy_offer", False), default=False),
                source=str(_first_present(row, "source")),
                missing_properties=list(row.get("missing_properties") or []),
            )
        )
    return ranked


def _strategy_weights(strategy: str) -> dict[str, float]:
    return dict(strategy_weights(strategy))


def _score_for_strategy(scored: pd.DataFrame, strategy: str) -> pd.DataFrame:
    out = scored.copy()
    weights = _strategy_weights(strategy)
    out["strategy_score"] = 0.0
    for column, weight in weights.items():
        if column not in out.columns:
            continue
        out["strategy_score"] += weight * pd.to_numeric(out[column], errors="coerce").fillna(0.0)
    out["strategy_score"] += (
        0.10 * pd.to_numeric(out.get("region_fit_score"), errors="coerce").fillna(0.0)
        + 0.08 * pd.to_numeric(out.get("quantity_fit_score"), errors="coerce").fillna(0.0)
        + 0.05 * pd.to_numeric(out.get("deadline_fit_score"), errors="coerce").fillna(0.0)
        + 0.04 * pd.to_numeric(out.get("use_case_match_score"), errors="coerce").fillna(0.0)
        + 0.03 * pd.to_numeric(out.get("query_term_score"), errors="coerce").fillna(0.0)
    )

    if strategy == "cheapest":
        out["price_sort"] = pd.to_numeric(out["price"], errors="coerce").fillna(np.inf)
        out["delivery_sort"] = pd.to_numeric(out["delivery_days"], errors="coerce").fillna(np.inf)
        return out.sort_values(
            [
                "price_sort",
                "quantity_fit_score",
                "region_fit_score",
                "effective_quality_score",
                "delivery_sort",
                "logistics_score",
                "matching_score",
            ],
            ascending=[True, False, False, False, True, False, False],
        ).reset_index(drop=True)

    if strategy == "fastest":
        out["price_sort"] = pd.to_numeric(out["price"], errors="coerce").fillna(np.inf)
        out["delivery_sort"] = pd.to_numeric(out["delivery_days"], errors="coerce").fillna(np.inf)
        return out.sort_values(
            [
                "delivery_sort",
                "quantity_fit_score",
                "region_fit_score",
                "effective_quality_score",
                "price_sort",
                "logistics_score",
                "matching_score",
            ],
            ascending=[True, False, False, False, True, False, False],
        ).reset_index(drop=True)

    if strategy == "highest_quality":
        out["price_sort"] = pd.to_numeric(out["price"], errors="coerce").fillna(np.inf)
        out["delivery_sort"] = pd.to_numeric(out["delivery_days"], errors="coerce").fillna(np.inf)
        return out.sort_values(
            [
                "property_match_score",
                "effective_quality_score",
                "quantity_fit_score",
                "region_fit_score",
                "logistics_score",
                "delivery_sort",
                "price_sort",
                "matching_score",
            ],
            ascending=[False, False, False, False, False, True, True, False],
        ).reset_index(drop=True)

    if strategy == "split_strategy":
        out["price_sort"] = pd.to_numeric(out["price"], errors="coerce").fillna(np.inf)
        return out.sort_values(
            [
                "availability_score",
                "region_fit_score",
                "strategy_score",
                "price_sort",
                "matching_score",
            ],
            ascending=[False, False, False, True, False],
        ).reset_index(drop=True)

    return out.sort_values(
        ["strategy_score", "matching_score", "effective_quality_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _allocation_reason(strategy: str, row: pd.Series, item: ProcurementItem) -> str:
    emphasis = {
        "balanced": "balances price, delivery, quality and logistics",
        "cheapest": "keeps total cost down",
        "fastest": "reduces delivery risk",
        "highest_quality": "prioritizes quality and property fit",
        "split_strategy": "shares volume to reduce concentration risk",
    }.get(strategy, "supports the selected strategy")
    if item.use_case:
        return f"{emphasis}; suitable for {item.use_case.replace('_', ' ')}."
    return emphasis + "."


def _row_risk_flags(item: ProcurementItem, row: pd.Series, price_median: float | None) -> list[str]:
    flags: list[str] = []
    props = row.get("material_properties") or {}
    if item.required_properties.get("frost_resistance") and not props.get("frost_resistance"):
        flags.append("missing frost resistance data")
    if item.material_type == "brick" and not props.get("strength_grade"):
        flags.append("missing strength grade")
    if item.material_type == "rebar" and not props.get("strength_class"):
        flags.append("missing strength class")
    if item.material_type == "concrete" and item.required_properties.get("strength_grade") and not props.get("strength_grade"):
        flags.append("missing concrete strength grade")
    if item.material_type == "lumber" and item.required_properties.get("section") and not props.get("section"):
        flags.append("missing lumber section")
    if item.material_type in {"metal", "pipe"} and item.required_properties.get("steel_grade") and not props.get("steel_grade"):
        flags.append("missing steel grade")
    if pd.isna(row.get("quality_score")):
        flags.append("missing quality score")
    requested_deadline = _safe_float(item.optional_properties.get("deadline_days"))
    delivery_days = _safe_float(row.get("delivery_days"))
    if delivery_days is not None and requested_deadline is not None and delivery_days > requested_deadline:
        flags.append("delivery exceeds requested deadline")
    if delivery_days is not None and delivery_days > 14:
        flags.append("high delivery time")
    if price_median is not None and _safe_float(row.get("price")) and float(row["price"]) > price_median * 1.15:
        flags.append("high price compared to alternatives")
    if _safe_float(row.get("logistics_score")) is not None and float(row["logistics_score"]) < 0.55:
        flags.append("weak logistics score")
    if bool(row.get("is_proxy_offer", False)):
        flags.append("result based on proxy historical contract data")
    if float(row.get("property_match_score", 0.0) or 0.0) < 0.99 and item.required_properties:
        flags.append("no supplier found for exact material requirements")
    return list(dict.fromkeys(flags))


def _allocate_item(
    item: ProcurementItem,
    ranked_supplier_offers: list[SupplierOffer] | pd.DataFrame,
    strategy: str,
    allow_split: bool,
) -> tuple[list[ProcurementAllocation], list[str]]:
    df = _normalize_offer_frame(ranked_supplier_offers)
    if df.empty:
        return [], ["no supplier found for exact material requirements"]
    scored = _score_components(df, item)
    regional_pool = scored[pd.to_numeric(scored.get("region_fit_score"), errors="coerce").fillna(0.0) >= 0.78].copy()
    if not regional_pool.empty:
        scored = regional_pool
    scored["matching_score"] = pd.to_numeric(scored.get("matching_score"), errors="coerce").fillna(0.0)
    if strategy == "highest_quality" and (scored["property_match_score"] >= 0.99).any():
        scored = scored[scored["property_match_score"] >= 0.99].copy()
    scored = _score_for_strategy(scored, strategy)

    demand = float(item.quantity)
    remaining = demand
    split_allowed = allow_split or strategy == "split_strategy"
    max_primary_share = 0.65 if strategy == "split_strategy" else 0.80
    shortlist = scored.head(6).copy()
    price_candidates = scored["price"].dropna()
    price_median = float(price_candidates.median()) if not price_candidates.empty else None

    if strategy != "split_strategy":
        full_fit = shortlist[
            pd.to_numeric(shortlist.get("available_quantity"), errors="coerce").fillna(0.0) >= demand
        ].copy()
        if not full_fit.empty:
            row = full_fit.iloc[0]
            unit_price = _safe_float(row.get("price"))
            subtotal = demand * unit_price if unit_price is not None else None
            allocation = ProcurementAllocation(
                item_id=item.item_id,
                item_name=item.item_name,
                supplier_name=str(row.get("supplier_name", "")),
                supplier_inn=str(row.get("supplier_inn", "")),
                offer_id=str(row.get("offer_id", "")),
                offer_title=str(row.get("offer_title", "")),
                allocated_quantity=round(demand, 2),
                unit=item.unit,
                unit_price=unit_price,
                estimated_subtotal=round(subtotal, 2) if subtotal is not None else None,
                delivery_days=_safe_float(row.get("delivery_days")),
                quality_score=_safe_float(row.get("effective_quality_score") or row.get("quality_score")),
                logistics_score=_safe_float(row.get("logistics_score")),
                reason=_allocation_reason(strategy, row, item) + " Full demand is covered by one supplier.",
                material_properties=row.get("material_properties") or {},
                risk_flags=_row_risk_flags(item, row, price_median),
            )
            return [allocation], allocation.risk_flags

    allocations: list[ProcurementAllocation] = []
    for index, (_, row) in enumerate(shortlist.iterrows()):
        if remaining <= 1e-9:
            break
        available = float(row.get("available_quantity") or demand)
        cap = available
        if not split_allowed and allocations:
            break
        if split_allowed and index == 0 and len(shortlist) > 1:
            cap = min(cap, demand * max_primary_share)
        allocated = min(remaining, cap)
        if allocated <= 1e-9:
            continue
        unit_price = _safe_float(row.get("price"))
        subtotal = allocated * unit_price if unit_price is not None else None
        allocations.append(
            ProcurementAllocation(
                item_id=item.item_id,
                item_name=item.item_name,
                supplier_name=str(row.get("supplier_name", "")),
                supplier_inn=str(row.get("supplier_inn", "")),
                offer_id=str(row.get("offer_id", "")),
                offer_title=str(row.get("offer_title", "")),
                allocated_quantity=round(allocated, 2),
                unit=item.unit,
                unit_price=unit_price,
                estimated_subtotal=round(subtotal, 2) if subtotal is not None else None,
                delivery_days=_safe_float(row.get("delivery_days")),
                quality_score=_safe_float(row.get("effective_quality_score") or row.get("quality_score")),
                logistics_score=_safe_float(row.get("logistics_score")),
                reason=_allocation_reason(strategy, row, item),
                material_properties=row.get("material_properties") or {},
                risk_flags=_row_risk_flags(item, row, price_median),
            )
        )
        remaining -= allocated
        if not split_allowed:
            break

    if remaining > 1e-6 and not shortlist.empty:
        row = shortlist.iloc[0]
        unit_price = _safe_float(row.get("price"))
        subtotal = remaining * unit_price if unit_price is not None else None
        if allocations:
            allocations[-1].allocated_quantity = round(allocations[-1].allocated_quantity + remaining, 2)
            if allocations[-1].estimated_subtotal is not None and subtotal is not None:
                allocations[-1].estimated_subtotal = round(allocations[-1].estimated_subtotal + subtotal, 2)
            allocations[-1].risk_flags = list(
                dict.fromkeys(
                    allocations[-1].risk_flags
                    + ["no single shortlisted offer declared enough exact capacity"]
                )
            )
        else:
            allocations.append(
                ProcurementAllocation(
                    item_id=item.item_id,
                    item_name=item.item_name,
                    supplier_name=str(row.get("supplier_name", "")),
                    supplier_inn=str(row.get("supplier_inn", "")),
                    offer_id=str(row.get("offer_id", "")),
                    offer_title=str(row.get("offer_title", "")),
                    allocated_quantity=round(min(remaining, demand), 2),
                    unit=item.unit,
                    unit_price=unit_price,
                    estimated_subtotal=round(subtotal, 2) if subtotal is not None else None,
                    delivery_days=_safe_float(row.get("delivery_days")),
                    quality_score=_safe_float(row.get("effective_quality_score") or row.get("quality_score")),
                    logistics_score=_safe_float(row.get("logistics_score")),
                    reason=_allocation_reason(strategy, row, item),
                    material_properties=row.get("material_properties") or {},
                    risk_flags=["no single shortlisted offer declared enough exact capacity"],
                )
            )

    plan_risks = list(dict.fromkeys(flag for allocation in allocations for flag in allocation.risk_flags))
    return allocations, plan_risks


def _plan_confidence(items: list[ProcurementItem], allocations: list[ProcurementAllocation], risk_flags: list[str]) -> str:
    if not allocations:
        return "low"
    if not risk_flags and len(allocations) >= len(items):
        return "high"
    if len(risk_flags) <= max(len(items), 2):
        return "medium"
    return "low"


def optimize_procurement_plan(
    items: list[ProcurementItem],
    ranked_supplier_offers: dict[str, list[SupplierOffer] | pd.DataFrame],
    strategy: str,
    allow_split: bool,
) -> ProcurementPlan:
    allocations: list[ProcurementAllocation] = []
    risk_flags: list[str] = []
    missing_information: list[str] = []

    for item in items:
        item_allocations, item_risks = _allocate_item(
            item,
            ranked_supplier_offers.get(item.item_id, []),
            strategy=strategy,
            allow_split=allow_split,
        )
        allocations.extend(item_allocations)
        risk_flags.extend(item_risks)
        missing_information.extend(item.missing_fields)
        if not item_allocations:
            risk_flags.append(f"no supplier found for {item.item_name}")

    total_cost = sum(allocation.estimated_subtotal or 0.0 for allocation in allocations)
    total_quantity = sum(allocation.allocated_quantity for allocation in allocations) or 1.0
    avg_delivery = sum((allocation.delivery_days or 0.0) * allocation.allocated_quantity for allocation in allocations) / total_quantity
    avg_quality = sum((allocation.quality_score or 0.0) * allocation.allocated_quantity for allocation in allocations) / total_quantity
    logistics_score = sum((allocation.logistics_score or 0.0) * allocation.allocated_quantity for allocation in allocations) / total_quantity
    supplier_count = len({allocation.supplier_inn for allocation in allocations if allocation.supplier_inn})
    split_used = any(
        sum(1 for allocation in allocations if allocation.item_id == item.item_id) > 1
        for item in items
    )

    tradeoffs = {
        "balanced": "balanced cost, quality, delivery and logistics",
        "cheapest": "lowest cost, with possible trade-offs in quality or speed",
        "fastest": "shortest delivery time, potentially at a higher price",
        "highest_quality": "best quality and property fit, potentially at a higher price",
        "split_strategy": "reduced concentration risk by splitting across suppliers",
    }

    unique_risks = list(dict.fromkeys(risk_flags))
    return ProcurementPlan(
        strategy=strategy,
        strategy_label=STRATEGY_LABELS.get(strategy, strategy),
        allocations=allocations,
        total_estimated_cost=round(total_cost, 2),
        average_delivery_days=round(avg_delivery, 2),
        average_quality_score=round(avg_quality, 3),
        logistics_score=round(logistics_score, 3),
        supplier_count=supplier_count,
        split_strategy_used=split_used,
        main_tradeoff=tradeoffs.get(strategy, "mixed trade-off"),
        risk_flags=unique_risks,
        confidence_level=_plan_confidence(items, allocations, unique_risks),
        missing_information=list(dict.fromkeys(missing_information)),
    )


def compare_procurement_strategies(
    items: list[ProcurementItem],
    ranked_supplier_offers: dict[str, list[SupplierOffer] | pd.DataFrame],
    allow_split: bool = True,
) -> list[ProcurementPlan]:
    strategies = ["cheapest", "balanced", "fastest", "highest_quality"]
    plans = [
        optimize_procurement_plan(items, ranked_supplier_offers, strategy=strategy, allow_split=allow_split)
        for strategy in strategies
    ]
    if allow_split:
        plans.append(
            optimize_procurement_plan(items, ranked_supplier_offers, strategy="split_strategy", allow_split=True)
        )
    return plans


def generate_copilot_explanation(
    procurement_plan: ProcurementPlan,
    alternative_strategies: list[ProcurementPlan],
    parsed_request: ParsedProcurementRequest,
) -> CopilotExplanation:
    per_item_lines = []
    supplier_lines = []
    for item in parsed_request.items:
        item_allocations = [allocation for allocation in procurement_plan.allocations if allocation.item_id == item.item_id]
        if not item_allocations:
            continue
        supplier_lines.append(
            f"{item.item_name}: " + "; ".join(
                f"{allocation.supplier_name} ({allocation.allocated_quantity:g} {allocation.unit})"
                for allocation in item_allocations
            )
        )
        per_item_lines.append(
            f"{item.item_name}: " + " ".join(allocation.reason for allocation in item_allocations[:2])
        )

    alternatives = [plan for plan in alternative_strategies if plan.strategy != procurement_plan.strategy]
    cheapest = next((plan for plan in alternative_strategies if plan.strategy == "cheapest"), None)
    fastest = next((plan for plan in alternative_strategies if plan.strategy == "fastest"), None)
    quality = next((plan for plan in alternative_strategies if plan.strategy == "highest_quality"), None)

    short_recommendation = (
        f"Recommended strategy: {procurement_plan.strategy_label}. "
        f"Estimated total cost {procurement_plan.total_estimated_cost:,.0f} ₽, "
        f"average delivery {procurement_plan.average_delivery_days:.1f} days."
    ).replace(",", " ")
    why_strategy = (
        f"The selected plan gives a practical trade-off for {len(parsed_request.items)} procurement items. "
        f"Main trade-off: {procurement_plan.main_tradeoff}."
    )
    why_suppliers = " ".join(supplier_lines) if supplier_lines else "No supplier allocation could be built from the available offers."
    quantity_explanation = " ".join(per_item_lines) if per_item_lines else "Quantity allocation is limited because relevant offers are missing."
    tradeoffs = procurement_plan.main_tradeoff
    if procurement_plan.strategy == "balanced" and cheapest and fastest:
        tradeoffs = (
            f"Compared with the cheapest option ({cheapest.total_estimated_cost:,.0f} ₽) and the fastest option "
            f"({fastest.average_delivery_days:.1f} days), this plan keeps the portfolio more balanced."
        )
    elif procurement_plan.strategy == "cheapest" and fastest:
        tradeoffs = (
            f"This plan minimizes total cost first. The fastest alternative reaches "
            f"{fastest.average_delivery_days:.1f} days, but at a different cost-quality trade-off."
        )
    elif procurement_plan.strategy == "fastest" and cheapest:
        tradeoffs = (
            f"This plan prioritizes delivery speed. The cheapest alternative costs "
            f"{cheapest.total_estimated_cost:,.0f} ₽, but accepts slower execution."
        )
    elif procurement_plan.strategy == "highest_quality":
        tradeoffs = "This plan prioritizes property fit and quality, even if total cost rises."
    elif procurement_plan.strategy == "split_strategy":
        tradeoffs = "This plan intentionally spreads demand across suppliers to reduce concentration risk."
    tradeoffs = tradeoffs.replace(",", " ")
    if quality is not None:
        tradeoffs += f" Highest-quality alternative reaches quality score {quality.average_quality_score:.2f}."

    next_clarifications = list(dict.fromkeys(parsed_request.missing_information + procurement_plan.missing_information))
    full_text = "\n\n".join(
        [
            short_recommendation,
            why_strategy,
            why_suppliers,
            quantity_explanation,
            tradeoffs,
            "Risk flags: " + (", ".join(procurement_plan.risk_flags) if procurement_plan.risk_flags else "none"),
            "Missing information: " + (", ".join(next_clarifications) if next_clarifications else "none"),
        ]
    )
    return CopilotExplanation(
        short_recommendation=short_recommendation,
        why_strategy_selected=why_strategy,
        why_suppliers_selected=why_suppliers,
        quantity_allocation_explanation=quantity_explanation,
        tradeoffs=tradeoffs,
        risk_flags=procurement_plan.risk_flags,
        missing_information=procurement_plan.missing_information,
        next_clarifications=next_clarifications,
        confidence_level=procurement_plan.confidence_level,
        full_text=full_text,
    )


def _strategy_table(plans: list[ProcurementPlan]) -> pd.DataFrame:
    rows = []
    for plan in plans:
        rows.append(
            {
                "strategy": plan.strategy,
                "strategy_label": plan.strategy_label,
                "total_cost": plan.total_estimated_cost,
                "avg_delivery_days": plan.average_delivery_days,
                "avg_quality_score": plan.average_quality_score,
                "logistics_score": plan.logistics_score,
                "selected_suppliers": plan.supplier_count,
                "split_strategy_used": plan.split_strategy_used,
                "main_tradeoff": plan.main_tradeoff,
                "confidence_level": plan.confidence_level,
                "risk_count": len(plan.risk_flags),
            }
        )
    return pd.DataFrame(rows)


def _recommended_plan(plans: list[ProcurementPlan], preferred_strategy: str) -> ProcurementPlan:
    by_key = {plan.strategy: plan for plan in plans}
    if preferred_strategy in by_key:
        return by_key[preferred_strategy]

    scored_rows = _strategy_table(plans)
    if scored_rows.empty:
        return ProcurementPlan(strategy="balanced", strategy_label=STRATEGY_LABELS["balanced"])
    scored_rows["total_cost"] = pd.to_numeric(scored_rows["total_cost"], errors="coerce")
    scored_rows["avg_delivery_days"] = pd.to_numeric(scored_rows["avg_delivery_days"], errors="coerce")
    scored_rows["avg_quality_score"] = pd.to_numeric(scored_rows["avg_quality_score"], errors="coerce")
    scored_rows["logistics_score"] = pd.to_numeric(scored_rows["logistics_score"], errors="coerce")

    cost_score = 1.0 - (scored_rows["total_cost"] - scored_rows["total_cost"].min()) / max(
        (scored_rows["total_cost"].max() - scored_rows["total_cost"].min()), 1e-9
    )
    lead_score = 1.0 - (scored_rows["avg_delivery_days"] - scored_rows["avg_delivery_days"].min()) / max(
        (scored_rows["avg_delivery_days"].max() - scored_rows["avg_delivery_days"].min()), 1e-9
    )
    scored_rows["recommendation_score"] = (
        0.35 * cost_score.fillna(0.5)
        + 0.25 * lead_score.fillna(0.5)
        + 0.25 * scored_rows["avg_quality_score"].fillna(0.0)
        + 0.15 * scored_rows["logistics_score"].fillna(0.0)
        - 0.03 * scored_rows["risk_count"].fillna(0.0)
    )
    top_key = scored_rows.sort_values("recommendation_score", ascending=False).iloc[0]["strategy"]
    return by_key[str(top_key)]


def run_procurement_recommendation(
    request_text: str,
    filters: dict[str, Any],
    data_source: str,
    buyer_inn: str = "7700000000",
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    parsed_request = parse_complex_procurement_request(request_text, filters)
    matching_mode = str(filters.get("matching_mode") or "mixed")

    item_candidates: dict[str, list[dict[str, Any]]] = {}
    ranked_offers_by_item: dict[str, list[SupplierOffer]] = {}
    flattened_rows: list[dict[str, Any]] = []
    source_snapshot = snapshot or build_source_snapshot(data_source)

    for item in parsed_request.items:
        retrieved = retrieve_suppliers_for_item(
            item,
            data_source=data_source,
            top_k=12,
            snapshot=source_snapshot,
            region=parsed_request.region,
            deadline=parsed_request.deadline,
        )
        ranked = rank_suppliers_for_item(item, retrieved, matching_mode=matching_mode)[:8]
        ranked_offers_by_item[item.item_id] = ranked
        item_candidates[item.item_id] = [offer.to_dict() for offer in ranked]
        for offer in ranked:
            row = offer.to_dict()
            row["item_id"] = item.item_id
            row["item_name"] = item.item_name
            flattened_rows.append(row)

    alternative_plans = compare_procurement_strategies(
        parsed_request.items,
        ranked_offers_by_item,
        allow_split=parsed_request.allow_split_strategy,
    )
    for plan in alternative_plans:
        request_level_risks: list[str] = []
        if parsed_request.budget is not None and plan.total_estimated_cost is not None:
            if float(plan.total_estimated_cost) > float(parsed_request.budget):
                request_level_risks.append("plan exceeds requested budget")
        if parsed_request.deadline is not None and plan.average_delivery_days is not None:
            if float(plan.average_delivery_days) > float(parsed_request.deadline):
                request_level_risks.append("average delivery exceeds requested deadline")
        if request_level_risks:
            plan.risk_flags = list(dict.fromkeys(plan.risk_flags + request_level_risks))
            plan.confidence_level = _plan_confidence(parsed_request.items, plan.allocations, plan.risk_flags)
    recommended = _recommended_plan(alternative_plans, parsed_request.preferred_strategy)
    explanation = generate_copilot_explanation(recommended, alternative_plans, parsed_request)
    strategy_table = _strategy_table(alternative_plans)

    parsed_request_dict = parsed_request.to_dict()
    parsed_request_dict["matching_mode"] = MATCHING_MODE_LABELS.get(_matching_mode_key(matching_mode), MATCHING_MODE_LABELS["mixed"])

    return {
        "parsed_request": parsed_request_dict,
        "parsed_items": [item.to_dict() for item in parsed_request.items],
        "item_candidates": item_candidates,
        "ranked_offers": pd.DataFrame(flattened_rows),
        "selected_strategy_result": recommended.to_dict(),
        "selected_strategy_plan": recommended.to_dict(),
        "strategy_table": strategy_table,
        "strategy_details": {plan.strategy: plan.to_dict() for plan in alternative_plans},
        "recommended_strategy_row": strategy_table[strategy_table["strategy"] == recommended.strategy].iloc[0].to_dict()
        if not strategy_table.empty and (strategy_table["strategy"] == recommended.strategy).any()
        else {
            "strategy": recommended.strategy,
            "strategy_label": recommended.strategy_label,
            "total_cost": recommended.total_estimated_cost,
            "avg_delivery_days": recommended.average_delivery_days,
            "avg_quality_score": recommended.average_quality_score,
            "logistics_score": recommended.logistics_score,
            "selected_suppliers": recommended.supplier_count,
        },
        "copilot": {
            "sections": {
                "Short recommendation": explanation.short_recommendation,
                "Why this strategy was selected": explanation.why_strategy_selected,
                "Why these suppliers were selected": explanation.why_suppliers_selected,
                "Quantity allocation explanation": explanation.quantity_allocation_explanation,
                "Trade-offs": explanation.tradeoffs,
                "What the user should clarify next": ", ".join(explanation.next_clarifications) or "No critical clarifications.",
            },
            "risk_flags": explanation.risk_flags,
            "confidence_level": explanation.confidence_level,
            "missing_information": explanation.missing_information,
            "next_clarifications": explanation.next_clarifications,
            "explanation_text": explanation.full_text,
        },
        "matching_mode_label": MATCHING_MODE_LABELS.get(_matching_mode_key(matching_mode), MATCHING_MODE_LABELS["mixed"]),
        "data_freshness_note": "live-data-ready / scheduled refresh",
        "buyer_inn": buyer_inn,
    }
