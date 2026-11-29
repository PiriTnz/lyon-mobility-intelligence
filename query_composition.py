"""Bounded planning vocabulary for ranking, reusable measures and derived results."""
from dataclasses import dataclass
import re
from typing import Literal


Metric = Literal["stop_count", "spatial_stop_count", "density", "coverage_300", "coverage_500",
                 "pmr_share", "iris_stop_sum", "iris_stop_min", "iris_stop_max", "iris_stop_mean"]
Derived = Literal["none", "difference", "ratio", "percent", "sum"]
Order = Literal["desc", "asc"]
Denominator = Literal["same_mode", "all_modes"]
ALL_MODES = (r"\b(?:all (?:transport |transit )?modes?|every (?:transport |transit )?mode|"
             r"all (?:recorded |transit )?stop points|tous (?:les )?modes(?: de transport)?|tous les transports)\b")

# These are source-column and unit contracts, never provider-supplied column names.
INDICATOR_MEASURES = {
    "density": ("density", "stops", "area_km2", "stop points/km²"),
    "coverage_300": ("percent", "covered_300m_km2", "area_km2", "%"),
    "coverage_500": ("percent", "covered_500m_km2", "area_km2", "%"),
    "pmr_share": ("percent", "pmr_positive", "pmr_known", "%"),
    "iris_stop_sum": ("sum", "stops", None, "stop points"),
    "iris_stop_min": ("min", "stops", None, "stop points"),
    "iris_stop_max": ("max", "stops", None, "stop points"),
    "iris_stop_mean": ("mean", "stops", None, "stop points/IRIS"),
}
METRIC_LABELS = {
    "stop_count": ("Points d’arrêt distincts", "Distinct stop points"),
    "spatial_stop_count": ("Points d’arrêt dans la géométrie", "Stop points inside the boundary"),
    "density": ("Densité d’arrêts", "Stop density"),
    "coverage_300": ("Couverture à 300 m", "Coverage at 300 m"),
    "coverage_500": ("Couverture à 500 m", "Coverage at 500 m"),
    "pmr_share": ("Part PMR parmi les statuts connus", "Accessible share among known statuses"),
    "iris_stop_sum": ("Somme des arrêts par IRIS", "Sum of IRIS stop counts"),
    "iris_stop_min": ("Minimum d’arrêts par IRIS", "Minimum IRIS stop count"),
    "iris_stop_max": ("Maximum d’arrêts par IRIS", "Maximum IRIS stop count"),
    "iris_stop_mean": ("Moyenne d’arrêts par IRIS", "Mean IRIS stop count"),
}
STOP_QUERY = r"\b(?:stops?|arrets?|boarding points?)\b"
SHARE_QUERY = r"\b(?:share|proportion|percent\w*|part|fraction|pourcentage)\b"


def requires_verified_plan(text):
    if not re.search(STOP_QUERY, text):
        return False
    return bool(unresolved_stop_modifier(text) or re.search(r"\b(?:tram\w*|metro|funicular|funiculaire|train|rail|near|nearby|autour|pres de|"
                          r"within|excluding|exclude|except|without|sans|sauf|hors|weekday|weekend|"
                          r"with shelters|avec abris|on route|on line|physical|physiques?)\b", text)
                or re.search(SHARE_QUERY, text) and re.search(r"\b(?:combined|together|ensemble)\b", text))


def unresolved_stop_modifier(text):
    """Admit supported service language explicitly; arbitrary attributes need evidence."""
    if not re.search(STOP_QUERY, text):
        return False
    return bool(re.search(
        r"\b(?:with|avec)\b(?! (?:the (?:most|highest|largest|fewest|lowest)|le (?:plus|moins)|"
        r"(?:tram(?:way)?|bus|metro|funicular) service|(?:a )?spatial join|une jointure spatiale)\b)"
        r"|\b(?:equipes?|equipped|fitted|having|amenit(?:y|ies)|whose|(?:that|which) (?:have|has)|qui (?:ont|a)|"
        r"only|exclusively|uniquement|exclusivement|excluding|exclude|except|without|sans|sauf|hors|"
        r"not (?:served|bus|tram\w*|metro|accessible)|"
        r"non (?:desservis?|accessibles?|tram\w*)|by (?:route|line)|par ligne|"
        r"per (?:kilomet(?:er|re)s?|miles?|person|resident|route|line|hour)|par (?:habitant|heure|kilometre))\b", text))


@dataclass(frozen=True)
class Ranking:
    order: Order = "desc"
    limit: int = 1
    share: bool = False
    denominator: Denominator = "same_mode"


def ranking_spec(text):
    asc = bool(re.search(r"\b(?:bottom|fewest|lowest|least|smallest|moins|plus petit)\b", text))
    desc = bool(re.search(r"\b(?:top|most|highest|largest|descending|decroissant|le plus|plus grand)\b", text))
    if asc and desc:
        return None
    quantity = r"(\d+|one|two|three|four|five|six|seven|eight|nine|un|une|deux|trois|quatre|cinq|sept|huit|neuf)"
    k = re.search(rf"\b(?:top|bottom|first|last) {quantity}\b|\b(?:les|the) {quantity} (?:arrondissements|lyon districts|districts|premiers|derniers)\b", text)
    token = next((value for value in k.groups() if value), None) if k else None
    words = {word: i for i, group in enumerate(("", "one un une", "two deux", "three trois",
             "four quatre", "five cinq", "six", "seven sept", "eight huit", "nine neuf")) for word in group.split()}
    limit = int(token) if token and token.isdigit() else words.get(token, 1)
    if not k and re.search(r"\b(?:rank\w*|classement|group\w*|par arrondissement)\b", text):
        limit = 9
    share = bool(re.search(SHARE_QUERY, text))
    if not 1 <= limit <= 9 or (share and not (
            re.search(r"\b(?:ensemble|combined|together|collectively)\b", text)
            and re.search(r"\b(?:total|all lyon|whole city)\b", text))):
        return None
    if share and re.search(r"\b(?:region|metropole|metropolitan)\b", text):
        return None
    return Ranking("asc" if asc else "desc", limit, share,
                   "all_modes" if share and re.search(ALL_MODES, text) else "same_mode")


def rank_rows(counts, spec):
    """Competition rank, stable code ordering, ties included at the boundary."""
    ordered = sorted(counts.items(), key=lambda item: (
        -item[1] if spec.order == "desc" else item[1], item[0]))
    ranks = {}
    return [{"scope": scope, "value": value, "rank": ranks.setdefault(value, index)}
            for index, (scope, value) in enumerate(ordered, 1)]


@dataclass(frozen=True)
class Composition:
    metrics: tuple = ()
    derived: Derived = "none"
    invalid: bool = False


def composition_spec(text):
    """Recognize explicitly requested metrics; leave legacy single operations alone."""
    coverage = bool(re.search(r"\b(?:coverage|couverture)\b", text))
    density = bool(re.search(r"\b(?:density|densite)\b", text))
    pmr = bool(re.search(r"\b(?:pmr|accessibility|accessibilite|accessibles?)\b", text))
    count = bool(re.search(STOP_QUERY, text) and re.search(
        r"\b(?:how many|number of|count(?:s)?|combien|nombre d|decompte|total|compare|comparer)\b", text))
    spatial = bool(re.search(r"\b(?:spatial join|jointure spatiale)\b", text))
    radii = re.findall(r"\b(\d+)\s*(?:m|meters?|metres?)\b", text)
    operations = [name for name, pattern in (
        ("sum", r"\b(?:combined total|total cumule|total ensemble)\b"),
        ("difference", r"\b(?:difference|ecart)\b"),
        ("ratio", r"\bratio\b"),
        ("percent", r"\b(?:percentage of (?:the other|one)|pourcentage de l autre|ratio as a percentage|ratio en pourcentage)\b"),
    ) if re.search(pattern, text)]
    if "percent" in operations and "ratio" in operations:
        operations.remove("ratio")
    aggregate = []
    if re.search(r"\b(?:per iris|par iris|des iris|iris stop counts)\b", text) and re.search(STOP_QUERY, text):
        aggregate = [name for name, words in (
            ("sum", "sum|somme"), ("min", "minimum|min"), ("max", "maximum|max"),
            ("mean", "average|avg|mean|moyenne"),
        ) if re.search(rf"\b(?:{words})\b", text)]
    metrics = []
    if (count and (not pmr or coverage or density or spatial)) or spatial:
        if not aggregate and (not (coverage or density) or re.search(
                r"\b(?:stop counts?|number of (?:\w+ ){0,2}stops|how many|nombre de points|combien|nombre d arrets)\b", text)):
            metrics.append("spatial_stop_count" if spatial else "stop_count")
    metrics.extend(f"iris_stop_{op}" for op in aggregate)
    if density:
        metrics.append("density")
    if coverage:
        metrics.extend(f"coverage_{r}" for r in ("300", "500") if r in radii)
    if pmr and re.search(r"\b(?:known (?:pmr )?statuses|statuts (?:pmr )?connus)\b", text):
        metrics.append("pmr_share")
    extra_request = (count or coverage or density or pmr) and bool(re.search(
        r"\b(?:and|et) (?:what|how many|which|combien|quel\w*|give|show|calculate|provide|donnez|"
        r"calculez|indiquez|routes?|lines?|lignes?|stations?|ridership|travel time|temps de trajet)\b", text))
    active = (spatial or bool(aggregate) or bool(operations) or len(metrics) > 1 or extra_request or
              ("pmr_share" in metrics and not re.search(r"\b(?:how many|combien)\b", text)) or
              (coverage and (density or pmr or count and re.search(r"\b(?:and|et)\b", text))))
    if not active:
        return None
    invalid = (not metrics or len(metrics) > 5 or len(operations) > 1 or
               extra_request and len(metrics) < 2 and not operations
               or coverage and (not radii or any(r not in {"300", "500"} for r in radii))
               or pmr and "pmr_share" not in metrics
               or re.search(SHARE_QUERY, text) and "pmr_share" not in metrics and "percent" not in operations
               or re.search(r"\b(?:travel time|temps de trajet|rank\w*|classement|top|bottom|highest|lowest|"
                            r"excluding|exclude|except|without|sans|sauf|hors|physical|physiques?|near|autour|pres de|"
                            r"weekday|weekend|only|uniquement|corr[ée]lation|weighted|pondere|median|mediane|"
                            r"change|variation|increase|decrease|augmentation|baisse|more than|at least|"
                            r"with shelters|avec abris|cost|cout|price|prix|"
                            r"(?:and|et) (?:routes?|lines?|lignes?|stations?|ridership|passengers|voyageurs))\b", text))
    return Composition(tuple(metrics), operations[0] if operations else "none", bool(invalid))
