"""Русские подписи и автономный отчёт по результатам проверки Evidently."""
from pathlib import Path

import numpy as np
from jinja2 import Template

# Ключи совпадают с именами столбцов обеих обученных моделей.
FEATURES = {
    "n_7": (
        "Число операций за 7 дней до заявки",
        "Считаем операции, от которых до заявки прошло не больше 7 дней. Седьмой день включаем.",
        "Из четырёх операций подходят две, за 5 и за 1 день до заявки. Значение признака равно 2."
    ),
    "share_30": (
        "Доля операций за 30 дней до заявки",
        "Число операций за последние 30 дней включительно делим на число всех операций в доступной истории.",
        "Самая ранняя операция была за 19 дней до заявки. В интервал попали 4 из 4, доля равна 100 %."
    ),
    "share_90": (
        "Доля операций за 90 дней до заявки",
        "Число операций за последние 90 дней включительно делим на число всех операций в доступной истории.",
        "В интервал попали 4 из 4 операций, то есть 100 %. Если добавить операцию за 120 дней до заявки, получится 4 из 5, или 80 %."
    ),
    "night_share": (
        "Доля ночных операций",
        "Доля операций с 00:00 до 05:59 по времени из набора данных. Операции с 06:00 уже не учитываются как ночные.",
        "Из операций в 14, 19, 3 и 15 часов только одна прошла ночью. Доля равна 1 из 4, или 25 %."
    ),
    "share_currency_2": (
        "Доля операций с кодом валюты 2",
        "Считаем, в какой части операций поле currency равно 2. Валюту по этому коду без словаря определить нельзя.",
        "Коды валют по порядку равны 1, 1, 2 и 1. Код 2 встречается один раз. Доля равна 25 %."
    ),
    "share_day_of_week_6": (
        "Доля операций с кодом дня недели 6",
        "Доля операций, у которых day_of_week равен 6. В данных нет подтверждённого соответствия кода 6 конкретному дню недели.",
        "Коды дней недели равны 3, 5, 6 и 3. Одна из четырёх операций имеет код 6. Доля равна 25 %."
    ),
    "share_operation_type_2": (
        "Доля операций с кодом типа 2",
        "Доля операций, у которых поле operation_type равно 2. Название типа в наборе данных не указано.",
        "Коды типов равны 2, 1, 2 и 1. Код 2 встречается в двух операциях из четырёх. Доля равна 50 %."
    ),
    "mcc_unique": (
        "Число разных категорий продавцов",
        "Считаем уникальные коды категорий продавцов (MCC) в истории заявки. Повторные операции в одной категории дают один код.",
        "В истории встречаются коды 2, 4, 9 и 2. Разных категорий три."
    ),
    "gap_median": (
        "Медиана интервалов между операциями",
        "Для каждой заявки сортируем интервалы от предыдущей операции в часах и берём значение посередине. При чётном числе интервалов усредняем два центральных.",
        "Упорядоченные интервалы равны 5, 12, 32 и 36 часам. Полусумма 12 и 32 равна 22 часам."
    ),
    "gap_mean": (
        "Средний интервал между операциями",
        "Сумму известных интервалов от предыдущей операции в часах делим на их количество.",
        "Значения 36, 5, 32 и 12 часов в сумме дают 85 часов. Средний интервал равен 21,25 часа."
    ),
    "amount_median": (
        "Медиана нормированных сумм операций",
        "Берём центральную сумму в упорядоченном ряду. Суммы приведены к шкале исходного набора данных, поэтому их нельзя читать как суммы в рублях.",
        "После сортировки получаем 0,05, 0,11, 0,19 и 0,29. Среднее двух центральных сумм равно 0,15."
    ),
    "amount_std": (
        "Стандартное отклонение сумм операций",
        "Показывает разброс нормированных сумм вокруг среднего внутри одной заявки. Используем выборочное стандартное отклонение. Нужны хотя бы две известные суммы.",
        "Для четырёх операций средняя сумма равна 0,16. Стандартное отклонение составляет примерно 0,104."
    )
}

for category, example in [(2, "2 из 4 операций, или 50 %"), (4, "1 из 4 операций, или 25 %"), (9, "1 из 4 операций, или 25 %")]:
    FEATURES[f"share_mcc_{category}"] = (
        f"Доля операций у продавцов с кодом MCC {category}",
        f"Доля операций в категории продавца с кодом {category}. Категории перекодированы, поэтому обычный справочник MCC здесь неприменим.",
        f"Коды категорий равны 2, 4, 9 и 2. На код {category} приходится {example}."
    )

FEATURE_LABELS = {key: info[0] for key, info in FEATURES.items()}


def number(value, digits=2):
    if not np.isfinite(value):
        return "Нет данных"
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def measure(key, value):
    if key.startswith("share_") or key == "night_share":
        return number(value * 100, 3) + " %"
    if key.startswith("gap_"):
        return number(value) + " ч"
    return number(value, 4 if key.startswith("amount_") else 2)


def distributions(key, reference, current):
    """Доли заявок по общим интервалам. В каждой группе своя численность."""
    groups = [reference.dropna().to_numpy(), current.dropna().to_numpy()]
    edges = np.histogram_bin_edges(np.concatenate(groups), bins=16)
    shares = [np.histogram(values, bins=edges)[0] / max(1, len(values)) for values in groups]
    peak = max(np.max(shares), 1e-12)
    bars = []
    for i, (left, right) in enumerate(zip(*shares)):
        bounds = f"{measure(key, edges[i])} … {measure(key, edges[i + 1])}"
        label = f"{bounds}. Эталон {number(left * 100)} %, проверка {number(right * 100)} %"
        bars.append((round(left / peak * 100, 2), round(right / peak * 100, 2), label))
    return bars, measure(key, edges[0]), measure(key, edges[-1]), number(peak * 100) + " %"


def make_row(key, reference, current, test):
    title, description, example = FEATURES[key]
    p_value = test["drift_score"]
    bars, minimum, maximum, peak = distributions(key, reference, current)
    return {
        "key": key, "title": title, "description": description, "example": example,
        "changed": test["drift_detected"], "p_value": "< 0,00001" if p_value < 0.00001 else number(p_value, 5),
        "reference": measure(key, reference.mean()), "current": measure(key, current.mean()),
        "medians": [measure(key, values.median()) for values in (reference, current)],
        "missing": [number(values.isna().sum(), 0) for values in (reference, current)],
        "bars": bars, "minimum": minimum, "maximum": maximum, "peak": peak
    }


def save_report(reference, current, drift, result, destination):
    rows = [make_row(key, reference[key], current[key], drift[key]) for key in FEATURES]
    template = Template(Path(__file__).with_name("drift.html").read_text(encoding="utf-8"), autoescape=True)
    threshold = next(iter(drift.values()))["stattest_threshold"]
    page = template.render(rows=rows, result=result, reference_size=len(reference), number=number, threshold=threshold)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(page, encoding="utf-8")
    temporary.replace(destination)
