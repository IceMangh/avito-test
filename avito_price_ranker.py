import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
FILES = ("train.csv", "val.csv", "test.csv")
NONE = "NONE"
CONTEXT_RADIUS = 60


def load_data():
    options = dict(dtype=str, keep_default_na=False)
    paths = [ROOT / name for name in FILES]
    if all(path.exists() for path in paths):
        frames = [pd.read_csv(path, **options) for path in paths]
    else:
        with ZipFile(ROOT / "Данные_для_кандидатов.zip") as archive:
            frames = [pd.read_csv(archive.open(name), **options) for name in FILES]
    for frame in frames:
        frame["messages"] = frame["payload"].map(json.loads)
    return frames


# Извлечение цен

SPACE = r"[ \t\u00a0\u202f]"
NUMBER = rf"\d+(?:(?:{SPACE}+|[.,])\d{{3}}(?!\d))*(?:[.,]\d+)?"
SERVICE_TOKEN = re.compile(r"<[^<>\n]*>|\\u[0-9a-f]{4}", re.I)
NUMBER_WORDS = {
    "один": 1, "одну": 1, "два": 2, "две": 2, "пару": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "полтора": 1.5, "полторы": 1.5, "сто": 100, "двести": 200,
    "триста": 300, "трехсот": 300, "трёхсот": 300, "двестиписят": 250,
    "пятьсот": 500, "пятьдесят": 50, "полтинник": 50, "сотку": 100,
    "косарь": 1000, "тысяча": 1000, "тысячу": 1000, "тыщу": 1000,
    "миллион": 1_000_000, "мильон": 1_000_000, "лям": 1_000_000, "лимон": 1_000_000,
}
MILLION = r"млн|миллион(?:а|ов)?|милион(?:а|ов)?|мильон|мил|мл|лям(?:а|ов)?|лимон(?:а|ов)?|кк|м"
THOUSAND = r"тысяч(?:а|и|у|е)?|тыщ(?:а|и|у)?|тысч|тыр|тыс|[кkт]"
CURRENCY = r"(?:руб(?:лей|ля|ль)?|рэ|р|доллар(?:ов|а)?)(?![^\W\d_])|[₽$€]"
# Границы групп позволяют сохранить число с единицами и без них.
PRICE = re.compile(
    rf"(?P<number>(?<!\d){NUMBER}|\b(?:{'|'.join(NUMBER_WORDS)})\b)"
    rf"(?P<scale>{SPACE}*(?:{MILLION}|{THOUSAND})(?=(?![^\W\d_])|р\b|руб))?"
    rf"(?P<currency>{SPACE}*\.?{SPACE}*(?:{CURRENCY}))?",
    re.I,
)
RANGE = re.compile(r"\s*(?:[-–—−]|до)\s*", re.I)
PRICE_SUFFIX = re.compile(
    r"\s*(?:[+/]\s*(?:ку|коммуналк\w*|мес(?:яц)?|час)|\s+(?:с\s+ку|максимум|потолок|нал))(?!\w)",
    re.I,
)


def amount_of(number, scale=1):
    word_value = NUMBER_WORDS.get(number.lower())
    if word_value is not None:
        return word_value
    parts = re.split("[.,]", re.sub(SPACE, "", number))
    grouped = all(len(part) == 3 for part in parts[1:])
    # «1,500 млн» читаем как 1,5 млн, а «1,500» как 1500.
    decimal_millions = scale == 1_000_000 and len(parts) == 2
    if grouped and not decimal_millions:
        return float("".join(parts))
    return float("".join(parts[:-1]) + "." + parts[-1])


def apply_scale(amount, scale):
    return amount * scale if amount < scale else amount


def extract_prices(text):
    # Маскируем служебные токены с сохранением позиций в оригинале.
    masked = SERVICE_TOKEN.sub(lambda match: "\0" * len(match[0]), text)
    amounts, mentions = {}, []
    for match in PRICE.finditer(masked):
        start = match.start()
        unit = (match["scale"] or "").strip()
        scale = 1
        if unit:
            scale = 1_000_000 if re.fullmatch(MILLION, unit, re.I) else 1000
        amount = apply_scale(amount_of(match["number"], scale), scale)

        for part in ("number", "scale", "currency"):
            if match[part] is None:
                continue
            end = match.end(part)
            bare_number = part == "number"
            value = amount_of(match["number"]) if bare_number else amount
            amounts[start, end] = value, 1 if bare_number else scale, part == "currency"
            if not bare_number and masked[end:end + 1] == ".":
                amounts[start, end + 1] = amounts[start, end]

        end = match.end()
        mentions.append((start, end, amount, scale, bool(match["currency"])))
        suffix = PRICE_SUFFIX.match(masked, end)
        if suffix:
            amounts[start, suffix.end()] = amounts[start, end]

    for first, second in zip(mentions, mentions[1:]):
        start, end, first_amount, first_scale, first_currency = first
        next_start, next_end, next_amount, next_scale, next_currency = second
        gap = masked[end:next_start]
        currency = first_currency or next_currency
        if RANGE.fullmatch(gap):
            # В «60–80 к» обе границы выражены в тысячах.
            if first_scale == 1:
                first_amount = apply_scale(first_amount, next_scale)
            if next_scale == 1:
                next_amount = apply_scale(next_amount, first_scale)
            amounts[start, next_end] = max(first_amount, next_amount), max(first_scale, next_scale), currency
            amounts[start, end] = first_amount, first_scale, first_currency
            amounts[next_start, next_end] = next_amount, next_scale, next_currency
        elif (not gap or gap.isspace()) and 0 < next_amount < 1_000_000:
            if first_amount >= 1_000_000 and first_amount % 1_000_000 == 0:
                # «1 млн 200» дополняем до 1 200 000.
                amounts[start, next_end] = first_amount + apply_scale(next_amount, 1000), 1_000_000, currency
    return amounts


# Признаки кандидатов

KEYWORD_PATTERNS = {
    "buy": r"куплю|купим|купить|приобрест[иь]",
    "take": r"забер\w*|возьм\w*|беру|берём",
    "give": r"отда\w*|уступ\w*|продад\w*",
    "budget": r"максимум|потолок|предел\w*|бюджет\w*|край\w*|не\s+(?:выше|больше)",
    "ready": r"готов\w*|предлага\w*|могу|можем|устро\w*|подойд\w*|договор\w*",
    "discount": r"скид\w*|скин\w*|торг\w*|дорог\w*",
    "extras": r"достав\w*|доплат\w*|обмен\w*|пересыл\w*|сверху",
    "price": r"цен\w*|стоимост\w*|стоит|сумм\w*|запла\w*",
    "preposition": r"за|до",
    "total_cost": (
        r"за\s+(?:вс[её]|всю\s+работу|весь\s+объ[её]м)|под\s+ключ|общ(?:ая|ую)\s+(?:стоимость|сумму)|итого"
    ),
    "service_fee": (
        r"(?:с|без)\s+материал\w*|за\s+(?:выезд|работу|час|метр|квадрат|единицу|штуку)|расходник\w*"
    ),
}
KEYWORDS = {
    name: re.compile(rf"\b(?:{pattern})\b", re.I)
    for name, pattern in KEYWORD_PATTERNS.items()
}
OFFER_KEYWORDS = ("take", "give", "buy", "budget", "ready")
NONPRICE_AFTER = re.compile(
    r"^\s*(?:%|лет\b|г(?:од\w*)?\b|шт\b|штук\w*\b|см\b|мм\b|км\b|кг\b|"
    r"час\w*\b|этаж\w*\b|мест\w*\b|гб\b|gb\b|м[²2]\b)",
    re.I,
)
NONPRICE_BEFORE = re.compile(r"(?:\b(?:размер|рост|пробег|этаж|айфон|iphone|модель)\s*|[#№])$", re.I)
REPLY = re.compile(r"\b(?:да|нет|ладно|давайте|соглас\w*|дорого|торг\w*|цен\w*)\b", re.I)


def keyword_distance(spans, start, end):
    # Отрицательное расстояние указывает на слово слева. 81 означает, что рядом слова нет.
    offsets = [
        right - start - 1 if right <= start else max(0, left - end + 1)
        for left, right in spans
    ]
    nearest = min(offsets, key=abs, default=81)
    return nearest if abs(nearest) <= 80 else 81


def candidates_for(chat_id, vertical, messages):
    texts = [message["text"] for message in messages]
    sides = [message["side"] for message in messages]
    extracted = [extract_prices(text) for text in texts]
    buyer = [(index, *span, *price) for index, amounts in enumerate(extracted) if not sides[index]
             for span, price in amounts.items()]
    values = sorted({amount for _, _, _, amount, *_ in buyer}, reverse=True)
    mentions = {(index, start) for index, start, *_ in buyer}
    shared = dict(
        chat_id=chat_id, vertical=vertical, messages=len(texts), candidates=len(buyer),
        mentions=len(mentions), buyer_max=values[0] if values else np.nan,
    )
    if not buyer:
        yield dict(shared, candidate=NONE, is_none=1, context="")
        return

    ranks = {amount: rank for rank, amount in enumerate(values, 1)}
    amount_mentions = {(index, amount) for index, _, _, amount, *_ in buyer}
    repeats = Counter(amount for _, amount in amount_mentions)
    per_message = Counter(index for index, _ in mentions)
    longest_end = {(index, start): end
                   for index, start, end, *_ in sorted(buyer, key=lambda row: row[2])}
    keywords = [
        {name: [match.span() for match in pattern.finditer(text)] for name, pattern in KEYWORDS.items()}
        for text in texts
    ]
    seller_prices = {}
    for index, amounts in enumerate(extracted):
        if sides[index] and amounts:
            # Для сравнения с продавцом используем полную запись каждой суммы.
            longest = {start: amounts[start, end][0] for start, end in sorted(amounts, key=lambda span: span[1])}
            seller_prices[index] = np.array(list(set(longest.values())))
    offer_count = sum(any(words[name] for name in OFFER_KEYWORDS)
                      for index, words in enumerate(keywords) if not sides[index])
    shared.update(buyer_messages=sides.count(False), seller_numbers=len(seller_prices),
                  offer_messages=offer_count)
    yield dict(shared, candidate=NONE, is_none=1, context="")

    maximum, minimum = values[0], values[-1]
    for index, start, end, amount, scale, currency in buyer:
        text = texts[index]
        value, prefix, suffix = text[start:end], text[:start], text[end:]
        row = dict(
            shared, candidate=value, is_none=0, context=text[max(0, start - CONTEXT_RADIUS):end + CONTEXT_RADIUS],
            message_index=index, start=start, end=end, amount=amount, scale=scale, currency=currency,
            digits=sum(char.isdigit() for char in value), rank=ranks[amount],
            to_max=amount / maximum if maximum else np.nan, to_min=amount / minimum if minimum else np.nan,
            message_position=index / max(1, len(texts) - 1), position=start / max(1, len(text)),
            message_length=len(text), extension=longest_end[index, start] - end,
            message_mentions=per_message[index], repeats=repeats[amount],
            only_amount=not (prefix + suffix).strip(" .!?(),\n\t"),
            nonprice=bool(NONPRICE_AFTER.match(suffix) or NONPRICE_BEFORE.search(prefix[-40:])),
            question="?" in text[max(0, start - 30):end + 40],
            attached_letter=bool(prefix[-1:].isalpha() or suffix[:1].isalpha()),
        )
        row.update({name: keyword_distance(spans, start, end) for name, spans in keywords[index].items()})
        for name, neighbor in (("prev", index - 1), ("next", index + 1)):
            if 0 <= neighbor < len(texts):
                row[name + "_reply"] = bool(REPLY.search(texts[neighbor]))
                row[name + "_seller"] = sides[neighbor]

        before = max((i for i in seller_prices if i < index), default=None)
        after = min((i for i in seller_prices if i > index), default=None)
        for name, neighbor in (("before", before), ("after", after)):
            if neighbor is not None:
                ratios = np.log10((amount + 1) / (seller_prices[neighbor] + 1))
                row[name + "_ratio"] = ratios[np.abs(ratios).argmin()]
        yield row


def build_candidates(chats):
    rows = pd.DataFrame([
        candidate
        for chat in chats.itertuples()
        for candidate in candidates_for(chat.chat_id, chat.vertical, chat.messages)
    ])
    if "target" in chats:
        targets = rows["chat_id"].map(chats.set_index("chat_id")["target"])
        rows["label"] = rows["candidate"].eq(targets).astype(int)
    return rows


# Ранжирование

def ranker_inputs(candidates, features):
    numeric = {name: "float32" for name in features if name != "vertical"}
    return candidates.reindex(columns=features).astype(numeric)


def ranker_pool(candidates, features):
    # Для обучения нужны группы с положительным и отрицательным кандидатом.
    labeled = candidates.groupby("chat_id")["label"].transform("nunique").eq(2)
    rows = candidates.loc[labeled]
    return Pool(
        ranker_inputs(rows, features), label=rows["label"],
        group_id=rows["chat_id"], cat_features=["vertical"],
    )


def fit_ranker(train_pool, dev_pool):
    model = CatBoostRanker(
        loss_function="YetiRank", eval_metric="NDCG:top=1", iterations=1400,
        learning_rate=0.075, depth=6, random_seed=SEED, task_type="CPU",
        thread_count=6, allow_writing_files=False,
    )
    return model.fit(train_pool, eval_set=dev_pool, early_stopping_rounds=100, verbose=False)


def score_candidates(ranker, candidates, features):
    scores = ranker.predict(ranker_inputs(candidates, features))
    return candidates.assign(score=scores)


# Выбор между лучшей ценой и NONE

PRICE_THRESHOLD = 0.45
AGREE = re.compile(r"\b(?:да|ладно|давайте|соглас\w*|договорились|подойд\w*|хорошо|устро\w*)\b", re.I)
REFUSE = re.compile(r"\b(?:нет|мало|дорог\w*|не\s+(?:могу|готов\w*|интересно|устра\w*))\b", re.I)
SELECTOR_NUMERIC = [
    "score_margin", "price_gap", "digits", "candidates", "seller_agree", "seller_refuse",
    "amount", "currency", "nonprice", "only_amount", "message_position",
]


def best_prices(scored, chats):
    prices = scored.loc[scored["candidate"].ne(NONE)].sort_values("score", ascending=False, kind="stable")
    prices = prices.drop_duplicates(["chat_id", "candidate"])
    best = prices.drop_duplicates("chat_id").set_index("chat_id")
    second = prices.groupby("chat_id", sort=False).nth(1).set_index("chat_id")["score"]
    none = scored.loc[scored["candidate"].eq(NONE)].set_index("chat_id")["score"]

    messages = chats.set_index("chat_id")["messages"]
    following = [messages[row.Index][int(row.message_index) + 1:] for row in best.itertuples()]
    replies = [next((message["text"] for message in tail if message["side"]), "") for tail in following]

    return best.assign(
        score_margin=best["score"] - none,
        price_gap=best["score"] - second,
        seller_agree=[bool(AGREE.search(text)) for text in replies],
        seller_refuse=[bool(REFUSE.search(text)) for text in replies],
    )


def selector_inputs(prices):
    contexts = []
    for row in prices.itertuples():
        start = min(int(row.start), CONTEXT_RADIUS)
        end = start + len(row.candidate)
        text = row.context[:start] + " сумма " + row.context[end:]
        text = SERVICE_TOKEN.sub(" ", text.lower().replace("ё", "е"))
        contexts.append(re.sub(r"\d+", " число ", text))

    numeric = prices[SELECTOR_NUMERIC].astype(float).fillna(0)
    gaps = ["score_margin", "price_gap"]
    numeric[gaps] = numeric[gaps].clip(-7, 7)
    numeric["amount"] = np.log1p(numeric["amount"])
    return numeric.assign(buyer_context=contexts, vertical=prices["vertical"])


def train_selector(train, candidates, features):
    strata = train["vertical"] + train["target"].eq(NONE).astype(str)
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    held_predictions = []
    for fit_idx, held_idx in folds.split(train, strata):
        held = train.iloc[held_idx]
        fit, dev = train_test_split(
            train.iloc[fit_idx], test_size=0.12, random_state=SEED, stratify=strata.iloc[fit_idx],
        )
        fit_rows, dev_rows, held_rows = [
            candidates.loc[candidates["chat_id"].isin(chats["chat_id"])]
            for chats in (fit, dev, held)
        ]
        ranker = fit_ranker(ranker_pool(fit_rows, features), ranker_pool(dev_rows, features))
        scored = score_candidates(ranker, held_rows, features)
        held_predictions.append(best_prices(scored, held))

    vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=5, max_features=40000, sublinear_tf=True,
    )
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), SELECTOR_NUMERIC),
        ("text", vectorizer, "buyer_context"),
        ("vertical", OneHotEncoder(handle_unknown="ignore"), ["vertical"]),
    ], sparse_threshold=1.0)
    selector = make_pipeline(preprocess, LogisticRegression(solver="liblinear", C=1, random_state=SEED))
    oof = pd.concat(held_predictions)
    return selector.fit(selector_inputs(oof), oof["label"])


def select_prices(selector, scored, chats):
    none = scored.loc[scored["candidate"].eq(NONE)].set_index("chat_id")
    best = best_prices(scored, chats)
    if best.empty:
        return none
    probability = selector.predict_proba(selector_inputs(best))[:, 1]
    accepted = best.loc[probability >= PRICE_THRESHOLD]
    return pd.concat([accepted, none.loc[~none.index.isin(accepted.index)]])


# Оценка и выгрузка

def metrics(target, prediction):
    has_price = target.ne(NONE)
    predicted_price = prediction.ne(NONE)
    correct = target.eq(prediction)
    precision, recall, f1, _ = precision_recall_fscore_support(
        has_price, predicted_price, average="binary", zero_division=0,
    )
    exact_f1 = 2 * (has_price & correct).sum() / max(1, has_price.sum() + predicted_price.sum())
    return {
        "EM": correct.mean(), "EM NONE": correct[~has_price].mean(), "EM цены": correct[has_price].mean(),
        "Precision": precision, "Recall": recall, "F1 наличия": f1, "F1 точной цены": exact_f1,
    }


def evaluate(val, candidates, scored, prediction):
    best = scored.groupby("chat_id", sort=False)["score"].idxmax()
    maximum = candidates.assign(length=candidates["candidate"].str.len()).sort_values(
        ["amount", "length"], ascending=False, kind="stable",
    )
    result = val.set_index("chat_id")[["target", "vertical"]].assign(
        ranker=scored.loc[best].set_index("chat_id")["candidate"],
        selector=prediction["candidate"],
        maximum=maximum.drop_duplicates("chat_id").set_index("chat_id")["candidate"],
        always_none=NONE,
        oracle=candidates.groupby("chat_id")["label"].max().astype(bool),
    )
    methods = {"Всегда NONE": "always_none", "Максимальная сумма": "maximum",
               "Ранкер": "ranker", "Два этапа": "selector"}
    overall = {name: metrics(result["target"], result[column]) for name, column in methods.items()}
    print(pd.DataFrame(overall).T.round(4).to_string())

    categories = {}
    for name, group in result.groupby("vertical"):
        actual = group["target"]
        categories[name] = {
            "EM": actual.eq(group["selector"]).mean(),
            "F1 ранкера": metrics(actual, group["ranker"])["F1 точной цены"],
            "F1 точной цены": metrics(actual, group["selector"])["F1 точной цены"],
            "Oracle": group.loc[actual.ne(NONE), "oracle"].mean(),
        }
    categories = pd.DataFrame(categories).T
    print("\nКачество по категориям\n" + categories.round(4).to_string())
    print(f"Макро-F1 точной цены на val: {categories['F1 ранкера'].mean():.5f} → "
          f"{categories['F1 точной цены'].mean():.5f}")
    print(f"Oracle Recall val: {result.loc[result['target'].ne(NONE), 'oracle'].mean():.2%}")

    errors = result.loc[result["target"].ne(result["selector"])].copy()
    errors["type"] = np.select(
        [~errors["oracle"], errors[["target", "selector"]].eq(NONE).any(axis=1)],
        ["Извлечение", "Выбор NONE"], default="Ранжирование",
    )
    for kind, group in errors.groupby("type"):
        example = group.iloc[0]
        print(f"{kind}: {len(group)}. Пример {example.name}: {example.target!r} → {example.selector!r}")


def save_submission(test, prediction):
    answer = test[["chat_id"]].assign(target_price=test["chat_id"].map(prediction["candidate"]))
    assert len(answer) == len(prediction) and answer["chat_id"].is_unique
    assert answer["target_price"].notna().all() and answer["target_price"].ne("").all()

    answer.to_csv(ROOT / "answer.csv", index=False)
    print(f"answer.csv: {len(answer)} строк, chat_id уникальны, пропусков нет.")


def main():
    train, val, test = load_data()
    unique_label = train.groupby("chat_id")["target"].transform("nunique").eq(1)
    train = train.loc[unique_label].drop_duplicates("chat_id")
    overlaps = train["chat_id"].isin(val["chat_id"]) | train["payload"].isin(val["payload"])
    train = train.loc[~overlaps]

    train_rows, val_rows, test_rows = (build_candidates(chats) for chats in (train, val, test))
    prices = train.loc[train["target"].ne(NONE), "chat_id"]
    coverage = train_rows.groupby("chat_id")["label"].max().reindex(prices).mean()
    print(f"Диалогов train/val/test: {len(train)}/{len(val)}/{len(test)}. Oracle Recall train: {coverage:.2%}")

    features = [name for name in train_rows if name not in {"chat_id", "candidate", "context", "label"}]
    selector = train_selector(train, train_rows, features)
    train_pool = ranker_pool(train_rows, features)
    ranker = fit_ranker(train_pool, ranker_pool(val_rows, features))

    scored_val = score_candidates(ranker, val_rows, features)
    evaluate(val, val_rows, scored_val, select_prices(selector, scored_val, val))
    importance = pd.Series(ranker.get_feature_importance(train_pool, type="PredictionValuesChange"), index=features)
    print("\nВажность признаков ранкера\n" + importance.nlargest(10).round(2).to_string())

    scored_test = score_candidates(ranker, test_rows, features)
    save_submission(test, select_prices(selector, scored_test, test))


if __name__ == "__main__":
    main()
