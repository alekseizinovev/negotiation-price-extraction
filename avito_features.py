"""Извлечение кандидатов покупателя (Parser V2), признаков якорной динамики продавца и конкурентов.

Полностью автономный модуль для обучения и инференса на новых чатах:
- не использует разметку, chat_id lookup или внешние кеши;
- возвращает исходные подстроки из реплик покупателя (side=false) без искажения пробелов, регистра и валют;
- извлекает суммы продавца (side=true) исключительно для признаков якорной динамики торга.
"""
from collections import Counter
import json
import re

import numpy as np

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
SEED = 1412

# Маскирование служебных вставок с сохранением длин (без сдвига индексов среза)
HIDDEN = re.compile(r'<[^<>]+>|\\u[0-9a-fA-F]{4}|https?://\S+')
MASK_NUM = re.compile(r'\d+(?:[.,]\d+)*')


def mask(text: str) -> str:
    return HIDDEN.sub(lambda m: ' ' * len(m[0]), text)


def normalize(text: str) -> str:
    return ' '.join(MASK_NUM.sub(' # ', text.lower().replace('ё', 'е')).split())


# ---- Улучшенный парсер границ Parser V2 (по аудиту 19861 диалогов train) ----
ONES = r'ноль|один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|полтор[аы]'
TENS = r'(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто'
HUNDREDS = r'сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот'
SLANG = (
    r'сотк[ауи]|полтинник|десятк[ау]|пят[её]рк[ау]|полмиллиона|мильон|милион|'
    r'тысяч[ауи]|тыщу|двестиписят|лям(?:он)?|миллион|лимон|'
    r'тр[её]хсот|двухсот|пятисот|четыр[её]хсот|шестисот|семисот|восьмисот|девятисот|полторы'
)
SP = r'[ \t\u00a0\u202f]*'
UNITS = (
    r'(?:тыс(?:яч[аиуе]?|ч)?|тыщ[аиу]?|тыч|тсч|тыс\.[ \t]*р\.?|т\.[ \t]*р\.?|т[ \t]*р|[ткk]|кк|'
    r'млн|миллион(?:а|ов)?|милион(?:а|ов)?|мл|мил|лям(?:а|ов)?|лимон(?:а|ов)?|м|сот(?:ни|ен))'
)
MONEY_SYM = r'(?:₽|\$|€)'
MONEY_WORD = r'(?:р(?:уб(?:л(?:ей|я|ь))?)?|рэ|доллар(?:а|ов)?|евро|дирхам)(?![а-яёa-z])'
MONEY = rf'(?:{MONEY_SYM}|{MONEY_WORD})'
NUMBER = r"\d+(?:[.,]\d+)*(?:[ \u00a0\u202f'’]\d{3}(?!\d))*"
WORD = rf'(?:{HUNDREDS}|{TENS}|{ONES}|{SLANG})'
START = rf'(?:{NUMBER}|(?<!\w){WORD}(?!\w)(?:[ \t]+{WORD}(?!\w)){{0,3}})'

PATTERN_V2 = re.compile(
    rf'(?P<base>{START})(?P<unit>\.?{SP}{UNITS}(?![а-яёa-z]))?'
    r'(?P<comp>(?:(?<=млн)|(?<=миллион)|(?<=милион)|(?<=мил)|(?<=лям)|(?<=м))'
    r'[ \t]+\d{1,3}(?!\d)(?:[ \t]*(?:тыс(?:яч[аиу]?)?|т\.[ \t]*р\.?|т[ \t]*р|т)(?![а-яёa-z]))?)?'
    rf'(?P<currency>(?(unit)\.?){SP}{MONEY})?'
    r'(?:(?:(?<=тыс)|(?<=млн)|(?<=мил)|(?<=руб)|(?<=р)|(?<=т))\.(?=[ \t]*,))?'
    r'(?:/мес(?:яц)?)?',
    re.I,
)

WORD_VALS = {
    'ноль': 0, 'один': 1, 'одну': 1, 'одна': 1, 'два': 2, 'две': 2, 'три': 3,
    'четыре': 4, 'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9,
    'десять': 10, 'одиннадцать': 11, 'двенадцать': 12, 'тринадцать': 13,
    'четырнадцать': 14, 'пятнадцать': 15, 'шестнадцать': 16, 'семнадцать': 17,
    'восемнадцать': 18, 'девятнадцать': 19, 'двадцать': 20, 'тридцать': 30,
    'сорок': 40, 'пятьдесят': 50, 'шестьдесят': 60, 'семьдесят': 70,
    'восемьдесят': 80, 'девяносто': 90, 'сто': 100, 'двести': 200, 'триста': 300,
    'четыреста': 400, 'пятьсот': 500, 'шестьсот': 600, 'семьсот': 700,
    'восемьсот': 800, 'девятьсот': 900, 'полтора': 1.5, 'полторы': 1.5,
    'сотка': 100, 'сотку': 100, 'сотки': 100, 'полтинник': 50,
    'десятка': 10, 'десятку': 10, 'пятерка': 5, 'пятерку': 5,
    'полмиллиона': 500_000, 'мильон': 1_000_000, 'милион': 1_000_000,
    'миллион': 1_000_000, 'лям': 1_000_000, 'лямон': 1_000_000, 'лимон': 1_000_000,
    'тысяча': 1000, 'тысячу': 1000, 'тысячи': 1000, 'тыщу': 1000,
    'двестиписят': 250, 'двухсот': 200, 'трехсот': 300, 'четырехсот': 400,
    'пятисот': 500, 'шестисот': 600, 'семисот': 700, 'восьмисот': 800, 'девятисот': 900,
}


def amount(span: str) -> float:
    low = span.lower().replace('ё', 'е')
    value = re.sub(r"[\s'’]+", '', low)
    parts = re.match(r'\d+(?:[.,]\d+)*', value)
    if not parts:
        tokens = re.findall(r'[а-яa-z]+', low)
        acc = 0.0
        for tok in tokens:
            if tok in WORD_VALS:
                w = WORD_VALS[tok]
                if w >= 1000 and acc > 0:
                    acc *= w
                else:
                    acc += w
            elif tok.startswith(('млн', 'мил', 'лям', 'лим')) and acc > 0:
                acc *= 1_000_000
            elif tok.startswith(('тыс', 'тыщ', 'тр', 'т')) and 0 < acc < 1000:
                acc *= 1000
        return min(float(acc), 1e10)
    number = parts[0].replace(',', '.')
    if number.count('.') > 1 or re.search(r'\.\d{3}$', number):
        number = number.replace('.', '')
    suffix = value[parts.end():]
    scale = 1.0
    if suffix.startswith(('кк', 'мл', 'мил', 'лям', 'лим')) or re.match(r'^м(?:[^а-яa-z]|$|\d)', suffix):
        scale = 1_000_000.0
    elif suffix.startswith(('к', 'k', 'т')):
        scale = 1000.0
    total = float(number) * scale
    tail = re.search(r'^(?:млн|миллион|милион|мил|лям|м)(\d{1,3})', suffix)
    if tail:
        total += int(tail[1]) * 1000.0
    return min(total, 1e10)


# ---- Контекстные и доменные сигналы ----
OFFER = r'заб[еи]р|взя[лт]|возьм|куп[илю]|беру|забрал|готов|отда|уступ|соглас|продад|прода[шё]|предл[ао]|запла|бюдж|располага|рассчит|укладыва|потян|уклад|скинете|выкуп|сможете|устроит|интересн|вариант|рассмотр|плачу|дам\b'
LIMIT = r'макс|предел|край|потолок|больш[еа] нет|на руках|есть только|последн|всего|выше|потян|дороже'
EXCLUDE = r'достав|скид|скин|доплат|обмен|залог|комисс|дешевле|сдач|ремонт|расход|пробег|торга|предоплат'
QUOTED = r'покупал|продавал|стои[тл]|ценник|вы писали|в объявлении|видел|наш[её]л|обошл|заказывал|смотрел|брали|брал|купил|платил|заплатил|потратил|объявлени|выставил|продают|просят|сда[её]те'
MEASURE = r'^\s*(?:[.:]\d|%|год|г\b|час|мин|шт|км|метр|кв|м[2²]|см|мм|литр|дн|день|лет|чел|раз|этаж|комн|соток|гб|кг|куб|мес|штук|л\b|минут|мч|ой|ая|го|серия|янв|фев|мар|апр|ма[йя]|ию|авг|сен|окт|ноя|дек)'
SIGNALS = [re.compile(p) for p in (
    OFFER, LIMIT, EXCLUDE, QUOTED,
    r'цен|сумм|стоим|руб|торг|сколько', r'сегодня|сразу|сейчас|приед|выед|завтра|налич',
    r'нет|не\b|мало|дорог|отказ|дешев|извин', r'бюдж|желаем|готов заплат'
)]

YEAR = re.compile(r'(?:19|20)\d\d')
AFTER_YEAR = re.compile(r'^\s*(?:г\.?(?:\W|$)|год|гв\b|г\.в|выпуска)')
MONTH = r'январ|феврал|марта|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр'
UNIT = re.compile(
    rf'^\s*(?:%|кг\b|грамм|литр|шт\b|шт[у]\w*|см\b|мм\b|км\b|метр|соток|м[²2]|'
    rf'человек|чел\b|комнат|этаж|мест\w*\b|лет\b|размер|минут|час|дней|дня|ночи|'
    rf'гб\b|gb\b|tb\b|мбит|ватт|гигабайт|куб|л\.с|{MONTH})')
MODEL = re.compile(r'(?:gtx|rtx|radeon|ryzen|iphone|айфон|самсунг|samsung|redmi|xiaomi|intel i|nikon|canon|ваз|бмв х|маз)\s*[-а-яa-z]?\s*$')
INTENT = re.compile(
    r'(?:предлож|предлаг|дам\b|даю\b|готов|забер|куплю|беру|возьму|бюджет|'
    r'могу дать|уступите|отдад|продад|не более|максим|у меня есть|на руках|'
    r'рассчитыва|по рукам|хотелось бы|устроит|рассмотр|в пределах|уложить|потолок)')
OTHER = re.compile(
    r'доплат|обмен|сдач[ау]|предоплат|скидк|скинуть|сбросить|снизить на|комисси|'
    r'залог|стоимость доставки|за доставку|расход|обойдется|ремонт обош|цена доставки')
PAST = re.compile(r'купил|покупал|продал|заплатил|обошл|в магазине|на сайте|в объявлен|взял за|брали за|стоила|стоило|вчера за')
REJECT = re.compile(r'не готов|не устраив|не потяну|дороговато|слишком дорого|не буду|мне дорого|не подходит|не согласен')
BUDGET = re.compile(r'бюджет|рассчитыва|располага|потолок|максимум|у меня всего|в наличии|ориентир|не более|не больше|предел|хотелось бы|на сумму|желам|желаем')
ASK = re.compile(r'сколько|какая цен|что входит|правильно пон|верно пон|какова|стоимость|это будет|правильно\?|это за|указано')
ANSWER = re.compile(r'не отдам|мало|дешево|дёшево|не продам|не интерес|не готов|отказ|за такие|торга нет|смешно|минимум|поднимите|маловато|не устраив|нет спасибо|предлагаете')
PAY = re.compile(r'налич|перевод|на руки|сразу|прямо сейчас|сегодня|вечером|хоть сейчас|оплач|заплат|оплат|приеду')
SELLER_ASK = re.compile(r'ваш[аеу]? (?:цена|предложение|бюджет)|какой бюджет|сколько|предложите|рассчитываете|по цене|за какую|предлагайте|ваши условия')

SELLER_ACCEPT = re.compile(r'(?:^|[\s,!?.])(?:ок|окей|хорошо|ладно|согласен|согласна|договорились|по рукам|забирай|приезжай|давайте|устраивает|пойдет|идет|подходит|принято|годится)(?:[\s,!?.]|$)')
SELLER_REJECT = re.compile(r'(?:^|[\s,!?.])(?:нет|не отдам|не продам|мало|маловато|дешево|не готов|не готова|не интерес|без торга|торга нет|ниже не|минимум|край|смешно|не вариант|не получится|к сожалению|отказ|дороже|поднимите)')
SELLER_COUNTER = re.compile(r'(?:отдам за|могу за|давайте за|минимум|край|скину до|уступлю|последняя цена|цена|стоимость|выходит|будет стоить)')
RATE_UNIT = re.compile(r'(?:в час|за час|/час|в сутки|за сутки|в день|за день|в мес|за мес|/мес|за кв|за м2|за м²|за метр|за шт|за штуку|за точку|за сотку|за чел|с чел|за работу|за выезд|за смену)')
BUYER_AGREE_PRICE = re.compile(r'(?:устраивает|согласен|согласна|готов за|готова за|заберу за|возьму за|по рукам|договорились|подходит|нормально|ок за)')
BUYER_QUESTION_PRICE = re.compile(r'(?:это за|это с|входит ли|правильно понимаю|окончательная|итоговая|актуальна|еще актуальн|точно|реально ли|сколько стоит|почем|за что)')
PHONE_OR_ID = re.compile(r'(?:\+7|8\s*\(?9\d{2}\)?|9\d{9})')

# Предкомпилированные регулярки для быстрого инференса
_R_LEFT_ZA = re.compile(r'\bза\s*$')
_R_LEFT_PREP1 = re.compile(r'\b(по|до|на|от|в)\s*$')
_R_LEFT_PREP2 = re.compile(r'\b(с|от|на|по|в|из|к)\s*$')
_R_LEFT_PUNCT = re.compile(r'[\d:./-]\s*$')
_R_MEASURE = re.compile(MEASURE)
_R_RIGHT_PREP = re.compile(r'^\s*(?:за|в|на)\b')
_R_LEFT_CHAR = re.compile(r'[а-яa-z]$')
_R_RIGHT_CHAR = re.compile(r'^[а-яa-z]')
_R_LEFT_OFFER_END = re.compile(r'\b(за|если|хотя бы|можно|уступите|дам|предлагаю|готов|есть|край|до|даю|максимум)\s*$')
_R_RIGHT_OFFER_START = re.compile(r'^\s*(заб|отд|мож|реаль|устро|возьм|готов|отда|край|пойд|интерес|смож|куп|сегод|уступ|прода)')
_R_RIGHT_EMPTY = re.compile(r'[\s!.,?)]*')
_R_EXPL_MONEY = re.compile(r'руб|₽|тыс|млн|мил|лям|доллар|тр\b|[кk]\b')
_R_YEAR_LEFT = re.compile(r'год[ау]?\s*(?:выпуска)?\s*$')
_R_CLOCK_L = re.compile(r'\d{1,2}:$')
_R_CLOCK_R = re.compile(r'^:\d\d\b')

_SIG_AROUND = (
    re.compile(r'(за|до|по|на|от|цен[аеуы]|бюджет|предлагаю)\s*\d+[.,]?\d*\s*[-–—]\s*$'),
    re.compile(r'(минут|мин|час|дней|лет|года?|чел|шт)\s+(за|до|по|в|на)\s*$'),
    re.compile(r'(купил|брал|взял|продают|сделал|нашел|нашла|нашёл|есть|отдают|стои[тл]).{0,14}за\s*$'),
    re.compile(r'(?:сколько|почем|почему|за что|что входит|как понять|в смысле|цена за).{0,25}$'),
    re.compile(r'(скид|торг|скин|скидк|дешевле|доплат|скидыв|предоплат|комисс|залог|достав).{0,12}$'),
    re.compile(r'(желаемая цена|мой бюджет|готов платить|моя цен[аы]|предлож[ую]|бюджет|у меня|уступите до|есть только|на руках).{0,12}$'),
    re.compile(r'^\s*(?:в мес|за месяц|в месяц|с доставкой|за шт|нал|на руки|на руках|всего|больше|есть|край|потолок|макс)'),
    re.compile(r'(сколько|ваш[ае]? (цена|предложение)|предл[ао]г|бюдж|какую|на что рассчитыва|назовите|ваши условия)'),
    re.compile(r'(нет|мало|ниже|миним|торг|могу|уступ|дешев|не готов|низк|смешно|цен[аеуы]|за такие|отдам|не интерес|к сожале|не получ)'),
    re.compile(r'^\s*(?:нет|не[,.!? ]|да[,.!? ]|да$|нет$|ок|хорошо|соглас|конечно)'),
    re.compile(r'^\s*[-–—]\s*\d'),
)

_H_RANGE_L = re.compile(r'\d\s*[-–—]\s*$')
_H_OT_L = re.compile(r'\bот\s*$')
_H_DO_L = re.compile(r'\bдо\s*$')
_H_SUM_L = re.compile(r'сумм[уа]|бюджет на услугу до|желаемая цена')
_H_INIT_L = re.compile(r'бюджет на услугу от|изначально|только за доставку')
_H_OK_R = re.compile(r'^\s*(?:устроит|готов|могу|интерес|заб|отда|куп|смож|макс|край)')
_H_RATE_R = re.compile(r'^\s*(?:за\s+)?(?:в час|в сутки|за день|за кв|за м|за работу)')
_H_OFFER_L = re.compile(r'\b(?:за|по|до|дам|есть|готов|предлагаю|хочу|уступите)\s*$')
_H_SITE_L = re.compile(r'стоит|на сайте|в объявлении|было|видел')
_H_PARAM = re.compile(r'минут|час|время|пробег|размер|рост|возраст|площадь|длина')
_H_NEXT_S = re.compile(r'готовы|интересно|давайте|нет|хорошо|согласен')
_H_BUYER_ASK = re.compile(r'какая цена|сколько стоит|сколько будет|оцените')
_H_RANGE_T = re.compile(r'\d\s*[-–—]\s*\d')
_H_OT_DO_T = re.compile(r'\b(?:от|до)\b')


def cue_flags(left: str, right: str, raw: str):
    possible_year = bool(YEAR.fullmatch(raw))
    year = possible_year and bool(AFTER_YEAR.search(right) or _R_YEAR_LEFT.search(left))
    clock = bool(_R_CLOCK_L.search(left) or _R_CLOCK_R.match(right))
    technical = bool(MODEL.search(left))
    units = bool(UNIT.search(right))
    explicit_money = bool(_R_EXPL_MONEY.search(raw.lower()))
    block = bool((year or technical or clock or units) and not explicit_money)
    return [possible_year, year, technical, clock, units, explicit_money, block]


def signals_around(left: str, right: str, prev: str, after: str):
    return [
        bool(_SIG_AROUND[0].search(left)),
        bool(_SIG_AROUND[1].search(left)),
        bool(_SIG_AROUND[2].search(left)),
        bool(_SIG_AROUND[3].search(left)),
        bool(_SIG_AROUND[4].search(left)),
        bool(_SIG_AROUND[5].search(left)),
        bool(_SIG_AROUND[6].search(right)),
        bool(_SIG_AROUND[7].search(prev)),
        bool(_SIG_AROUND[8].search(after)),
        bool(_SIG_AROUND[9].search(after)),
        bool(_SIG_AROUND[10].search(right)),
    ]


def smart_ratio(v: float, s: float):
    """Масштабно-инвариантное отношение цены покупателя v к якорю продавца s."""
    if v <= 0 or s <= 0:
        return 0.0, 0.0, 10.0, 0.0
    raw = v / s
    raw_log = float(np.clip(np.log(raw), -10.0, 10.0))
    best_abs = 1e9
    best_adj = raw
    best_shift = 0.0
    for shift, mult in ((0.0, 1.0), (3.0, 1e3), (-3.0, 1e-3), (6.0, 1e6), (-6.0, 1e-6)):
        r = (v * mult) / s
        al = abs(float(np.log(r)))
        if al + (0.02 if shift != 0 else 0.0) < best_abs:
            best_abs = al
            best_adj = r
            best_shift = shift
    return raw_log, float(np.clip(best_adj, 0.0, 20.0)), float(np.clip(best_abs, 0.0, 10.0)), best_shift


def seller_anchor_features(value: float, msg_idx: int, seller_prices: list,
                           prev_seller_txt: str, next_seller_txt: str, buyer_values_with_idx: list):
    """Признаки якорной динамики торга (гипотеза Carbon)."""
    prev_sp = [(idx, val) for idx, val in seller_prices if idx < msg_idx]
    next_sp = [(idx, val) for idx, val in seller_prices if idx > msg_idx]

    has_prev = len(prev_sp) > 0
    has_next = len(next_sp) > 0
    dist_prev = (msg_idx - prev_sp[-1][0]) if has_prev else -1
    dist_next = (next_sp[0][0] - msg_idx) if has_next else -1

    feats = [
        len(seller_prices), len(prev_sp), len(next_sp),
        float(has_prev), float(has_next),
        float(dist_prev), float(dist_next),
        float(dist_prev == 1), float(dist_next == 1),
    ]

    last_prev_val = prev_sp[-1][1] if has_prev else 0.0
    min_prev_val = min(v for _, v in prev_sp) if has_prev else 0.0
    max_prev_val = max(v for _, v in prev_sp) if has_prev else 0.0
    first_next_val = next_sp[0][1] if has_next else 0.0
    min_next_val = min(v for _, v in next_sp) if has_next else 0.0

    for anchor in (last_prev_val, min_prev_val, max_prev_val, first_next_val, min_next_val):
        rl, adj, al, sh = smart_ratio(value, anchor)
        discount = (1.0 - adj) if anchor > 0 and value > 0 else 0.0
        feats.extend([rl, adj, al, sh, float(np.clip(discount, -5.0, 5.0))])

    def closest_anchor_stats(sp_list):
        if not sp_list or value <= 0:
            return [0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        best = None
        in_bargain = exact_match = in_counter = in_discount = 0
        for _, sv in sp_list:
            rl, adj, al, sh = smart_ratio(value, sv)
            if best is None or al < best[2]:
                best = (rl, adj, al, sh)
            if 0.45 <= adj < 0.995:
                in_bargain += 1
            if 0.995 <= adj <= 1.005:
                exact_match += 1
            if 1.005 < adj <= 1.80:
                in_counter += 1
            raw_r = value / sv if sv > 0 else 0.0
            if 0.02 <= raw_r <= 0.35:
                in_discount += 1
        return [best[1], best[2], best[3], float(in_bargain), float(exact_match), float(in_counter), float(in_discount)]

    feats.extend(closest_anchor_stats(prev_sp))
    feats.extend(closest_anchor_stats(next_sp))
    feats.extend(closest_anchor_stats(seller_prices))

    seller_dropped = float(has_prev and has_next and min_next_val < last_prev_val)
    seller_converged = 0.0
    bracketed = 0.0
    if has_prev and has_next and value > 0:
        _, adj_p, al_p, _ = smart_ratio(value, last_prev_val)
        _, adj_n, al_n, _ = smart_ratio(value, first_next_val)
        seller_converged = float(al_n < al_p)
        bracketed = float(0.4 <= adj_p < 1.0 and 0.5 <= adj_n <= 1.05 and first_next_val <= last_prev_val)

    earlier_buyer = [bv for bidx, bv in buyer_values_with_idx if bidx < msg_idx and bv > 0]
    later_buyer = [bv for bidx, bv in buyer_values_with_idx if bidx > msg_idx and bv > 0]
    buyer_raised = buyer_has_higher_later = buyer_has_lower_later = 0.0
    if value > 0:
        for bv in earlier_buyer:
            _, adj, _, _ = smart_ratio(bv, value)
            if 0.45 <= adj < 0.995:
                buyer_raised = 1.0
        for bv in later_buyer:
            _, adj, _, _ = smart_ratio(bv, value)
            if 1.005 < adj <= 2.2:
                buyer_has_higher_later = 1.0
            if 0.45 <= adj < 0.995:
                buyer_has_lower_later = 1.0
    is_last_buyer_num_turn = float(len(later_buyer) == 0)

    feats.extend([
        seller_dropped, seller_converged, bracketed,
        buyer_raised, buyer_has_higher_later, buyer_has_lower_later, is_last_buyer_num_turn,
        float(bool(SELLER_ACCEPT.search(next_seller_txt))),
        float(bool(SELLER_REJECT.search(next_seller_txt))),
        float(bool(SELLER_COUNTER.search(next_seller_txt)) and has_next),
        float(bool(SELLER_ASK.search(prev_seller_txt))),
        float(bool(SELLER_COUNTER.search(prev_seller_txt)) and has_prev),
    ])
    return feats


def extract_dataset(rows):
    """Извлекает кандидатов, текстовые представления и табличные+якорные признаки из списка словарей строк."""
    cand_chats, cand_prices, cand_amounts = [], [], []
    cand_features, cand_context, cand_side_v, cand_seller_ctx, cand_vertical = [], [], [], [], []
    chat_texts = []

    for chat_idx, row in enumerate(rows):
        v = row['vertical']
        messages = json.loads(row['payload'])
        raw_texts = [m['text'] for m in messages]
        clean = [mask(t) for t in raw_texts]
        low_clean = [t.lower().replace('ё', 'е') for t in clean]

        b_full = ' '.join(normalize(t) for t, m in zip(clean, messages) if not m['side'])
        s_full = ' '.join(normalize(t) for t, m in zip(clean, messages) if m['side'])
        chat_texts.append(f'V_{v} B_START {b_full[:500]} S_START {s_full[:400]}')

        positions = []
        for i, m in enumerate(messages):
            if m['side']:
                continue
            seen = set()
            for match in PATTERN_V2.finditer(clean[i]):
                s, e = match.start(), match.end()
                if (s, e) not in seen:
                    seen.add((s, e))
                    positions.append((i, s, e, match['base'], match['unit'] or '', match['currency'] or ''))
        if not positions:
            continue

        seller_prices = []
        seller_all_nums = set()
        for i, m in enumerate(messages):
            if not m['side']:
                continue
            txt_l = low_clean[i]
            for sm in PATTERN_V2.finditer(clean[i]):
                s_raw = raw_texts[i][sm.start():sm.end()]
                s_val = amount(s_raw)
                seller_all_nums.add(sm['base'])
                if s_val <= 0:
                    continue
                s_flags = cue_flags(txt_l[:sm.start()], txt_l[sm.end():], s_raw)
                if not s_flags[6]:
                    seller_prices.append((i, s_val))

        counts = Counter(p[0] for p in positions)
        amounts = [amount(raw_texts[p[0]][p[1]:p[2]]) for p in positions]
        buyer_all = ' '.join(t for t, m in zip(low_clean, messages) if not m['side'])
        seller_all = ' '.join(t for t, m in zip(low_clean, messages) if m['side'])

        local_feats_list = []
        buyer_plausible_with_idx = []
        for j, (i, s, e, base, unit_raw, curr_raw) in enumerate(positions):
            text_l = low_clean[i]
            fl = cue_flags(text_l[:s], text_l[e:], raw_texts[i][s:e])
            if not fl[6] and amounts[j] > 0:
                buyer_plausible_with_idx.append((i, amounts[j]))
            local_feats_list.append(fl)

        plausible_vals = [val for _, val in buyer_plausible_with_idx]
        chat_extra_rows = []
        chat_base_rows = []

        for j, (i, s, e, base, unit_raw, curr_raw) in enumerate(positions):
            text = clean[i].lower()
            text_l = low_clean[i]
            price = raw_texts[i][s:e]
            left, right = text[:s], text[e:]
            left_l, right_l = text_l[:s], text_l[e:]
            prev = clean[i - 1].lower() if i else ''
            after = clean[i + 1].lower() if i + 1 < len(clean) else ''
            prev_seller = next((low_clean[l] for l in range(i - 1, -1, -1) if messages[l]['side']), '')
            next_seller = next((low_clean[l] for l in range(i + 1, len(messages)) if messages[l]['side']), '')
            before = normalize(left)[-75:]
            rest = normalize(right)[:75]
            digits = ''.join(ch for ch in price if ch.isdigit())
            unit = unit_raw.strip().lower()
            value = amounts[j]
            local_str = before + ' @ ' + rest
            near = ' '.join('left_' + tok[:5] for tok in before.split()[-3:])
            near += ' ' + ' '.join('right_' + tok[:5] for tok in rest.split()[:3])
            v_near = ' '.join(f'{v}_L_' + tok[:5] for tok in before.split()[-2:])
            v_near += ' ' + ' '.join(f'{v}_R_' + tok[:5] for tok in rest.split()[:2])
            ctx_str = (
                f'V_{v} prev ' + normalize(prev)[-60:] + ' start ' + local_str +
                ' end ' + normalize(after)[:60] + ' ' + near + ' ' + v_near
            )
            seller_ctx_str = (
                f'V_{v} SPREV ' + normalize(prev_seller)[-80:] +
                ' BMSG ' + local_str +
                ' SNEXT ' + normalize(next_seller)[:80]
            )

            base_f = [
                *(v == vv for vv in VERTICALS),
                len(messages), i, len(messages) - i - 1, i / len(messages),
                len(positions), counts[i], j, len(positions) - j - 1,
                value, len(digits), len(price), bool(unit), bool(curr_raw),
                unit.startswith('т'), unit.startswith('м'), unit in ('к', 'k'),
                value == max(amounts), value == min(amounts),
                value == max(amounts[j:]), value == max(amounts[:j + 1]),
                sum(other > value for other in amounts), amounts.count(value),
                bool(digits), digits.endswith('0'), digits.endswith('00'),
                digits.endswith('000'), '.' in base, ',' in base, ' ' in base,
                base in seller_all_nums, base in prev, base in after,
                len(left.strip()), len(right.strip()), len(text), len(prev), len(after),
                '?' in text, '?' in right[:4], '?' in prev, '?' in after,
                '#' in before, '#' in rest, '\n' in text, '\n' in right[:3],
                bool(_R_LEFT_ZA.search(left)), bool(_R_LEFT_PREP1.search(left)),
                bool(_R_LEFT_PREP2.search(left)),
                bool(_R_LEFT_PUNCT.search(left)), bool(_R_MEASURE.search(right)),
                bool(_R_RIGHT_PREP.search(right)),
                bool(_R_LEFT_CHAR.search(left)), bool(_R_RIGHT_CHAR.search(right)),
                bool(_R_LEFT_OFFER_END.search(left)),
                bool(_R_RIGHT_OFFER_START.search(right)),
                bool(_R_RIGHT_EMPTY.fullmatch(right)), not left.strip(),
                i > 0 and messages[i - 1]['side'], i + 1 < len(messages) and messages[i + 1]['side'],
            ]
            base_f.extend(signals_around(left, right, prev, after))
            for part in (before[-28:], rest[:28], text, prev, after):
                base_f.extend(bool(p.search(part)) for p in SIGNALS)

            nearby = left_l[-36:] + ' @ ' + right_l[:36]
            line_left = left_l.split('\n')[-1]
            line_right = right_l.split('\n')[0]
            flags = local_feats_list[j]
            prev_sp_vals = [sv for sidx, sv in seller_prices if sidx < i]
            next_sp_vals = [sv for sidx, sv in seller_prices if sidx > i]
            hints = [
                len(seller_prices), len(prev_sp_vals), len(next_sp_vals), len(set(amounts)),
                value in prev_sp_vals, value in next_sp_vals,
                any(x > value and x < 2 * value for x in prev_sp_vals),
                any(x > value and x < 2 * value for x in next_sp_vals),
                any(x == value * 1000 or value == x * 1000 for x in prev_sp_vals),
                len(line_left.strip()), len(line_right.strip()),
                not line_left.strip() and not line_right.strip(' .!?'),
                bool(_H_RANGE_L.search(left_l)),
                bool(_H_OT_L.search(left_l)), bool(_H_DO_L.search(left_l)),
                bool(_H_SUM_L.search(left_l[-32:])),
                bool(_H_INIT_L.search(left_l[-32:])),
                bool(_H_OK_R.search(right_l)),
                bool(_H_RATE_R.search(right_l)),
                bool(_H_OFFER_L.search(left_l)),
                bool(_H_SITE_L.search(left_l[-25:])),
                bool(_H_PARAM.search(nearby)),
                bool(_H_NEXT_S.search(next_seller[:30])),
                bool(_H_BUYER_ASK.search(buyer_all)),
                value > 0 and value % 100 == 0,
                bool(_H_RANGE_T.search(text_l)),
                bool(_H_OT_DO_T.search(text_l)),
                bool(RATE_UNIT.search(right_l[:24])),
                bool(RATE_UNIT.search(text_l)),
                bool(BUYER_AGREE_PRICE.search(text_l)),
                bool(BUYER_QUESTION_PRICE.search(text_l)),
                bool(PHONE_OR_ID.search(text_l)),
                0.0,  # is_dot_var (fixed 0 for single-span Parser V2)
                float(price.endswith('.')),
                float('/мес' in price.lower()),
                float(np.log1p(max(value, 0.0))),
            ]
            for src in (nearby, text_l, prev_seller, next_seller, buyer_all, seller_all):
                hints.extend(bool(p.search(src)) for p in (
                    INTENT, BUDGET, OTHER, PAST, REJECT, ASK, ANSWER, PAY, SELLER_ASK
                ))
            ex_row = flags + hints + seller_anchor_features(
                value, i, seller_prices, prev_seller, next_seller, buyer_plausible_with_idx
            )
            chat_base_rows.append(base_f)
            chat_extra_rows.append(ex_row)

            cand_chats.append(chat_idx)
            cand_prices.append(price)
            cand_amounts.append(value)
            cand_context.append(ctx_str)
            cand_side_v.append(f'{v} || {local_str}')
            cand_seller_ctx.append(seller_ctx_str)
            cand_vertical.append(v)

        max_plaus = max(plausible_vals, default=0.0)
        for j in range(len(positions)):
            ctx_other = chat_extra_rows[:j] + chat_extra_rows[j + 1:]
            comp_f = [
                len(plausible_vals),
                float(amounts[j] == max(plausible_vals, default=-1)),
                sum(pv > amounts[j] for pv in plausible_vals),
                sum(pv < amounts[j] for pv in plausible_vals),
                float(amounts[j] / max_plaus) if max_plaus > 0 else 0.0,
            ]
            for col in (4, 5, 6):
                comp_f.append(sum(bool(f[col]) for f in ctx_other))
            cand_features.append(chat_base_rows[j] + chat_extra_rows[j] + comp_f)

    n_c = len(cand_chats)
    return {
        'chat': np.asarray(cand_chats, dtype=np.int32),
        'price': np.asarray(cand_prices, dtype=object),
        'amount': np.asarray(cand_amounts, dtype=np.float64),
        'features': np.asarray(cand_features, dtype=np.float32) if n_c else np.zeros((0, 286), dtype=np.float32),
        'context': cand_context,
        'side_v': cand_side_v,
        'seller_ctx': cand_seller_ctx,
        'vertical': np.asarray(cand_vertical, dtype=object),
        'chat_texts': chat_texts,
    }


def competitor_features(chat, prices, raw_prices, score_dict):
    """Признаки конкурирующих сумм внутри одного чата по скорам Stage-1."""
    keys = list(score_dict.keys())
    S = np.column_stack([score_dict[k] for k in keys])
    n, m = S.shape
    if n == 0:
        return np.zeros((0, 5 * m + 6 + 24), dtype=np.float32)
    borders = np.r_[0, np.flatnonzero(np.diff(chat)) + 1, n]
    out = []

    for first, last in zip(borders[:-1], borders[1:]):
        k_len = last - first
        sub_s = S[first:last]
        sub_p = prices[first:last]
        sub_raw = raw_prices[first:last]
        col_max = sub_s.max(axis=0)
        col_sum = sub_s.sum(axis=0) + 1e-9
        primary = sub_s[:, 0]
        offer_sc = sub_s[:, 1] if m > 1 else primary

        for idx_loc in range(k_len):
            row = []
            for c in range(m):
                sc = sub_s[idx_loc, c]
                others = [sub_s[r, c] for r in range(k_len) if sub_raw[r] != sub_raw[idx_loc]]
                mx_other = max(others) if others else 0.0
                row.extend([sc, sc - mx_other, sc / (col_max[c] + 1e-6), sc / col_sum[c], float(sum(o > sc for o in others))])

            rivals = [r for r in range(k_len) if sub_raw[r] != sub_raw[idx_loc]]
            leader = max(rivals, key=lambda r: primary[r], default=None)
            row.extend([
                float(len(rivals)),
                float(sum(primary[r] > 0.25 for r in rivals)),
                float(sum(offer_sc[r] > 0.35 for r in rivals)),
                float(leader is not None and leader > idx_loc),
                float(leader is not None and sub_p[leader] > sub_p[idx_loc]),
                float(leader is not None and sub_p[leader] < sub_p[idx_loc]),
            ])

            for vec in (primary, offer_sc):
                for adjust in (False, True):
                    below = above = same = above_any = below_any = 0.0
                    for r in rivals:
                        if min(sub_p[idx_loc], sub_p[r]) <= 0:
                            continue
                        ratio = sub_p[r] / sub_p[idx_loc]
                        if adjust:
                            while ratio > 32:
                                ratio /= 1000.0
                            while ratio < 1 / 32:
                                ratio *= 1000.0
                        if 0.5 <= ratio < 0.999:
                            below = max(below, vec[r])
                        if 1.001 < ratio <= 2.2:
                            above = max(above, vec[r])
                        if 0.999 <= ratio <= 1.001:
                            same = max(same, vec[r])
                        if ratio > 1.001:
                            above_any = max(above_any, vec[r])
                        if ratio < 0.999:
                            below_any = max(below_any, vec[r])
                    row.extend([below, above, same, below - above, above_any, below_any])
            out.append(row)
    return np.asarray(out, dtype=np.float32)
