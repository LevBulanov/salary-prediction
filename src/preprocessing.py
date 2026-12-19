import re
import unicodedata

import emoji
import numpy as np
import pandas as pd

FIELDS = ["title", "skills", "description", "location", "company"]
TARGET = "log_salary_from"


def read_data(path, training=False):
    df = pd.read_csv(path)
    required = FIELDS + ["experience_from"]
    missing = set(required) - set(df)
    if missing or df.empty:
        raise ValueError(f"Empty CSV or missing fields: {sorted(missing)}")
    for name in FIELDS:
        df[name] = df[name].fillna("").astype(str).map(clean_text)
    df["skills_missing"] = df.skills.eq("").astype(int)
    if training and TARGET not in df:
        if "salary_from" not in df or not (df.salary_from > 0).all():
            raise ValueError("Expected log_salary_from or positive salary_from")
        df[TARGET] = np.log(df.salary_from)
    for name in ["experience_from"] + ([TARGET] if training else []):
        df[name] = pd.to_numeric(df[name])
        if not np.isfinite(df[name]).all():
            raise ValueError(f"Invalid values in {name}")
    return df


# Известные "невидимки" и проблемные символы
ZERO_WIDTH = {
    "\u200b",  # ZERO WIDTH SPACE
    "\u200c",  # ZERO WIDTH NON-JOINER
    "\u200d",  # ZERO WIDTH JOINER
    "\u2060",  # WORD JOINER
    "\ufeff",  # BOM / ZERO WIDTH NO-BREAK SPACE
    "\u180e",  # MONGOLIAN VOWEL SEPARATOR
}

WEIRD_SPACES = {
    "\xa0",  # NO-BREAK SPACE
    "\u2007",
    "\u202f",
    "\u2009",
    "\u200a",  # узкие/спец. пробелы
    "\u3000",  # IDEOGRAPHIC SPACE
}

# Пунктуация-декор, которую тоже выкидываем (в пробел)
JUNK_PUNCT = {
    "\u2022",  # • BULLET
    "\u2023",  # ‣ TRIANGULAR BULLET
    "\u2043",  # ⁃ HYPHEN BULLET
    "\u204c",
    "\u204d",  # ❬ ❭ и подобные
    "\u2219",  # ∙ (если ещё не убран как Sm)
}

BRAILLE_PATTERN = re.compile(r"[\u2800-\u28FF]")

# Символы-знаки (категории S*), которые ОСТАВЛЯЕМ
KEEP_SYMBOLS = set("+=<>~|№°$₽%")


def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return s
    # 1. нормализация (схлопнёт breve и подобное)
    s = unicodedata.normalize("NFC", s)
    # 2. эмодзи (пока ZWJ/селекторы на месте) -> пробел
    s = emoji.replace_emoji(s, replace=" ")
    # 3. zero-width / format / BOM
    s = "".join(
        ch for ch in s if ch not in ZERO_WIDTH and unicodedata.category(ch) != "Cf"
    )
    # 4. странные пробелы (вкл. Брайль) -> обычный
    for sp in WEIRD_SPACES:
        s = s.replace(sp, " ")
    # 5. посимвольная фильтрация
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] == "C" and ch not in "\n\t":  # все служебные
            out.append(" ")
        elif cat == "Mn":  # висячая диакритика
            continue
        elif (
            ch in JUNK_PUNCT or cat[0] == "S" and ch not in KEEP_SYMBOLS
        ):  # декор-буллеты из Po
            out.append(" ")
        else:
            out.append(ch)
    s = "".join(out)
    s = BRAILLE_PATTERN.sub(" ", s)
    # 6. схлопнуть пробелы
    s = re.sub(r"\s+", " ", s).strip()
    return s


LOC_TEMPLATE = (
    "Место работы: {name}. Город или регион России, "
    "его размер, экономический уровень и стоимость жизни."
)

SPECIAL_PHRASES = {
    "неизвестно": "Место работы не указано в вакансии; локация не определена.",
    "удаленно": "Место работы не указано в вакансии; работа на удаленке.",
}

COM_TEMPLATE = "Компания-работодатель: {name}. Сфера деятельности и масштаб бизнеса."


def make_loc_phrase(name):
    if name in SPECIAL_PHRASES:
        return SPECIAL_PHRASES[name]
    return LOC_TEMPLATE.format(name=name)


def make_com_phrase(name):
    return COM_TEMPLATE.format(name=name)
