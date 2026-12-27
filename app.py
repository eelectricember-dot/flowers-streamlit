"""Streamlit-додаток: розпізнавання квітів на фото.

Модель: EfficientNetV2B0 (Keras Applications), донавчена на датасеті Flowers Recognition (Kaggle).
Домашнє завдання №8, Вербицький Андрій, ІСТ-4.
"""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

st.set_page_config(page_title="Класифікатор квітів", page_icon="🌼", layout="centered")

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "model" / "flowers_effnetv2b0.keras"
MODEL_NAME = "EfficientNetV2B0 (Keras Applications)"
IMG_SIZE = 224
MAX_FILE_MB = 10
MIN_SIDE_PX = 32

# порядок класів такий самий, як під час навчання (алфавітний порядок папок датасету)
CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
CLASSES_UA = {
    "daisy": "Ромашка",
    "dandelion": "Кульбаба",
    "rose": "Троянда",
    "sunflower": "Соняшник",
    "tulip": "Тюльпан",
}
CLASS_EMOJI = {"daisy": "🌼", "dandelion": "🟡", "rose": "🌹", "sunflower": "🌻", "tulip": "🌷"}


@st.cache_resource(show_spinner="Завантажую модель...")
def load_model():
    import keras  # імпорт тут, щоб сторінка з'являлась швидше

    return keras.models.load_model(MODEL_PATH, compile=False)


def read_image(data):
    """Відкриває байти файлу як RGB-зображення або повертає текст помилки."""
    if len(data) == 0:
        return None, "Файл порожній."
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return None, f"Файл завеликий ({len(data) / 2**20:.1f} МБ). Максимум {MAX_FILE_MB} МБ."
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "Не вдалося відкрити файл: він пошкоджений або не є зображенням."

    img = ImageOps.exif_transpose(img)  # фото з телефона можуть бути повернуті
    if img.mode in ("RGBA", "LA", "P"):
        # прозорий фон замінюємо білим
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    img = img.convert("RGB")

    if min(img.size) < MIN_SIDE_PX:
        return None, f"Зображення замале ({img.size[0]}×{img.size[1]} px). Потрібно хоча б {MIN_SIDE_PX} px по кожній стороні."
    return img, None


def predict(model, img):
    import tensorflow as tf

    # так само, як під час навчання: зміна розміру до 224×224, пікселі 0–255
    x = tf.image.resize(np.asarray(img, dtype=np.float32), (IMG_SIZE, IMG_SIZE))
    probs = model.predict(tf.expand_dims(x, 0), verbose=0)[0]
    return np.asarray(probs, dtype=float)


def show_result(name, img, probs, top_k, threshold, show_chart):
    order = np.argsort(probs)[::-1]
    best = CLASSES[order[0]]
    best_p = probs[order[0]]

    col_img, col_res = st.columns([1, 1.2])
    with col_img:
        st.image(img, caption=name, width="stretch")
    with col_res:
        if best_p >= threshold:
            st.success(f"{CLASS_EMOJI[best]} Це **{CLASSES_UA[best]}** ({best_p:.1%})")
        else:
            st.warning(
                f"Модель не впевнена: найбільша ймовірність лише {best_p:.1%} "
                f"({CLASSES_UA[best]}). Можливо, на фото немає жодної з 5 квітів, які знає модель, "
                "або квітку погано видно."
            )
        st.markdown(f"**Топ-{top_k}:**")
        for i in order[:top_k]:
            st.progress(float(probs[i]), text=f"{CLASSES_UA[CLASSES[i]]}: {probs[i]:.1%}")

    if show_chart:
        chart = pd.DataFrame(
            {"Клас": [CLASSES_UA[c] for c in CLASSES], "Ймовірність, %": probs * 100}
        ).set_index("Клас")
        st.bar_chart(chart, horizontal=True, height=220, color="#d6457a")


# ---------- бокова панель ----------
with st.sidebar:
    st.header("Налаштування")
    top_k = st.slider("Скільки варіантів показувати (top-k)", 1, len(CLASSES), 3)
    threshold = st.slider("Поріг упевненості, %", 0, 100, 60, step=5) / 100
    show_chart = st.checkbox("Діаграма ймовірностей усіх класів", value=True)

    st.divider()
    st.subheader("Про модель")
    st.markdown(
        f"**Модель:** {MODEL_NAME}, донавчена (fine-tuning) на датасеті "
        "[Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition).\n\n"
        "**Класи:** " + ", ".join(CLASSES_UA[c].lower() for c in CLASSES) + ".\n\n"
        "**Точність на тестовій вибірці:** 95.5 % (647 фото)."
    )

# ---------- основна частина ----------
st.title("🌷 Класифікатор квітів")
st.caption(f"Модель: **{MODEL_NAME}** · домашнє завдання №8, Вербицький Андрій, ІСТ-4")
st.write(
    "Завантажте фото квітки, і нейронна мережа визначить, що на ньому: "
    "**ромашка, кульбаба, троянда, соняшник чи тюльпан**. Можна вибрати кілька файлів одразу."
)

files = st.file_uploader(
    "Виберіть зображення (JPG, PNG, WEBP, BMP)",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    accept_multiple_files=True,
)

# приклади з Wikimedia Commons, щоб перевірити додаток без власних фото
EXAMPLES = {
    "ромашка": "daisy.jpg",
    "соняшник": "sunflower.jpg",
    "тюльпан": "tulip.jpg",
    "кіт (не квітка)": "cat.jpg",
}
example = st.selectbox("...або виберіть приклад", ["—"] + list(EXAMPLES))

items = [(f.name, f.getvalue()) for f in files or []]
if example != "—":
    path = APP_DIR / "examples" / EXAMPLES[example]
    items.append((path.name, path.read_bytes()))

if not items:
    st.info("Чекаю на зображення. Найкраще, коли квітка займає більшу частину кадру.")
else:
    try:
        model = load_model()
    except Exception as e:  # noqa: BLE001
        st.error(f"Не вдалося завантажити модель: {e}")
        st.stop()

    for name, data in items:
        st.divider()
        img, error = read_image(data)
        if error:
            st.error(f"**{name}:** {error}")
            continue
        with st.spinner(f"Розпізнаю {name}..."):
            probs = predict(model, img)
        show_result(name, img, probs, top_k, threshold, show_chart)

st.caption(
    "Фото прикладів: Wikimedia Commons (W. Bulach, Michael Hoelzl, Александровы АГ, Jakub Hałun; "
    "CC BY-SA 4.0 / public domain), деталі в README."
)
