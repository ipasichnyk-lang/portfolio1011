from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE_PATH = BASE_DIR / "figures.png"
GAUSSIAN_KERNEL_SIZE = (5, 5)
DEFAULT_THRESHOLD1 = 50
DEFAULT_THRESHOLD2 = 150
MIN_CONTOUR_AREA = 50
CONTOUR_COLOR_BGR = (0, 255, 0)
CONTOUR_THICKNESS = 2


def load_image(image_path: str | Path = DEFAULT_IMAGE_PATH) -> np.ndarray:
    """Load an image from disk in BGR format."""
    path = Path(image_path)
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Не вдалося завантажити зображення: {path}")
    return image


def count_figures(
    image_path: str | Path = DEFAULT_IMAGE_PATH,
    threshold1: int = DEFAULT_THRESHOLD1,
    threshold2: int = DEFAULT_THRESHOLD2,
) -> tuple[int, dict[str, np.ndarray]]:
    """Count geometric figures on an image using Canny edge detection.

    Returns the count of filtered external contours and intermediate
    processing stages: ``gray``, ``blurred``, ``edges``, and ``result``.
    """
    image = load_image(image_path)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL_SIZE, 0)
    edges = cv2.Canny(blurred, threshold1, threshold2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [
        contour for contour in contours if cv2.contourArea(contour) > MIN_CONTOUR_AREA
    ]

    result = image.copy()
    cv2.drawContours(result, valid_contours, -1, CONTOUR_COLOR_BGR, CONTOUR_THICKNESS)

    stages = {
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "result": result,
    }
    return len(valid_contours), stages


def is_running_in_streamlit() -> bool:
    """Return True when executed inside a Streamlit or stlite runtime."""
    try:
        import streamlit as st

        return bool(st.runtime.exists())
    except Exception:
        return False


def run_streamlit_app() -> None:
    """Render the interactive Streamlit web interface."""
    import streamlit as st

    st.set_page_config(
        page_title="Підрахунок геометричних фігур — OpenCV Canny",
        page_icon="📐",
        layout="wide",
    )

    st.title("Підрахунок геометричних фігур (OpenCV + Canny)")
    st.caption(
        "Виявлення меж за допомогою детектора Canny та підрахунок замкнених зовнішніх контурів."
    )

    with st.sidebar:
        st.header("Параметри детектора Canny")
        threshold1 = st.slider(
            "Threshold 1",
            min_value=0,
            max_value=255,
            value=DEFAULT_THRESHOLD1,
            step=1,
        )
        threshold2 = st.slider(
            "Threshold 2",
            min_value=0,
            max_value=255,
            value=DEFAULT_THRESHOLD2,
            step=1,
        )
        st.divider()
        st.caption(
            f"Фільтрація шуму: GaussianBlur {GAUSSIAN_KERNEL_SIZE}, площа контуру > {MIN_CONTOUR_AREA}."
        )

    if not DEFAULT_IMAGE_PATH.exists():
        st.error(f"Файл зображення не знайдено: {DEFAULT_IMAGE_PATH}")
        return

    original = load_image(DEFAULT_IMAGE_PATH)
    figure_count, stages = count_figures(
        DEFAULT_IMAGE_PATH,
        threshold1=threshold1,
        threshold2=threshold2,
    )

    st.metric(label="Загальна кількість знайдених фігур", value=figure_count)

    tab_result, tab_stages = st.tabs(["Результат", "Етапи обробки"])

    with tab_result:
        col_original, col_result = st.columns(2)
        with col_original:
            st.subheader("Оригінальне зображення")
            st.image(
                cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
                caption="figures.png",
                width="stretch",
            )
        with col_result:
            st.subheader("Знайдені фігури")
            st.image(
                cv2.cvtColor(stages["result"], cv2.COLOR_BGR2RGB),
                caption=f"Виділені контури (знайдено: {figure_count})",
                width="stretch",
            )

    with tab_stages:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.image(
                stages["gray"],
                caption="1. Відтінки сірого",
                channels="GRAY",
                width="stretch",
            )
        with col2:
            st.image(
                stages["blurred"],
                caption="2. Розмиття Гауса",
                channels="GRAY",
                width="stretch",
            )
        with col3:
            st.image(
                stages["edges"],
                caption="3. Межі Canny",
                channels="GRAY",
                width="stretch",
            )
        with col4:
            st.image(
                cv2.cvtColor(stages["result"], cv2.COLOR_BGR2RGB),
                caption="4. Виділені контури",
                width="stretch",
            )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for terminal execution."""
    parser = argparse.ArgumentParser(
        description="Підрахунок геометричних фігур на зображенні за допомогою OpenCV Canny."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Шлях до зображення (за замовчуванням: figures.png).",
    )
    parser.add_argument(
        "--threshold1",
        type=int,
        default=DEFAULT_THRESHOLD1,
        help="Перший поріг детектора Canny (за замовчуванням: 50).",
    )
    parser.add_argument(
        "--threshold2",
        type=int,
        default=DEFAULT_THRESHOLD2,
        help="Другий поріг детектора Canny (за замовчуванням: 150).",
    )
    return parser.parse_args()


def run_cli() -> None:
    """Execute figure counting in terminal mode and print the result."""
    args = parse_args()
    figure_count, stages = count_figures(
        image_path=args.image,
        threshold1=args.threshold1,
        threshold2=args.threshold2,
    )
    print(f"Зображення: {args.image}")
    print(f"Пороги Canny: Threshold 1 = {args.threshold1}, Threshold 2 = {args.threshold2}")
    print(f"Проміжні етапи: {', '.join(stages.keys())}")
    print(f"Знайдено геометричних фігур: {figure_count}")


if __name__ == "__main__":
    if is_running_in_streamlit():
        run_streamlit_app()
    else:
        run_cli()
