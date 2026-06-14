import re
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st
from scipy import stats
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="STATCAL ONLINE - Panel Data Correlation Analyzer",
    page_icon="📊",
    layout="wide",
)


# =====================================================
# CONSTANTS
# =====================================================

APP_NAME = "STATCAL ONLINE"
APP_TITLE = "Panel Data Correlation & Scatterplot Analyzer"
BRAND_COLOR = "1F4E79"
LOGO_PATH = Path("logo_statcal.png")
SAMPLE_DATA_PATH = Path("data_sektor_energi.xlsx")
WEBSITE_URL = "https://statcal.com/"
TRAINING_DATA_URL = "https://drive.google.com/drive/folders/1lg3RDAAfX7ua-zwCTktSqkd4Oa36yZ0R?usp=sharing"

COLOR_PALETTES = {
    "Scopus Blue-Orange Diverging": ["#08306B", "#FFFFFF", "#C55A11"],
    "Q1 Blue-Red Diverging": ["#2166AC", "#F7F7F7", "#B2182B"],
    "Nature Green-Purple": ["#762A83", "#F7F7F7", "#1B7837"],
    "Scientific Teal-Gold": ["#0B4F6C", "#FFFFFF", "#E0A458"],
    "Emerald-Navy Publication": ["#0B3C49", "#FFFFFF", "#6A994E"],
    "Cividis": "cividis",
    "Viridis": "viridis",
    "Plasma": "plasma",
}

SCATTER_CMAPS = {
    "Academic Tab10": "tab10",
    "Publication Tab20": "tab20",
    "Viridis": "viridis",
    "Cividis": "cividis",
    "Plasma": "plasma",
}

MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]


# =====================================================
# GENERAL HELPERS
# =====================================================

def safe_streamlit_image(image_path: Path, width: int = 220) -> None:
    """Display image with a parameter supported by old and new Streamlit versions."""
    try:
        st.image(str(image_path), width=width)
    except Exception:
        st.markdown("### STATCAL")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", str(col)).strip() for col in df.columns]
    df = df.dropna(how="all")

    unnamed_cols = [col for col in df.columns if str(col).lower().startswith("unnamed")]
    for col in unnamed_cols:
        if df[col].isna().all():
            df = df.drop(columns=[col])

    return df


def to_numeric_series(series: pd.Series) -> pd.Series:
    """
    Convert a series to numeric while accepting comma separators, unicode minus signs,
    accounting parentheses, percentages, and suffixes such as K, M, B, and T.

    Examples:
    1.09k -> 1090
    2.5M  -> 2500000
    3.2B  -> 3200000000
    (1.5M) -> -1500000
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    text = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("−", "-", regex=False)
        .str.replace("—", "", regex=False)
        .str.strip()
    )

    missing_values = {
        "": pd.NA,
        "nan": pd.NA,
        "None": pd.NA,
        "none": pd.NA,
        "NaN": pd.NA,
        "N/A": pd.NA,
        "n/a": pd.NA,
        "NA": pd.NA,
        "-": pd.NA,
        "--": pd.NA,
    }
    text = text.replace(missing_values)

    def convert_value(value):
        if pd.isna(value):
            return np.nan

        value = str(value).strip()
        if value in missing_values:
            return np.nan

        negative = False
        if value.startswith("(") and value.endswith(")"):
            negative = True
            value = value[1:-1].strip()

        if value.startswith("+"):
            value = value[1:].strip()

        multiplier = 1.0
        lower_value = value.lower()

        if lower_value.endswith("k"):
            multiplier = 1_000.0
            value = value[:-1]
        elif lower_value.endswith("m"):
            multiplier = 1_000_000.0
            value = value[:-1]
        elif lower_value.endswith("b"):
            multiplier = 1_000_000_000.0
            value = value[:-1]
        elif lower_value.endswith("t"):
            multiplier = 1_000_000_000_000.0
            value = value[:-1]

        value = value.replace("%", "").strip()

        try:
            number = float(value) * multiplier
            return -number if negative else number
        except Exception:
            return np.nan

    return text.map(convert_value)


def make_arrow_safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make a dataframe safe for Streamlit display.
    This prevents PyArrow conversion errors when object columns contain mixed types,
    for example numeric values mixed with strings such as '1.09k'.
    """
    safe_df = df.copy()

    for col in safe_df.columns:
        if pd.api.types.is_object_dtype(safe_df[col]) or pd.api.types.is_string_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].astype(str)
            safe_df[col] = safe_df[col].replace({"nan": "", "None": "", "<NA>": "", "NaT": ""})

    return safe_df


def detect_numeric_columns(df: pd.DataFrame, min_valid_ratio: float = 0.45) -> List[str]:
    numeric_cols = []
    for col in df.columns:
        s = df[col]
        non_null = s.notna().sum()
        if non_null == 0:
            continue
        numeric_s = to_numeric_series(s)
        valid_ratio = numeric_s.notna().sum() / max(non_null, 1)
        if valid_ratio >= min_valid_ratio:
            numeric_cols.append(col)
    return numeric_cols


def get_default_numeric_columns(columns: List[str]) -> List[str]:
    excluded = {"year", "tahun", "date", "time", "periode", "period"}
    preferred = [col for col in columns if str(col).strip().lower() not in excluded]
    return preferred[:6] if preferred else columns[:6]


def sorted_unique_values(series: pd.Series) -> List:
    values = series.dropna().unique().tolist()
    try:
        return sorted(values)
    except Exception:
        return sorted(values, key=lambda x: str(x).lower())


def default_filter_columns(columns: List[str]) -> List[str]:
    preferred_terms = ["company", "emiten", "ticker", "source code", "code", "year", "tahun", "sector", "sektor"]
    defaults = []
    for term in preferred_terms:
        for col in columns:
            if term == str(col).strip().lower() or term in str(col).strip().lower():
                if col not in defaults:
                    defaults.append(col)
    return defaults[:3]


def candidate_time_columns(df: pd.DataFrame) -> List[str]:
    candidates = []
    for col in df.columns:
        lower = str(col).lower()
        if any(token in lower for token in ["date", "time", "year", "tahun", "periode", "period"]):
            candidates.append(col)
    return candidates


def apply_category_filters(df: pd.DataFrame, filter_cols: List[str]) -> pd.DataFrame:
    filtered = df.copy()

    for col in filter_cols:
        values = sorted_unique_values(filtered[col])
        if not values:
            continue

        selected_values = st.sidebar.multiselect(
            f"Select values for: {col}",
            options=values,
            default=values,
            format_func=lambda x: str(x),
        )

        if selected_values:
            filtered = filtered[filtered[col].isin(selected_values)]
        else:
            filtered = filtered.iloc[0:0]

    return filtered


def apply_time_filter(df: pd.DataFrame, time_col: Optional[str]) -> pd.DataFrame:
    if not time_col or time_col == "None":
        return df

    filtered = df.copy()
    raw = filtered[time_col]

    numeric_time = pd.to_numeric(raw, errors="coerce")
    numeric_valid_ratio = numeric_time.notna().sum() / max(raw.notna().sum(), 1)

    if numeric_valid_ratio >= 0.8:
        min_value = float(numeric_time.min())
        max_value = float(numeric_time.max())
        if np.isfinite(min_value) and np.isfinite(max_value):
            if min_value == max_value:
                st.sidebar.info(f"Only one value is available in {time_col}: {min_value:g}")
                return filtered
            step = 1.0 if float(min_value).is_integer() and float(max_value).is_integer() else (max_value - min_value) / 100
            selected_range = st.sidebar.slider(
                f"Range for: {time_col}",
                min_value=min_value,
                max_value=max_value,
                value=(min_value, max_value),
                step=step,
            )
            filtered = filtered[(numeric_time >= selected_range[0]) & (numeric_time <= selected_range[1])]
        return filtered

    date_time = pd.to_datetime(raw, errors="coerce")
    if date_time.notna().sum() == 0:
        st.sidebar.warning(f"{time_col} could not be interpreted as numeric time or date.")
        return filtered

    min_date = date_time.min().date()
    max_date = date_time.max().date()
    selected_dates = st.sidebar.date_input(
        f"Date range for: {time_col}",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
        filtered = filtered[(date_time.dt.date >= start_date) & (date_time.dt.date <= end_date)]

    return filtered


def prepare_numeric_dataframe(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    numeric_df = pd.DataFrame(index=df.index)
    for col in numeric_cols:
        numeric_df[col] = to_numeric_series(df[col])
    return numeric_df


def calculate_correlation_pvalues(
    numeric_df: pd.DataFrame,
    method: str,
    min_periods: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate pairwise correlation coefficients, p-values, and paired observations."""
    columns = numeric_df.columns.tolist()
    corr_matrix = pd.DataFrame(np.nan, index=columns, columns=columns, dtype=float)
    pvalue_matrix = pd.DataFrame(np.nan, index=columns, columns=columns, dtype=float)
    nobs_matrix = pd.DataFrame(0, index=columns, columns=columns, dtype=int)

    method_lower = method.lower()

    for row_col in columns:
        for col_col in columns:
            paired = numeric_df[[row_col, col_col]].dropna()
            nobs = len(paired)
            nobs_matrix.loc[row_col, col_col] = nobs

            if row_col == col_col:
                corr_matrix.loc[row_col, col_col] = 1.0 if nobs >= min_periods else np.nan
                pvalue_matrix.loc[row_col, col_col] = np.nan
                continue

            if nobs < max(min_periods, 2):
                continue

            x = paired[row_col].to_numpy(dtype=float)
            y = paired[col_col].to_numpy(dtype=float)

            if np.nanstd(x) == 0 or np.nanstd(y) == 0:
                continue

            try:
                if method_lower == "pearson":
                    result = stats.pearsonr(x, y)
                    corr_value = result.statistic
                    p_value = result.pvalue
                else:
                    result = stats.spearmanr(x, y, nan_policy="omit")
                    corr_value = result.statistic
                    p_value = result.pvalue

                corr_matrix.loc[row_col, col_col] = corr_value
                pvalue_matrix.loc[row_col, col_col] = p_value
            except Exception:
                corr_matrix.loc[row_col, col_col] = np.nan
                pvalue_matrix.loc[row_col, col_col] = np.nan

    return corr_matrix, pvalue_matrix, nobs_matrix


def significance_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.10:
        return "†"
    return ""


def format_p_value(p_value: float, p_value_digits: int) -> str:
    if pd.isna(p_value):
        return "NA"
    threshold = 10 ** (-p_value_digits)
    if p_value_digits > 0 and p_value < threshold:
        return f"<{threshold:.{p_value_digits}f}"
    return f"{p_value:.{p_value_digits}f}"


def make_correlation_pvalue_display_table(
    corr_matrix: pd.DataFrame,
    pvalue_matrix: pd.DataFrame,
    decimal_digits: int,
    p_value_digits: int,
    show_stars: bool = True,
) -> pd.DataFrame:
    display = pd.DataFrame(index=corr_matrix.index, columns=corr_matrix.columns, dtype=object)

    for row_col in corr_matrix.index:
        for col_col in corr_matrix.columns:
            corr_value = corr_matrix.loc[row_col, col_col]
            p_value = pvalue_matrix.loc[row_col, col_col]

            if pd.isna(corr_value):
                display.loc[row_col, col_col] = "NA"
                continue

            stars = significance_stars(p_value) if show_stars else ""
            if row_col == col_col:
                display.loc[row_col, col_col] = f"{corr_value:.{decimal_digits}f}"
            else:
                display.loc[row_col, col_col] = (
                    f"r = {corr_value:.{decimal_digits}f}{stars}; "
                    f"p = {format_p_value(p_value, p_value_digits)}"
                )

    return display


def make_significance_decision_matrix(pvalue_matrix: pd.DataFrame, alpha_level: float) -> pd.DataFrame:
    decision = pd.DataFrame(index=pvalue_matrix.index, columns=pvalue_matrix.columns, dtype=object)

    for row_col in pvalue_matrix.index:
        for col_col in pvalue_matrix.columns:
            p_value = pvalue_matrix.loc[row_col, col_col]
            if row_col == col_col:
                decision.loc[row_col, col_col] = "-"
            elif pd.isna(p_value):
                decision.loc[row_col, col_col] = "Not available"
            elif p_value < alpha_level:
                decision.loc[row_col, col_col] = "Significant"
            else:
                decision.loc[row_col, col_col] = "Not significant"

    return decision


def get_colormap(palette_name: str):
    palette = COLOR_PALETTES.get(palette_name, "viridis")
    if isinstance(palette, str):
        return plt.get_cmap(palette)
    return LinearSegmentedColormap.from_list(palette_name, palette, N=256)


def wrap_labels(labels: List[str], max_length: int = 24) -> List[str]:
    wrapped = []
    for label in labels:
        text = str(label)
        if len(text) <= max_length:
            wrapped.append(text)
            continue
        parts = text.split()
        lines = []
        current = ""
        for part in parts:
            if len(current + " " + part) <= max_length:
                current = (current + " " + part).strip()
            else:
                if current:
                    lines.append(current)
                current = part
        if current:
            lines.append(current)
        wrapped.append("\n".join(lines) if lines else text)
    return wrapped


# =====================================================
# EXCEL EXPORT
# =====================================================

def style_excel_workbook(workbook) -> None:
    header_fill = PatternFill(start_color=BRAND_COLOR, end_color=BRAND_COLOR, fill_type="solid")
    white_font = Font(color="FFFFFF", bold=True)
    thin_border = Border(
        left=Side(style="thin", color="D9E2F3"),
        right=Side(style="thin", color="D9E2F3"),
        top=Side(style="thin", color="D9E2F3"),
        bottom=Side(style="thin", color="D9E2F3"),
    )

    for sheet_name in workbook.sheetnames:
        worksheet = workbook[sheet_name]
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.font = white_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border

        for row in worksheet.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.border = thin_border

        for col_idx in range(1, worksheet.max_column + 1):
            col_letter = get_column_letter(col_idx)
            max_length = 0
            for cell in worksheet[col_letter]:
                if cell.value is not None:
                    max_length = max(max_length, len(str(cell.value)))
            worksheet.column_dimensions[col_letter].width = min(max(max_length + 2, 12), 45)


def dataframe_to_excel_bytes(
    corr_matrix: pd.DataFrame,
    pvalue_matrix: pd.DataFrame,
    nobs_matrix: pd.DataFrame,
    corr_pvalue_display: pd.DataFrame,
    significance_decision: pd.DataFrame,
    filtered_df: pd.DataFrame,
    numeric_df: pd.DataFrame,
    metadata: Dict,
    decimal_digits: int,
    p_value_digits: int,
) -> bytes:
    output = BytesIO()

    metadata_df = pd.DataFrame(
        [{"Item": key, "Value": value} for key, value in metadata.items()]
    )

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        metadata_df.to_excel(writer, sheet_name="Metadata", index=False)
        corr_matrix.round(decimal_digits).to_excel(writer, sheet_name="Correlation Matrix")
        pvalue_matrix.round(p_value_digits).to_excel(writer, sheet_name="P-value Matrix")
        nobs_matrix.to_excel(writer, sheet_name="Paired Observations")
        corr_pvalue_display.to_excel(writer, sheet_name="Corr with P-values")
        significance_decision.to_excel(writer, sheet_name="Significance Decision")
        numeric_df.to_excel(writer, sheet_name="Numeric Data", index=False)
        filtered_df.to_excel(writer, sheet_name="Filtered Data", index=False)
        style_excel_workbook(writer.book)

    output.seek(0)
    return output.getvalue()


# =====================================================
# FIGURE EXPORT
# =====================================================

def fig_to_png_bytes(fig, dpi: int, transparent_background: bool = False) -> bytes:
    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="none" if transparent_background else "white",
        transparent=transparent_background,
    )
    buffer.seek(0)
    return buffer.getvalue()


# =====================================================
# CORRELATION HEATMAP
# =====================================================

def create_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    pvalue_matrix: pd.DataFrame,
    palette_name: str,
    title: str,
    subtitle: str,
    figure_width: float,
    figure_height: float,
    title_font_size: int,
    subtitle_font_size: int,
    tick_font_size: int,
    value_font_size: int,
    colorbar_font_size: int,
    label_rotation: int,
    show_values: bool,
    annotation_mode: str,
    decimal_digits: int,
    p_value_digits: int,
    show_grid: bool,
    grid_width: float,
    label_wrap_length: int,
    font_family: str,
) -> plt.Figure:
    plt.rcParams["font.family"] = font_family

    values = corr_matrix.to_numpy(dtype=float)
    n = len(corr_matrix)

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    cmap = get_colormap(palette_name)
    image = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    labels = wrap_labels(corr_matrix.columns.tolist(), max_length=label_wrap_length)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=label_rotation, ha="right" if label_rotation else "center", fontsize=tick_font_size)
    ax.set_yticklabels(labels, fontsize=tick_font_size)

    if show_grid:
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=grid_width)
        ax.tick_params(which="minor", bottom=False, left=False)

    if show_values:
        for i in range(n):
            for j in range(n):
                value = values[i, j]
                p_value = pvalue_matrix.iloc[i, j] if pvalue_matrix is not None else np.nan

                if np.isnan(value):
                    label = "NA"
                    text_color = "#333333"
                else:
                    stars = significance_stars(p_value)
                    corr_label = f"{value:.{decimal_digits}f}"

                    if annotation_mode == "Correlation only" or i == j:
                        label = corr_label
                    elif annotation_mode == "Correlation + significance stars":
                        label = f"{corr_label}{stars}"
                    elif annotation_mode == "Correlation + p-value":
                        label = f"r={corr_label}\np={format_p_value(p_value, p_value_digits)}"
                    else:
                        label = f"r={corr_label}{stars}\np={format_p_value(p_value, p_value_digits)}"

                    text_color = "white" if abs(value) >= 0.62 else "#222222"
                ax.text(j, i, label, ha="center", va="center", fontsize=value_font_size, color=text_color)

    ax.set_title(title, fontsize=title_font_size, fontweight="bold", pad=24)
    if subtitle.strip():
        ax.text(
            0.5,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=subtitle_font_size,
            color="#444444",
        )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=colorbar_font_size)
    cbar.set_label("Correlation coefficient", fontsize=colorbar_font_size)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    return fig


# =====================================================
# SCATTERPLOT
# =====================================================

def create_scatterplot(
    df: pd.DataFrame,
    x_var: str,
    y_var: str,
    color_by: Optional[str],
    marker: str,
    point_size: int,
    alpha: float,
    edge_width: float,
    base_color: str,
    trendline_color: str,
    add_trendline: bool,
    show_point_labels: bool,
    label_col: Optional[str],
    max_point_labels: int,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    figure_width: float,
    figure_height: float,
    title_font_size: int,
    subtitle_font_size: int,
    axis_font_size: int,
    tick_font_size: int,
    legend_font_size: int,
    point_label_font_size: int,
    show_grid: bool,
    font_family: str,
    scatter_cmap_name: str,
) -> plt.Figure:
    plt.rcParams["font.family"] = font_family

    plot_df = df.copy()
    plot_df[x_var] = to_numeric_series(plot_df[x_var])
    plot_df[y_var] = to_numeric_series(plot_df[y_var])
    plot_df = plot_df.dropna(subset=[x_var, y_var])

    fig, ax = plt.subplots(figsize=(figure_width, figure_height))

    if color_by and color_by != "None" and color_by in plot_df.columns:
        categories = plot_df[color_by].fillna("Missing").astype(str)
        unique_categories = sorted(categories.unique().tolist(), key=lambda x: str(x).lower())
        cmap = plt.get_cmap(SCATTER_CMAPS.get(scatter_cmap_name, "tab10"))
        denom = max(len(unique_categories) - 1, 1)

        for idx, category in enumerate(unique_categories):
            mask = categories == category
            ax.scatter(
                plot_df.loc[mask, x_var],
                plot_df.loc[mask, y_var],
                s=point_size,
                alpha=alpha,
                marker=marker,
                color=cmap(idx / denom),
                edgecolor="white",
                linewidth=edge_width,
                label=str(category),
            )
        ax.legend(frameon=True, fontsize=legend_font_size, title=color_by, title_fontsize=legend_font_size)
    else:
        ax.scatter(
            plot_df[x_var],
            plot_df[y_var],
            s=point_size,
            alpha=alpha,
            marker=marker,
            color=base_color,
            edgecolor="white",
            linewidth=edge_width,
        )

    if add_trendline and len(plot_df) >= 2:
        x = plot_df[x_var].to_numpy(dtype=float)
        y = plot_df[y_var].to_numpy(dtype=float)
        finite_mask = np.isfinite(x) & np.isfinite(y)
        if finite_mask.sum() >= 2:
            coef = np.polyfit(x[finite_mask], y[finite_mask], 1)
            x_line = np.linspace(np.nanmin(x[finite_mask]), np.nanmax(x[finite_mask]), 100)
            y_line = coef[0] * x_line + coef[1]
            ax.plot(x_line, y_line, color=trendline_color, linewidth=2.0, linestyle="--", label="Linear trend")

    if show_point_labels and label_col and label_col != "None" and label_col in plot_df.columns:
        label_df = plot_df.head(max_point_labels)
        for _, row in label_df.iterrows():
            ax.annotate(
                str(row[label_col]),
                (row[x_var], row[y_var]),
                textcoords="offset points",
                xytext=(5, 4),
                ha="left",
                fontsize=point_label_font_size,
                color="#333333",
            )

    ax.set_title(title, fontsize=title_font_size, fontweight="bold", pad=20)
    if subtitle.strip():
        ax.text(
            0.5,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=subtitle_font_size,
            color="#444444",
        )

    ax.set_xlabel(x_label or x_var, fontsize=axis_font_size, labelpad=10)
    ax.set_ylabel(y_label or y_var, fontsize=axis_font_size, labelpad=10)
    ax.tick_params(axis="both", labelsize=tick_font_size)

    if show_grid:
        ax.grid(axis="both", linestyle="--", linewidth=0.6, alpha=0.35)
        ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def create_pairwise_scatter_matrix(
    df: pd.DataFrame,
    variables: List[str],
    color_by: Optional[str],
    figure_width: float,
    figure_height: float,
    point_size: int,
    alpha: float,
    tick_font_size: int,
    label_font_size: int,
    title: str,
    font_family: str,
    scatter_cmap_name: str,
) -> plt.Figure:
    plt.rcParams["font.family"] = font_family

    matrix_df = df.copy()
    for col in variables:
        matrix_df[col] = to_numeric_series(matrix_df[col])
    matrix_df = matrix_df.dropna(subset=variables, how="all")

    n = len(variables)
    fig, axes = plt.subplots(n, n, figsize=(figure_width, figure_height))

    if n == 1:
        axes = np.array([[axes]])

    categories = None
    unique_categories = []
    cmap = plt.get_cmap(SCATTER_CMAPS.get(scatter_cmap_name, "tab10"))
    if color_by and color_by != "None" and color_by in matrix_df.columns:
        categories = matrix_df[color_by].fillna("Missing").astype(str)
        unique_categories = sorted(categories.unique().tolist(), key=lambda x: str(x).lower())

    for i, y_var in enumerate(variables):
        for j, x_var in enumerate(variables):
            ax = axes[i, j]

            if i == j:
                values = matrix_df[x_var].dropna()
                ax.hist(values, bins=18, color="#4F6D7A", alpha=0.85, edgecolor="white")
            else:
                if categories is not None and unique_categories:
                    denom = max(len(unique_categories) - 1, 1)
                    for idx, category in enumerate(unique_categories):
                        mask = categories == category
                        ax.scatter(
                            matrix_df.loc[mask, x_var],
                            matrix_df.loc[mask, y_var],
                            s=point_size,
                            alpha=alpha,
                            color=cmap(idx / denom),
                            edgecolor="white",
                            linewidth=0.3,
                        )
                else:
                    ax.scatter(
                        matrix_df[x_var],
                        matrix_df[y_var],
                        s=point_size,
                        alpha=alpha,
                        color="#1F4E79",
                        edgecolor="white",
                        linewidth=0.3,
                    )

            if i == n - 1:
                ax.set_xlabel(x_var, fontsize=label_font_size)
            else:
                ax.set_xticklabels([])

            if j == 0:
                ax.set_ylabel(y_var, fontsize=label_font_size)
            else:
                ax.set_yticklabels([])

            ax.tick_params(axis="both", labelsize=tick_font_size)
            ax.grid(axis="both", linestyle="--", linewidth=0.4, alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig


# =====================================================
# USER INTERFACE: HEADER
# =====================================================

with st.container():
    left, right = st.columns([1, 4])
    with left:
        if LOGO_PATH.exists():
            safe_streamlit_image(LOGO_PATH, width=220)
        else:
            st.markdown("### STATCAL")
    with right:
        st.title(APP_NAME)
        st.subheader(APP_TITLE)
        st.caption(
            "A Python Streamlit application for analyzing panel data through Pearson or Spearman "
            "correlation matrices with p-values, publication-ready correlation heatmaps, and flexible scatterplots."
        )

st.markdown(
    f"""
    **Website:** [{WEBSITE_URL}]({WEBSITE_URL})  
    **Training Data / Sample Data:** [Open Google Drive Folder]({TRAINING_DATA_URL})  
    **Purpose:** Upload Excel data, filter by company/year/category, select numeric variables, compute correlations with p-values, evaluate statistical significance, and export high-resolution figures suitable for scientific publications.

    ---
    """
)


# =====================================================
# USER INTERFACE: DATA INPUT
# =====================================================

st.sidebar.header("1. Data Input")
st.sidebar.markdown(
    f"**Training Data / Sample Data:** [Open Google Drive Folder]({TRAINING_DATA_URL})"
)
st.sidebar.caption("Use this Google Drive folder to download example Excel files for practicing the analysis workflow.")

uploaded_file = st.sidebar.file_uploader(
    "Upload Excel file",
    type=["xlsx", "xls"],
    help="Upload panel data in Excel format. The application will detect numeric variables automatically.",
)

use_sample_data = False
if uploaded_file is None and SAMPLE_DATA_PATH.exists():
    use_sample_data = st.sidebar.checkbox("Use sample data: data_sektor_energi.xlsx", value=True)

try:
    if uploaded_file is not None:
        excel_source = BytesIO(uploaded_file.getvalue())
        source_name = uploaded_file.name
    elif use_sample_data:
        excel_source = SAMPLE_DATA_PATH
        source_name = SAMPLE_DATA_PATH.name
    else:
        st.info("Please upload an Excel file to start the analysis.")
        st.stop()

    excel_file = pd.ExcelFile(excel_source)
    sheet_name = st.sidebar.selectbox("Worksheet", excel_file.sheet_names, index=0)
    df = pd.read_excel(excel_file, sheet_name=sheet_name)
    df = clean_dataframe(df)

except Exception as exc:
    st.error("Failed to read the Excel file.")
    st.exception(exc)
    st.stop()

if df.empty:
    st.error("The selected worksheet is empty.")
    st.stop()

columns = df.columns.tolist()
numeric_candidates = detect_numeric_columns(df)

if not numeric_candidates:
    st.error("No numeric variables were detected in the selected worksheet.")
    st.stop()


# =====================================================
# SIDEBAR: FILTERS
# =====================================================

st.sidebar.header("2. Flexible Filters")

filter_cols = st.sidebar.multiselect(
    "Select category variables for filtering",
    options=columns,
    default=default_filter_columns(columns),
    help="Examples: Company, Source Code, Year, Sector, or other categorical variables.",
)

filtered_df = apply_category_filters(df, filter_cols)

available_time_cols = candidate_time_columns(df)
default_time_index = 0
if available_time_cols:
    default_time_index = 1

time_col_options = ["None"] + columns
preferred_time_col = "None"
for candidate in ["Year", "Tahun", "Date", "Time", "Period", "Periode"]:
    if candidate in columns:
        preferred_time_col = candidate
        break
if preferred_time_col in time_col_options:
    default_time_index = time_col_options.index(preferred_time_col)

time_col = st.sidebar.selectbox(
    "Optional time/date variable for range filtering",
    options=time_col_options,
    index=default_time_index,
)
filtered_df = apply_time_filter(filtered_df, time_col)

if filtered_df.empty:
    st.error("No rows remain after filtering. Please adjust the filter settings.")
    st.stop()


# =====================================================
# SIDEBAR: CORRELATION SETTINGS
# =====================================================

st.sidebar.header("3. Correlation Settings")

correlation_method = st.sidebar.radio(
    "Correlation method",
    options=["Pearson", "Spearman"],
    index=0,
)

default_numeric = get_default_numeric_columns(numeric_candidates)
selected_numeric_cols = st.sidebar.multiselect(
    "Select numeric variables",
    options=numeric_candidates,
    default=default_numeric,
    help="Select two or more numeric variables for the correlation matrix.",
)

if len(selected_numeric_cols) < 2:
    st.warning("Please select at least two numeric variables.")
    st.stop()

decimal_digits = st.sidebar.slider("Correlation decimal digits", min_value=0, max_value=6, value=3, step=1)
p_value_digits = st.sidebar.slider("P-value decimal digits", min_value=1, max_value=6, value=3, step=1)
alpha_level = st.sidebar.selectbox("Significance level (alpha)", [0.01, 0.05, 0.10], index=1)
min_periods = st.sidebar.slider("Minimum paired observations", min_value=1, max_value=20, value=2, step=1)

numeric_df = prepare_numeric_dataframe(filtered_df, selected_numeric_cols)
valid_numeric_rows = numeric_df.dropna(how="all")

if valid_numeric_rows.empty:
    st.error("No valid numeric data remain after conversion and filtering.")
    st.stop()

corr_matrix, pvalue_matrix, nobs_matrix = calculate_correlation_pvalues(
    numeric_df=numeric_df,
    method=correlation_method,
    min_periods=min_periods,
)

corr_pvalue_display = make_correlation_pvalue_display_table(
    corr_matrix=corr_matrix,
    pvalue_matrix=pvalue_matrix,
    decimal_digits=decimal_digits,
    p_value_digits=p_value_digits,
    show_stars=True,
)

significance_decision = make_significance_decision_matrix(
    pvalue_matrix=pvalue_matrix,
    alpha_level=alpha_level,
)


# =====================================================
# SIDEBAR: HEATMAP SETTINGS
# =====================================================

st.sidebar.header("4. Correlation Heatmap Style")

palette_name = st.sidebar.selectbox("Publication color palette", list(COLOR_PALETTES.keys()), index=0)
font_family = st.sidebar.selectbox("Font family", ["Arial", "Times New Roman", "DejaVu Sans", "DejaVu Serif"], index=2)

heatmap_title = st.sidebar.text_area(
    "Heatmap title",
    value=f"{correlation_method} Correlation Matrix",
    height=68,
)
heatmap_subtitle = st.sidebar.text_input(
    "Heatmap subtitle",
    value="Filtered panel data based on selected variables",
)

figure_width = st.sidebar.slider("Heatmap width", 5.0, 24.0, 12.0, 0.5)
figure_height = st.sidebar.slider("Heatmap height", 4.0, 24.0, 10.0, 0.5)
title_font_size = st.sidebar.slider("Title font size", 10, 42, 18)
subtitle_font_size = st.sidebar.slider("Subtitle font size", 8, 28, 11)
tick_font_size = st.sidebar.slider("Axis label font size", 6, 24, 9)
value_font_size = st.sidebar.slider("Cell value font size", 5, 24, 8)
colorbar_font_size = st.sidebar.slider("Colorbar font size", 6, 22, 9)
label_rotation = st.sidebar.slider("X-axis label rotation", 0, 90, 45, 5)
label_wrap_length = st.sidebar.slider("Label wrap length", 8, 50, 22, 1)
show_heatmap_values = st.sidebar.checkbox("Show values inside heatmap cells", value=True)
annotation_mode = st.sidebar.selectbox(
    "Heatmap annotation mode",
    [
        "Correlation only",
        "Correlation + significance stars",
        "Correlation + p-value",
        "Correlation + p-value + significance stars",
    ],
    index=3,
)
show_heatmap_grid = st.sidebar.checkbox("Show cell grid", value=True)
grid_width = st.sidebar.slider("Grid line width", 0.1, 3.0, 0.8, 0.1)


# =====================================================
# SIDEBAR: SCATTERPLOT SETTINGS
# =====================================================

st.sidebar.header("5. Scatterplot Settings")

x_var = st.sidebar.selectbox("X variable", selected_numeric_cols, index=0)
y_default_index = 1 if len(selected_numeric_cols) > 1 else 0
y_var = st.sidebar.selectbox("Y variable", selected_numeric_cols, index=y_default_index)

color_options = ["None"] + columns
preferred_color = "None"
for candidate in ["Company", "Source Code", "Sector", "Year"]:
    if candidate in columns:
        preferred_color = candidate
        break
color_by = st.sidebar.selectbox(
    "Color points by category",
    options=color_options,
    index=color_options.index(preferred_color) if preferred_color in color_options else 0,
)

scatter_title = st.sidebar.text_area("Scatterplot title", value=f"Scatterplot: {y_var} vs {x_var}", height=68)
scatter_subtitle = st.sidebar.text_input("Scatterplot subtitle", value="Filtered panel data")
x_axis_label = st.sidebar.text_input("X-axis label", value=x_var)
y_axis_label = st.sidebar.text_input("Y-axis label", value=y_var)

scatter_cmap_name = st.sidebar.selectbox("Scatter category palette", list(SCATTER_CMAPS.keys()), index=0)
base_color = st.sidebar.color_picker("Single-color scatter points", "#1F4E79")
trendline_color = st.sidebar.color_picker("Trendline color", "#C55A11")
marker = st.sidebar.selectbox("Marker style", MARKERS, index=0)
point_size = st.sidebar.slider("Point size", 10, 300, 80, 5)
point_alpha = st.sidebar.slider("Point transparency", 0.10, 1.00, 0.82, 0.01)
edge_width = st.sidebar.slider("Point edge width", 0.0, 3.0, 0.6, 0.1)
add_trendline = st.sidebar.checkbox("Add linear trendline", value=True)
show_point_labels = st.sidebar.checkbox("Show point labels", value=False)
label_col = "None"
max_point_labels = 30
point_label_font_size = 8
if show_point_labels:
    label_col = st.sidebar.selectbox("Point label variable", ["None"] + columns, index=0)
    max_point_labels = st.sidebar.slider("Maximum point labels", 5, 200, 40, 5)
    point_label_font_size = st.sidebar.slider("Point label font size", 5, 18, 8)

scatter_width = st.sidebar.slider("Scatterplot width", 5.0, 24.0, 11.0, 0.5)
scatter_height = st.sidebar.slider("Scatterplot height", 4.0, 18.0, 7.0, 0.5)
scatter_title_font_size = st.sidebar.slider("Scatter title font size", 10, 42, 18)
scatter_subtitle_font_size = st.sidebar.slider("Scatter subtitle font size", 8, 28, 11)
scatter_axis_font_size = st.sidebar.slider("Scatter axis font size", 8, 28, 12)
scatter_tick_font_size = st.sidebar.slider("Scatter tick font size", 6, 24, 10)
scatter_legend_font_size = st.sidebar.slider("Scatter legend font size", 6, 24, 9)
show_scatter_grid = st.sidebar.checkbox("Show scatterplot grid", value=True)


# =====================================================
# SIDEBAR: PAIRWISE SCATTER MATRIX
# =====================================================

st.sidebar.header("6. Pairwise Scatter Matrix")
show_pairwise_matrix = st.sidebar.checkbox("Create pairwise scatterplot matrix", value=False)
pairwise_vars = selected_numeric_cols[:4]
if show_pairwise_matrix:
    pairwise_vars = st.sidebar.multiselect(
        "Variables for pairwise scatter matrix",
        options=selected_numeric_cols,
        default=selected_numeric_cols[: min(4, len(selected_numeric_cols))],
        help="For readability, use two to six variables.",
    )
    pairwise_width = st.sidebar.slider("Pairwise matrix width", 6.0, 28.0, 13.0, 0.5)
    pairwise_height = st.sidebar.slider("Pairwise matrix height", 6.0, 28.0, 13.0, 0.5)
    pairwise_point_size = st.sidebar.slider("Pairwise point size", 5, 120, 25, 5)
    pairwise_alpha = st.sidebar.slider("Pairwise point transparency", 0.10, 1.00, 0.70, 0.01)
    pairwise_tick_font_size = st.sidebar.slider("Pairwise tick font size", 5, 18, 7)
    pairwise_label_font_size = st.sidebar.slider("Pairwise label font size", 5, 20, 8)


# =====================================================
# SIDEBAR: DOWNLOAD SETTINGS
# =====================================================

st.sidebar.header("7. Export Settings")
dpi = st.sidebar.selectbox("PNG resolution / DPI", [300, 600, 900, 1200, 1500], index=1)
transparent_background = st.sidebar.checkbox("Transparent PNG background", value=False)


# =====================================================
# MAIN DISPLAY: DATA SUMMARY
# =====================================================

st.subheader("Dataset Preview")
st.write(f"**Source:** {source_name} | **Worksheet:** {sheet_name}")
st.dataframe(make_arrow_safe_dataframe(df.head(50)))

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
with metric_1:
    st.metric("Rows after filtering", f"{len(filtered_df):,}")
with metric_2:
    st.metric("Columns", f"{len(df.columns):,}")
with metric_3:
    st.metric("Selected numeric variables", f"{len(selected_numeric_cols):,}")
with metric_4:
    st.metric("Correlation method", correlation_method)

with st.expander("Filtered data preview", expanded=False):
    st.dataframe(make_arrow_safe_dataframe(filtered_df.head(100)))

with st.expander("Detected numeric variables", expanded=False):
    st.write(numeric_candidates)


# =====================================================
# MAIN DISPLAY: CORRELATION MATRIX
# =====================================================

st.subheader("Correlation Matrix")
st.dataframe(make_arrow_safe_dataframe(corr_matrix.round(decimal_digits)))

st.subheader("P-value Matrix")
st.caption(
    f"P-values are calculated pairwise using the selected {correlation_method} correlation method. "
    f"A correlation is considered significant when p-value < alpha ({alpha_level}). "
    "The diagonal p-values are not applicable because a variable is perfectly correlated with itself."
)
st.dataframe(make_arrow_safe_dataframe(pvalue_matrix.round(p_value_digits)))

st.subheader("Correlation Matrix with P-values")
st.caption("Significance symbols: *** p<0.001, ** p<0.01, * p<0.05, † p<0.10.")
st.dataframe(make_arrow_safe_dataframe(corr_pvalue_display))

with st.expander("Significance decision and paired observations", expanded=False):
    st.write(f"**Significance decision at alpha = {alpha_level}**")
    st.dataframe(make_arrow_safe_dataframe(significance_decision))
    st.write("**Number of paired observations used for each correlation**")
    st.dataframe(make_arrow_safe_dataframe(nobs_matrix))

heatmap_fig = create_correlation_heatmap(
    corr_matrix=corr_matrix,
    pvalue_matrix=pvalue_matrix,
    palette_name=palette_name,
    title=heatmap_title,
    subtitle=heatmap_subtitle,
    figure_width=figure_width,
    figure_height=figure_height,
    title_font_size=title_font_size,
    subtitle_font_size=subtitle_font_size,
    tick_font_size=tick_font_size,
    value_font_size=value_font_size,
    colorbar_font_size=colorbar_font_size,
    label_rotation=label_rotation,
    show_values=show_heatmap_values,
    annotation_mode=annotation_mode,
    decimal_digits=decimal_digits,
    p_value_digits=p_value_digits,
    show_grid=show_heatmap_grid,
    grid_width=grid_width,
    label_wrap_length=label_wrap_length,
    font_family=font_family,
)

st.subheader("Publication-Ready Correlation Heatmap")
st.pyplot(heatmap_fig)

heatmap_png = fig_to_png_bytes(heatmap_fig, dpi=dpi, transparent_background=transparent_background)
st.download_button(
    label=f"⬇️ Download Correlation Heatmap PNG ({dpi} DPI)",
    data=heatmap_png,
    file_name="statcal_online_correlation_heatmap.png",
    mime="image/png",
)
plt.close(heatmap_fig)


# =====================================================
# MAIN DISPLAY: SCATTERPLOT
# =====================================================

st.subheader("Scatterplot Between Selected Variables")

scatter_fig = create_scatterplot(
    df=filtered_df,
    x_var=x_var,
    y_var=y_var,
    color_by=color_by,
    marker=marker,
    point_size=point_size,
    alpha=point_alpha,
    edge_width=edge_width,
    base_color=base_color,
    trendline_color=trendline_color,
    add_trendline=add_trendline,
    show_point_labels=show_point_labels,
    label_col=label_col,
    max_point_labels=max_point_labels,
    title=scatter_title,
    subtitle=scatter_subtitle,
    x_label=x_axis_label,
    y_label=y_axis_label,
    figure_width=scatter_width,
    figure_height=scatter_height,
    title_font_size=scatter_title_font_size,
    subtitle_font_size=scatter_subtitle_font_size,
    axis_font_size=scatter_axis_font_size,
    tick_font_size=scatter_tick_font_size,
    legend_font_size=scatter_legend_font_size,
    point_label_font_size=point_label_font_size,
    show_grid=show_scatter_grid,
    font_family=font_family,
    scatter_cmap_name=scatter_cmap_name,
)

st.pyplot(scatter_fig)

scatter_png = fig_to_png_bytes(scatter_fig, dpi=dpi, transparent_background=transparent_background)
st.download_button(
    label=f"⬇️ Download Scatterplot PNG ({dpi} DPI)",
    data=scatter_png,
    file_name="statcal_online_scatterplot.png",
    mime="image/png",
)
plt.close(scatter_fig)


# =====================================================
# MAIN DISPLAY: PAIRWISE SCATTER MATRIX
# =====================================================

if show_pairwise_matrix:
    st.subheader("Pairwise Scatterplot Matrix")
    if len(pairwise_vars) < 2:
        st.warning("Select at least two variables for the pairwise scatterplot matrix.")
    elif len(pairwise_vars) > 6:
        st.warning("For readability and speed, please select a maximum of six variables.")
    else:
        pairwise_fig = create_pairwise_scatter_matrix(
            df=filtered_df,
            variables=pairwise_vars,
            color_by=color_by,
            figure_width=pairwise_width,
            figure_height=pairwise_height,
            point_size=pairwise_point_size,
            alpha=pairwise_alpha,
            tick_font_size=pairwise_tick_font_size,
            label_font_size=pairwise_label_font_size,
            title="Pairwise Scatterplot Matrix",
            font_family=font_family,
            scatter_cmap_name=scatter_cmap_name,
        )
        st.pyplot(pairwise_fig)
        pairwise_png = fig_to_png_bytes(pairwise_fig, dpi=dpi, transparent_background=transparent_background)
        st.download_button(
            label=f"⬇️ Download Pairwise Scatter Matrix PNG ({dpi} DPI)",
            data=pairwise_png,
            file_name="statcal_online_pairwise_scatter_matrix.png",
            mime="image/png",
        )
        plt.close(pairwise_fig)


# =====================================================
# MAIN DISPLAY: EXPORT TABLES
# =====================================================

st.subheader("Export Tables")
metadata = {
    "Application": f"{APP_NAME} - {APP_TITLE}",
    "Website": WEBSITE_URL,
    "Training Data URL": TRAINING_DATA_URL,
    "Source File": source_name,
    "Worksheet": sheet_name,
    "Rows in Original Data": len(df),
    "Rows after Filtering": len(filtered_df),
    "Selected Numeric Variables": ", ".join(selected_numeric_cols),
    "Correlation Method": correlation_method,
    "Correlation Decimal Digits": decimal_digits,
    "P-value Decimal Digits": p_value_digits,
    "Significance Level Alpha": alpha_level,
    "Minimum Paired Observations": min_periods,
}

excel_bytes = dataframe_to_excel_bytes(
    corr_matrix=corr_matrix,
    pvalue_matrix=pvalue_matrix,
    nobs_matrix=nobs_matrix,
    corr_pvalue_display=corr_pvalue_display,
    significance_decision=significance_decision,
    filtered_df=filtered_df,
    numeric_df=numeric_df,
    metadata=metadata,
    decimal_digits=decimal_digits,
    p_value_digits=p_value_digits,
)

st.download_button(
    label="⬇️ Download Correlation, P-values, and Filtered Data to Excel",
    data=excel_bytes,
    file_name="statcal_online_panel_correlation_analysis.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
