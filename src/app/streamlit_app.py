"""Modern editorial Traditional Chinese Streamlit UI for Climate-RAG (Light + Dark theme)."""
import html
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src.app import (
    ClimateRagAppService,
    SCORE_NOTES,
    build_comparison_overview_rows,
    build_settings_signature,
    format_benchmark_display_tables,
    format_settings_summary,
    highlight_inline_citations,
    is_likely_non_english,
    is_result_stale,
    make_text_preview,
)
from src.app.charts import (
    build_latency_tradeoff_chart,
    build_query_type_chart,
    build_rag_pilot_chart,
    build_reranker_comparison_chart,
    build_retrieval_quality_chart,
    build_stance_confusion_heatmap,
    build_topk_tradeoff_chart,
)
from src.config import load_config
from src.rag import OllamaClient

EXAMPLE_CLAIMS = [
    ("🌍 人類活動與暖化", "Human activity is causing global warming."),
    ("🌊 暖化與海平面上升", "Sea levels are rising as the climate warms."),
    ("☀️ 太陽活動解釋暖化", "Solar activity explains recent global warming."),
    ("🚫 否定人類主因（反駁）", "Humans are not the primary cause of global warming."),
]

METHOD_META = {
    "weighted_rrf": ("Weighted RRF", "#14B8A6", "加權混合（最佳）"),
    "dense": ("Dense", "#0EA5E9", "語意向量"),
    "rrf": ("Equal RRF", "#F59E0B", "等權混合"),
    "tfidf": ("TF-IDF", "#64748B", "HW2 關鍵字"),
    "no_rag": ("No-RAG", "#94A3B8", "純模型對照"),
}


def build_theme_css(dark: bool) -> str:
    if dark:
        v = {
            "bg": "#0B1120",
            "surface": "#111827",
            "surface_2": "#1E293B",
            "sidebar_bg": "#0F172A",
            "border": "#263244",
            "border_strong": "#334155",
            "text": "#F8FAFC",
            "text_body": "#E2E8F0",
            "text_muted": "#CBD5E1",
            "text_subtle": "#94A3B8",
            "accent": "#14B8A6",
            "accent_fg": "#042F2E",
            "chip_teal_bg": "#134E4A",
            "chip_teal_fg": "#5EEAD4",
            "chip_teal_bd": "#115E59",
            "ok_bg": "#064E3B",
            "ok_fg": "#6EE7B7",
            "ok_bd": "#065F46",
            "warn_bg": "#78350F",
            "warn_fg": "#FDE68A",
            "warn_bd": "#92400E",
            "err_bg": "#881337",
            "err_fg": "#FDA4AF",
            "err_bd": "#9F1239",
            "rank_chip_bg": "#1E293B",
            "rank_chip_fg": "#CBD5E1",
            "stance_sup_bg": "#064E3B",
            "stance_sup_fg": "#6EE7B7",
            "stance_ref_bg": "#881337",
            "stance_ref_fg": "#FDA4AF",
            "stance_nei_bg": "#1E293B",
            "stance_nei_fg": "#CBD5E1",
            "toggle_off_bg": "#334155",
            "toggle_off_bd": "#64748B",
            "toggle_knob": "#F8FAFC",
            "shadow": "0 4px 16px rgba(0, 0, 0, 0.35)",
        }
    else:
        v = {
            "bg": "#F8FAFC",
            "surface": "#FFFFFF",
            "surface_2": "#F1F5F9",
            "sidebar_bg": "#EFF4F7",
            "border": "#E2E8F0",
            "border_strong": "#CBD5E1",
            "text": "#0F172A",
            "text_body": "#1E293B",
            "text_muted": "#475569",
            "text_subtle": "#64748B",
            "accent": "#0F766E",
            "accent_fg": "#FFFFFF",
            "chip_teal_bg": "#CCFBF1",
            "chip_teal_fg": "#0F766E",
            "chip_teal_bd": "#99F6E4",
            "ok_bg": "#ECFDF5",
            "ok_fg": "#047857",
            "ok_bd": "#A7F3D0",
            "warn_bg": "#FFFBEB",
            "warn_fg": "#B45309",
            "warn_bd": "#FDE68A",
            "err_bg": "#FFF1F2",
            "err_fg": "#BE123C",
            "err_bd": "#FECDD3",
            "rank_chip_bg": "#F1F5F9",
            "rank_chip_fg": "#475569",
            "stance_sup_bg": "#ECFDF5",
            "stance_sup_fg": "#065F46",
            "stance_ref_bg": "#FFF1F2",
            "stance_ref_fg": "#9F1239",
            "stance_nei_bg": "#F1F5F9",
            "stance_nei_fg": "#334155",
            "toggle_off_bg": "#CBD5E1",
            "toggle_off_bd": "#94A3B8",
            "toggle_knob": "#FFFFFF",
            "shadow": "0 2px 10px rgba(15, 23, 42, 0.04)",
        }

    return f"""
<style>
  :root {{
    --cr-bg: {v['bg']};
    --cr-surface: {v['surface']};
    --cr-surface-2: {v['surface_2']};
    --cr-sidebar-bg: {v['sidebar_bg']};
    --cr-border: {v['border']};
    --cr-border-strong: {v['border_strong']};
    --cr-text: {v['text']};
    --cr-text-body: {v['text_body']};
    --cr-text-muted: {v['text_muted']};
    --cr-text-subtle: {v['text_subtle']};
    --cr-accent: {v['accent']};
    --cr-shadow: {v['shadow']};
  }}

  /* Global app + transparent compact header + sidebar surfaces */
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: var(--cr-bg) !important;
    color: var(--cr-text) !important;
  }}
  [data-testid="stHeader"] {{
    background-color: transparent !important;
    border-bottom: none !important;
    height: 2.6rem !important;
  }}
  [data-testid="stToolbar"] {{
    top: 0.35rem !important;
    right: 0.75rem !important;
  }}
  /* Make collapsed sidebar reopen button (>>) clearly visible in both themes */
  .stApp [data-testid="stExpandSidebarButton"],
  .stApp [data-testid="collapsedControl"],
  .stApp [data-testid="stHeader"] button {{
    color: var(--cr-text) !important;
    background-color: var(--cr-surface-2) !important;
    border: 1px solid var(--cr-border-strong) !important;
    border-radius: 8px !important;
  }}
  .stApp [data-testid="stExpandSidebarButton"] svg,
  .stApp [data-testid="stExpandSidebarButton"] span,
  .stApp [data-testid="collapsedControl"] svg,
  .stApp [data-testid="stHeader"] svg,
  .stApp [data-testid="stSidebarCollapseButton"] svg {{
    color: var(--cr-text) !important;
    fill: var(--cr-text) !important;
  }}
  [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {{
    background-color: var(--cr-sidebar-bg) !important;
    color: var(--cr-text) !important;
    border-right: 1px solid var(--cr-border);
  }}
  [data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
  [data-testid="stSidebar"] span, [data-testid="stSidebar"] h3,
  [data-testid="stMain"] h1, [data-testid="stMain"] h2,
  [data-testid="stMain"] h3, [data-testid="stMain"] h4,
  [data-testid="stMain"] h5, [data-testid="stMain"] p,
  [data-testid="stMain"] label {{
    color: var(--cr-text);
  }}
  [data-testid="stCaptionContainer"] p {{
    color: var(--cr-text-subtle) !important;
  }}

  /* Tight balanced top spacing: zero wasted empty strip, zero title clipping */
  .block-container {{
    padding-top: 2.1rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1380px;
  }}
  [data-testid="stAppDeployButton"] {{ display: none !important; }}
  [data-testid="stMarkdownContainer"] {{ line-height: 1.65; }}

  /* Form / inputs / selectboxes / dropdown popovers / buttons / tabs / expanders theming */
  [data-testid="stForm"] {{
    background: var(--cr-surface) !important;
    border: 1px solid var(--cr-border-strong) !important;
    border-radius: 14px !important;
    padding: 0.75rem 0.9rem !important;
    box-shadow: var(--cr-shadow);
  }}
  [data-baseweb="input"], [data-baseweb="base-input"],
  [data-testid="stTextInput"] input {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text) !important;
    border-color: var(--cr-border-strong) !important;
    -webkit-text-fill-color: var(--cr-text) !important;
  }}
  [data-testid="stTextInput"] input::placeholder {{
    color: var(--cr-text-subtle) !important;
    -webkit-text-fill-color: var(--cr-text-subtle) !important;
  }}
  /* Selectbox & dropdown menu (covers both React Aria data-rac and BaseWeb) */
  .stApp [data-testid="stSelectbox"] div[role="group"][data-rac],
  .stApp [data-testid="stSelectbox"] div[role="group"],
  .stApp [data-testid="stSelectbox"] [data-baseweb="select"],
  .stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
  .stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div > div {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text) !important;
    border-color: var(--cr-border-strong) !important;
  }}
  .stApp [data-testid="stSelectbox"] div[role="group"][data-rac] {{
    border: 1px solid var(--cr-border-strong) !important;
  }}
  .stApp [data-testid="stSelectbox"] input[role="combobox"],
  .stApp [data-testid="stSelectbox"] input[role="combobox"][data-rac] {{
    background-color: transparent !important;
    color: var(--cr-text) !important;
    -webkit-text-fill-color: var(--cr-text) !important;
  }}
  .stApp [data-testid="stSelectbox"] button[aria-haspopup="listbox"],
  .stApp [data-testid="stSelectbox"] button[aria-label="Open"] {{
    background-color: transparent !important;
    color: var(--cr-text-muted) !important;
    border: none !important;
  }}
  .stApp [data-testid="stSelectbox"] button[aria-haspopup="listbox"] svg,
  .stApp [data-testid="stSelectbox"] button[aria-label="Open"] svg,
  .stApp [data-testid="stSelectbox"] [data-baseweb="select"] svg {{
    fill: var(--cr-text-muted) !important;
    color: var(--cr-text-muted) !important;
  }}
  .stApp [data-testid="stSelectbox"] [data-baseweb="select"] * {{
    color: var(--cr-text) !important;
    background-color: transparent !important;
  }}
  .stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
    background-color: var(--cr-surface-2) !important;
  }}
  /* React Aria virtual dropdown portal (renders outside .stApp under body) */
  div[data-testid="stSelectboxVirtualDropdown"],
  div[data-testid="stSelectboxVirtualDropdown"] div[role="listbox"],
  div[role="listbox"][data-rac],
  [data-testid="stMainMenuPopover"] {{
    background-color: var(--cr-surface) !important;
    border: 1px solid var(--cr-border-strong) !important;
    color: var(--cr-text) !important;
    box-shadow: var(--cr-shadow) !important;
  }}
  div[data-testid="stSelectboxVirtualDropdown"] div[role="option"],
  div[role="option"][data-rac] {{
    background-color: var(--cr-surface) !important;
    color: var(--cr-text-body) !important;
  }}
  div[data-testid="stSelectboxVirtualDropdown"] div[role="option"] *,
  div[role="option"][data-rac] * {{
    color: inherit !important;
  }}
  div[data-testid="stSelectboxVirtualDropdown"] div[role="option"]:hover,
  div[data-testid="stSelectboxVirtualDropdown"] div[role="option"][data-focused="true"],
  div[data-testid="stSelectboxVirtualDropdown"] div[role="option"][data-selected="true"],
  div[data-testid="stSelectboxVirtualDropdown"] div[role="option"][aria-selected="true"],
  div[role="option"][data-rac]:hover,
  div[role="option"][data-rac][data-focused="true"],
  div[role="option"][data-rac][data-selected="true"],
  div[role="option"][data-rac][aria-selected="true"] {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text) !important;
  }}
  div[data-testid="stSelectboxVirtualDropdown"] div[data-item-hl] {{
    background-color: transparent !important;
  }}
  /* Checkboxes, radios & OFF-state toggles (React Aria data-rac: label > span(hidden input) + div:first-of-type(control) + div(label)) */
  .stApp [data-testid="stCheckbox"] label[data-rac]:not([data-selected="true"]) > div:first-of-type:not([data-testid="stWidgetLabel"]):not(:has(> div)) {{
    background-color: var(--cr-surface-2) !important;
    border: 1.5px solid var(--cr-border-strong) !important;
  }}
  .stApp [data-testid="stCheckbox"] label[data-rac][data-selected="true"] > div:first-of-type:not([data-testid="stWidgetLabel"]):not(:has(> div)) {{
    background-color: var(--cr-accent) !important;
    border-color: var(--cr-accent) !important;
  }}
  .stApp [data-testid="stCheckbox"] label[data-rac]:not([data-selected="true"]) > div:first-of-type:not([data-testid="stWidgetLabel"]):has(> div) {{
    background-color: {v['toggle_off_bg']} !important;
    border: 1px solid {v['toggle_off_bd']} !important;
  }}
  .stApp [data-testid="stCheckbox"] label[data-rac]:not([data-selected="true"]) > div:first-of-type:not([data-testid="stWidgetLabel"]):has(> div) > div {{
    background-color: {v['toggle_knob']} !important;
  }}
  .stApp [data-testid="stCheckbox"] label[data-rac][data-selected="true"] > div:first-of-type:not([data-testid="stWidgetLabel"]):has(> div) {{
    background-color: var(--cr-accent) !important;
    border: 1px solid var(--cr-accent) !important;
  }}
  .stApp [data-testid="stRadioOption"][data-rac]:not([data-selected="true"]) > div > div:first-child {{
    background-color: var(--cr-surface-2) !important;
    border: 1.5px solid var(--cr-border-strong) !important;
  }}
  .stApp [data-testid="stRadioOption"][data-rac]:not([data-selected="true"]) > div > div:first-child > div {{
    background-color: transparent !important;
  }}
  .stApp [data-testid="stRadioOption"][data-rac][data-selected="true"] > div > div:first-child {{
    background-color: var(--cr-accent) !important;
    border-color: var(--cr-accent) !important;
  }}
  .stApp [data-baseweb="checkbox"] > div:first-child {{
    background-color: {v['toggle_off_bg']} !important;
    border: 1px solid {v['toggle_off_bd']} !important;
  }}
  .stApp [data-baseweb="checkbox"]:has(input:checked) > div:first-child {{
    background-color: var(--cr-accent) !important;
    border-color: var(--cr-accent) !important;
  }}
  /* Inline code tags (e.g., subset_main, experiments/charts/) */
  .stApp code {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-accent) !important;
    border: 1px solid var(--cr-border) !important;
    border-radius: 5px;
    padding: 0.08rem 0.35rem;
  }}
  /* Vega chart hover toolbar & tooltip in dark/light themes */
  .stApp [data-testid="stElementToolbar"],
  .stApp [data-testid="stElementToolbar"] > div {{
    background-color: var(--cr-surface-2) !important;
    border: 1px solid var(--cr-border-strong) !important;
    color: var(--cr-text) !important;
  }}
  .stApp [data-testid="stElementToolbar"] button,
  .stApp [data-testid="stElementToolbar"] svg {{
    color: var(--cr-text-body) !important;
    fill: var(--cr-text-body) !important;
  }}
  #vg-tooltip-element.vg-tooltip {{
    background-color: var(--cr-surface) !important;
    color: var(--cr-text) !important;
    border: 1px solid var(--cr-border-strong) !important;
    box-shadow: var(--cr-shadow) !important;
  }}
  #vg-tooltip-element.vg-tooltip td.key {{
    color: var(--cr-text-muted) !important;
  }}
  #vg-tooltip-element.vg-tooltip td.value {{
    color: var(--cr-text) !important;
  }}
  /* Custom equal-height KPI cards (eliminates Streamlit light delta pill bug) */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.35rem 0 0.7rem 0;
  }}
  .kpi-grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.35rem 0 0.7rem 0;
  }}
  @media (max-width: 900px) {{
    .kpi-grid, .kpi-grid-3 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .kpi-card {{
    background: var(--cr-surface);
    border: 1px solid var(--cr-border);
    border-left: 4px solid var(--cr-accent);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    box-shadow: var(--cr-shadow);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 112px;
  }}
  .kpi-label {{
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--cr-text-muted);
    margin-bottom: 0.35rem;
  }}
  .kpi-value {{
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--cr-text);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }}
  .kpi-sub {{
    margin-top: 0.45rem;
    font-size: 0.76rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    width: fit-content;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    background: {v['ok_bg']};
    color: {v['ok_fg']};
  }}
  .kpi-sub.neutral {{
    background: {v['rank_chip_bg']};
    color: {v['rank_chip_fg']};
  }}
  .kpi-sub.warn {{
    background: {v['warn_bg']};
    color: {v['warn_fg']};
  }}
  [data-baseweb="popover"],
  [data-baseweb="popover"] > div,
  [data-baseweb="menu"],
  ul[role="listbox"] {{
    background-color: var(--cr-surface) !important;
    border-color: var(--cr-border-strong) !important;
  }}
  li[role="option"] {{
    background-color: var(--cr-surface) !important;
    color: var(--cr-text-body) !important;
  }}
  li[role="option"]:hover,
  li[role="option"][aria-selected="true"] {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text) !important;
  }}
  /* Containers, expanders, code blocks, alerts, custom themed tables */
  [data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--cr-surface);
    border-color: var(--cr-border) !important;
  }}
  [data-testid="stExpander"],
  [data-testid="stExpander"] details {{
    background-color: var(--cr-surface) !important;
    border: 1px solid var(--cr-border) !important;
    border-radius: 10px !important;
    overflow: hidden;
  }}
  [data-testid="stExpander"] details > summary,
  [data-testid="stExpander"] summary {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text) !important;
    padding: 0.65rem 0.9rem !important;
  }}
  [data-testid="stExpander"] summary:hover {{
    background-color: var(--cr-surface-2) !important;
  }}
  [data-testid="stExpander"] summary p,
  [data-testid="stExpander"] summary span,
  [data-testid="stExpander"] summary svg {{
    color: var(--cr-text) !important;
    fill: var(--cr-text-muted) !important;
  }}
  [data-testid="stExpanderDetails"] {{
    background-color: var(--cr-surface) !important;
    color: var(--cr-text-body) !important;
    border-top: 1px solid var(--cr-border) !important;
  }}
  [data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text-body) !important;
    border-color: var(--cr-border) !important;
  }}
  .stApp [data-testid="stAlert"],
  .stApp [data-testid="stAlert"] > div,
  .stApp [data-testid="stStatusWidget"] {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text) !important;
    border: 1px solid var(--cr-border-strong) !important;
    border-radius: 10px !important;
  }}
  .stApp [data-testid="stAlert"] p,
  .stApp [data-testid="stAlert"] div {{
    color: var(--cr-text) !important;
  }}
  .stApp [data-testid="stSpinner"] p {{
    color: var(--cr-text-body) !important;
  }}
  .cr-table-wrap {{
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--cr-border);
    border-radius: 10px;
    background: var(--cr-surface);
    margin: 0.35rem 0 0.65rem 0;
  }}
  table.cr-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
    color: var(--cr-text-body);
  }}
  table.cr-table thead th {{
    background: var(--cr-surface-2);
    color: var(--cr-text);
    font-weight: 700;
    text-align: left;
    padding: 0.6rem 0.75rem;
    border-bottom: 1px solid var(--cr-border-strong);
    white-space: nowrap;
  }}
  table.cr-table tbody td {{
    padding: 0.55rem 0.75rem;
    border-bottom: 1px solid var(--cr-border);
    color: var(--cr-text-body);
    vertical-align: top;
  }}
  table.cr-table tbody tr:last-child td {{
    border-bottom: none;
  }}
  table.cr-table tbody tr:hover {{
    background: var(--cr-surface-2);
  }}
  table.cr-table td.num, table.cr-table th.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  [data-testid="stTabs"] button[role="tab"] {{
    color: var(--cr-text-muted) !important;
  }}
  [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: var(--cr-accent) !important;
  }}
  /* Secondary buttons (example chips, Clear, etc.) — matches Streamlit 1.4x/1.5x stBaseButton-* */
  button[data-testid="stBaseButton-secondary"],
  button[data-testid="stBaseButton-secondaryFormSubmit"],
  div.stButton > button:not([data-testid*="primary"]),
  [data-testid="stFormSubmitButton"] > button:not([data-testid*="primary"]) {{
    background-color: var(--cr-surface-2) !important;
    color: var(--cr-text) !important;
    border: 1px solid var(--cr-border-strong) !important;
    border-radius: 10px !important;
    font-weight: 500;
  }}
  button[data-testid="stBaseButton-secondary"] p,
  button[data-testid="stBaseButton-secondaryFormSubmit"] p,
  div.stButton > button:not([data-testid*="primary"]) p,
  [data-testid="stFormSubmitButton"] > button:not([data-testid*="primary"]) p {{
    color: var(--cr-text) !important;
  }}
  button[data-testid="stBaseButton-secondary"]:hover,
  button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
  div.stButton > button:not([data-testid*="primary"]):hover,
  [data-testid="stFormSubmitButton"] > button:not([data-testid*="primary"]):hover {{
    background-color: var(--cr-surface) !important;
    border-color: var(--cr-accent) !important;
    color: var(--cr-accent) !important;
  }}
  button[data-testid="stBaseButton-secondary"]:hover p,
  button[data-testid="stBaseButton-secondaryFormSubmit"]:hover p,
  div.stButton > button:not([data-testid*="primary"]):hover p,
  [data-testid="stFormSubmitButton"] > button:not([data-testid*="primary"]):hover p {{
    color: var(--cr-accent) !important;
  }}
  /* Primary submit button */
  button[data-testid="stBaseButton-primary"],
  button[data-testid="stBaseButton-primaryFormSubmit"] {{
    background-color: var(--cr-accent) !important;
    color: {v['accent_fg']} !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600;
  }}
  button[data-testid="stBaseButton-primary"] p,
  button[data-testid="stBaseButton-primaryFormSubmit"] p {{
    color: {v['accent_fg']} !important;
  }}
  [data-testid="stMetric"] {{
    background: var(--cr-surface) !important;
    border: 1px solid var(--cr-border) !important;
    border-left: 4px solid var(--cr-accent) !important;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: var(--cr-shadow);
  }}
  [data-testid="stMetricValue"] {{ color: var(--cr-text) !important; }}
  [data-testid="stMetricLabel"] p {{ color: var(--cr-text-muted) !important; }}

  /* Compact editorial header */
  .top-header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.25rem 0 0.9rem 0;
    margin-bottom: 0.65rem;
    border-bottom: 1px solid var(--cr-border);
  }}
  .brand-title {{
    font-size: 1.7rem;
    font-weight: 800;
    color: var(--cr-text);
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.2;
  }}
  .brand-sub {{
    font-size: 0.88rem;
    color: var(--cr-text-muted);
    margin: 0.2rem 0 0 0;
  }}
  .header-chips {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
  }}
  .chip {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    border-radius: 999px;
    padding: 0.22rem 0.72rem;
    font-size: 0.78rem;
    font-weight: 600;
    background: var(--cr-surface);
    color: var(--cr-text-body);
    border: 1px solid var(--cr-border);
  }}
  .chip-teal {{ background: {v['chip_teal_bg']}; color: {v['chip_teal_fg']}; border-color: {v['chip_teal_bd']}; }}
  .chip-ok {{ background: {v['ok_bg']}; color: {v['ok_fg']}; border-color: {v['ok_bd']}; }}
  .chip-warn {{ background: {v['warn_bg']}; color: {v['warn_fg']}; border-color: {v['warn_bd']}; }}
  .chip-err {{ background: {v['err_bg']}; color: {v['err_fg']}; border-color: {v['err_bd']}; }}
  .dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
  .dot-ok {{ background: #10B981; }}
  .dot-warn {{ background: #F59E0B; }}
  .dot-err {{ background: #F43F5E; }}

  /* Run context ribbon */
  .run-ribbon {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem 1rem;
    background: var(--cr-surface);
    border: 1px solid var(--cr-border);
    border-radius: 12px;
    padding: 0.65rem 1rem;
    margin: 0.65rem 0 0.9rem 0;
  }}
  .run-claim {{ font-size: 0.96rem; font-weight: 700; color: var(--cr-text); }}
  .run-meta {{ font-size: 0.78rem; color: var(--cr-text-subtle); }}

  /* Answer card & inline citation pills */
  .answer-card {{
    background: var(--cr-surface);
    border: 1px solid var(--cr-border);
    border-left: 4px solid var(--cr-accent);
    border-radius: 12px;
    padding: 1.15rem 1.3rem;
    box-shadow: var(--cr-shadow);
    font-size: 0.97rem;
    line-height: 1.75;
    color: var(--cr-text-body);
    margin-bottom: 0.65rem;
  }}
  .answer-label {{
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--cr-accent);
    margin-bottom: 0.5rem;
  }}
  .compare-answer {{
    font-size: 0.9rem;
    line-height: 1.68;
    color: var(--cr-text-body);
  }}
  .cite-pill {{
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78em;
    font-weight: 600;
    padding: 0.05rem 0.42rem;
    border-radius: 6px;
    margin: 0 0.08rem;
  }}
  .cite-pill.valid {{ background: {v['ok_bg']}; color: {v['ok_fg']}; border: 1px solid {v['ok_bd']}; }}
  .cite-pill.invalid {{ background: {v['err_bg']}; color: {v['err_fg']}; border: 1px solid {v['err_bd']}; }}

  /* Badges & source cards */
  .cite-bar {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem; margin: 0.35rem 0 0.4rem 0; }}
  .badge {{ display: inline-flex; align-items: center; border-radius: 999px; padding: 0.14rem 0.55rem; font-size: 0.75rem; font-weight: 600; }}
  .badge.cited {{ background: {v['ok_bg']}; color: {v['ok_fg']}; }}
  .badge.truncated {{ background: {v['warn_bg']}; color: {v['warn_fg']}; }}
  .badge.invalid {{ background: {v['err_bg']}; color: {v['err_fg']}; }}
  .badge.nli {{ background: {v['rank_chip_bg']}; color: {v['rank_chip_fg']}; }}
  .badge.rank-chip {{ background: {v['rank_chip_bg']}; color: {v['rank_chip_fg']}; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 500; }}

  .src-header {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; margin-bottom: 0.35rem; }}
  .rank-circle {{ display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px; border-radius: 50%; background: var(--cr-accent); color: {v['accent_fg']}; font-size: 0.75rem; font-weight: 700; flex-shrink: 0; }}
  .rank-circle.muted {{ background: #64748B; color: #FFFFFF; }}
  .src-title {{ font-size: 0.94rem; font-weight: 700; color: var(--cr-text); }}
  .src-meta {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem; font-size: 0.76rem; color: var(--cr-text-subtle); margin-bottom: 0.45rem; }}
  .src-preview {{ font-size: 0.86rem; color: var(--cr-text-body); line-height: 1.55; margin-bottom: 0.35rem; }}

  .method-head {{ display: flex; align-items: center; justify-content: space-between; padding: 0.55rem 0.85rem; border-radius: 10px 10px 0 0; background: var(--cr-surface); border: 1px solid var(--cr-border); border-bottom: none; border-top: 4px solid #64748B; font-weight: 700; color: var(--cr-text); font-size: 0.92rem; }}
  .method-tag {{ font-size: 0.74rem; font-weight: 500; color: var(--cr-text-subtle); }}

  .stance-head {{ font-size: 0.86rem; font-weight: 700; padding: 0.4rem 0.65rem; border-radius: 8px; margin-bottom: 0.5rem; }}
  .stance-supports {{ background: {v['stance_sup_bg']}; color: {v['stance_sup_fg']}; border-left: 3px solid #10B981; }}
  .stance-refutes {{ background: {v['stance_ref_bg']}; color: {v['stance_ref_fg']}; border-left: 3px solid #F43F5E; }}
  .stance-nei {{ background: {v['stance_nei_bg']}; color: {v['stance_nei_fg']}; border-left: 3px solid #64748B; }}

  .sb-section {{ font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--cr-text-subtle); margin: 0.8rem 0 0.35rem 0; }}
  .sb-status {{ border-radius: 10px; padding: 0.65rem 0.8rem; font-size: 0.82rem; line-height: 1.45; border: 1px solid var(--cr-border); background: var(--cr-surface); color: var(--cr-text-body); }}
  .empty-hero {{ text-align: center; padding: 2.2rem 1rem; color: var(--cr-text-muted); background: var(--cr-surface); border: 1px dashed var(--cr-border-strong); border-radius: 14px; margin-top: 0.8rem; }}
  .empty-hero-title {{ font-size: 1.05rem; font-weight: 700; color: var(--cr-text); margin-bottom: 0.35rem; }}
</style>
"""


@st.cache_resource(show_spinner=False)
def get_service(subset):
    from threading import RLock
    return ClimateRagAppService(subset), RLock()


def weighted_available():
    try:
        from src.retrieval import RrfRetriever
        data = json.loads((ROOT / "experiments" / "rrf_dev_tuning.json").read_text(encoding="utf-8"))
        return bool(data.get("best_weighted", {}).get("weights")) and "weights" in inspect.signature(RrfRetriever).parameters
    except (OSError, ValueError, TypeError):
        return False


def render_table(rows: list[dict]):
    """Render a theme-aware HTML table (avoids white Glide Data Grid canvas in Dark Mode)."""
    if not rows:
        st.caption("（無資料）")
        return
    cols = list(rows[0].keys())
    def _is_num(val):
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return True
        if isinstance(val, str):
            s = val.strip().replace(",", "").replace("%", "").replace(" ms", "").replace(" MiB", "")
            try:
                float(s)
                return True
            except ValueError:
                return False
        return False
    num_cols = {c for c in cols if all(_is_num(r.get(c)) for r in rows if r.get(c) not in (None, "", "—"))}
    head = "".join(f'<th class="{"num" if c in num_cols else ""}">{html.escape(str(c))}</th>' for c in cols)
    body_rows = []
    for r in rows:
        tds = "".join(
            f'<td class="{"num" if c in num_cols else ""}">{html.escape("" if r.get(c) is None else str(r.get(c)))}</td>'
            for c in cols
        )
        body_rows.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<div class="cr-table-wrap"><table class="cr-table"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def show_status(result):
    if result["status"] == "no_results":
        st.warning("沒有檢索到可用證據，請嘗試其他英文主張或方法。")
    elif result["status"] == "model_error":
        st.error(f"Ollama 生成失敗：{result['error_message']}")
    elif result["status"] == "retrieval_only":
        st.info("僅執行檢索，未呼叫 LLM。" if result["mode"] != "no_rag" else "未呼叫 LLM；no_rag 不執行檢索。")


def show_citations(result, compact=False):
    citation = result.get("citation_check")
    pills = []
    if citation is not None:
        valid = citation.get("valid_cited_ids", [])
        invalid = citation.get("invalid_cited_ids", [])
        pills.append(f'<span class="badge cited">有效引用 {len(valid)}</span>')
        if invalid:
            pills.append(f'<span class="badge invalid">無效引用 {len(invalid)}</span>')
    pills.append(f'<span class="badge rank-chip">檢索 {result["retrieval_latency_ms"]:.0f} ms</span>')
    if result["generation_latency_ms"] > 0:
        pills.append(f'<span class="badge rank-chip">生成 {result["generation_latency_ms"] / 1000:.1f} s</span>')
    st.markdown(f'<div class="cite-bar">{"".join(pills)}</div>', unsafe_allow_html=True)

    if citation is not None:
        valid = citation.get("valid_cited_ids", [])
        invalid = citation.get("invalid_cited_ids", [])
        if valid and not compact:
            valid_html = " ".join(f'<span class="cite-pill valid">[{html.escape(v)}]</span>' for v in valid)
            st.markdown(
                f'<div style="font-size:0.82rem;color:var(--cr-text-muted);margin-bottom:0.25rem;">引用來源：{valid_html}</div>',
                unsafe_allow_html=True,
            )
        if invalid:
            st.warning("未在上下文之無效 ID 警告：" + ", ".join(invalid))
        if not compact:
            st.caption("自動檢查免責聲明：僅驗證引用 ID 存在於本次上下文，不代表內容必然支持論點。")


def show_evidence_list(result, compare=False):
    cards = result.get("evidence_cards") or []
    if not cards:
        if result["mode"] == "no_rag":
            st.caption("No-RAG 模式不執行文件檢索。")
        return
    st.markdown(f"**📚 排名證據來源（共 {len(cards)} 篇）**")
    st.caption(SCORE_NOTES["comparison"])
    for card in cards:
        cited = bool(card.get("is_cited"))
        title = html.escape(str(card.get("title") or card["doc_id"]))
        doc_id_esc = html.escape(str(card["doc_id"]))
        badges = ""
        if cited:
            badges += '<span class="badge cited">已引用</span>'
        if card.get("was_truncated"):
            badges += f'<span class="badge truncated">已截斷 {card["provided_chars"]}/{card["original_chars"]} 字</span>'
        comp_html = ""
        if card.get("component_ranks"):
            chips = " ".join(
                f'<span class="badge rank-chip">{html.escape(str(k).upper())} #{v}</span>'
                for k, v in card["component_ranks"].items()
            )
            comp_html = f'<div class="cite-bar">{chips}</div>'
        circle_cls = "" if cited else "muted"
        preview = html.escape(make_text_preview(card["provided_text"], max_chars=210))
        with st.container(border=True):
            st.markdown(
                f'<div class="src-header">'
                f'<span class="rank-circle {circle_cls}">{card["rank"]}</span>'
                f'<span class="src-title">{title}</span>{badges}'
                f'</div>'
                f'<div class="src-meta">'
                f'<span class="badge rank-chip">{doc_id_esc}</span>'
                f'<span>{html.escape(card["method"].upper())} 分數 {card["score"]:.4f}</span>'
                f'</div>'
                f'{comp_html}'
                f'<div class="src-preview">{preview}</div>',
                unsafe_allow_html=True,
            )
            with st.expander(f"展開實際送入模型的完整原文（{card['provided_chars']} 字元）", expanded=cited and not compare):
                st.write(card["provided_text"])


def show_stance_panel(result):
    if "stance_groups" not in result:
        return
    groups = result["stance_groups"]
    st.markdown("**🧭 證據立場分組（NLI 模型自動判斷）**")
    st.caption(next(iter(groups.values()))["disclaimer"])
    style_map = {
        "likely_supports": "stance-supports",
        "likely_refutes": "stance-refutes",
        "not_enough_info": "stance-nei",
    }
    for col, (key, group) in zip(st.columns(3), groups.items()):
        with col:
            cls = style_map.get(key, "stance-nei")
            count = len(group["items"])
            st.markdown(f'<div class="stance-head {cls}">{group["label_zh"]}（{count}）</div>', unsafe_allow_html=True)
            if not group["items"]:
                st.caption("目前未找到")
            for item in group["items"]:
                with st.container(border=True):
                    trunc_badge = ' <span class="badge nli">NLI 已截斷</span>' if item.get("was_truncated") else ""
                    st.markdown(
                        f'**#{item["rank"]} · {html.escape(str(item["doc_id"]))}**{trunc_badge}',
                        unsafe_allow_html=True,
                    )
                    if item.get("is_model_prediction", True):
                        st.progress(min(max(float(item["confidence"]), 0.0), 1.0), text=f"信心度 {item['confidence']:.0%}")
                    st.caption(item["reason"])
                    with st.expander("展開原文"):
                        st.write(item["text"])


def show_prompt_expander(result):
    with st.expander("檢視實際送入模型的 Prompt"):
        if result["status"] == "retrieval_only":
            st.caption("預覽模式：此 Prompt 尚未送出至模型。")
        st.code(result.get("prompt") or "（無）", language=None)


def show_single_result(result):
    label, color, desc = METHOD_META.get(result["mode"], (result["mode"].upper(), "#14B8A6", ""))
    has_sources = bool(result.get("evidence_cards"))
    if has_sources:
        left, right = st.columns([1.35, 1.0], gap="large")
    else:
        left, right = st.container(), None

    with left:
        show_status(result)
        if result.get("answer"):
            rendered = highlight_inline_citations(result["answer"], result.get("citation_check"))
            st.markdown(
                f'<div class="answer-card" style="border-left-color:{color}">'
                f'<div class="answer-label" style="color:{color}">{html.escape(label)} · {html.escape(desc)} · 生成回答</div>'
                f'<div>{rendered}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        show_citations(result, compact=False)
        show_stance_panel(result)
        show_prompt_expander(result)

    if right is not None:
        with right:
            show_evidence_list(result, compare=False)


def show_comparison(output, run_llm):
    rows, overlap = build_comparison_overview_rows(output)
    with st.expander(f"📊 {len(output)} 方法檢索總覽與重複文件統計", expanded=True):
        render_table(rows)
        if overlap:
            chips = " ".join(
                f'<span class="badge cited">{html.escape(doc_id)}（{" / ".join(methods)}）</span>'
                for doc_id, methods in overlap.items()
            )
            st.markdown(
                f'<div class="cite-bar"><span style="font-size:0.8rem;color:var(--cr-text-muted);font-weight:600;">跨方法共同命中：</span>{chips}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("跨方法共同命中：無")

    if run_llm:
        st.markdown("#### 💬 多方法並排回答對照")
        cols = st.columns(len(output), gap="medium")
        for col, (method, result) in zip(cols, output.items()):
            label, color, desc = METHOD_META.get(method, (method.upper(), "#64748B", ""))
            with col:
                st.markdown(
                    f'<div class="method-head" style="border-top-color:{color}">'
                    f'<span>{html.escape(label)}</span>'
                    f'<span class="method-tag">{html.escape(desc)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                with st.container(height=320, border=True):
                    show_status(result)
                    if result.get("answer"):
                        rendered = highlight_inline_citations(result["answer"], result.get("citation_check"))
                        st.markdown(f'<div class="compare-answer">{rendered}</div>', unsafe_allow_html=True)
                show_citations(result, compact=True)

    st.markdown("#### 🔍 各方法證據來源與詳細資訊")
    tabs = st.tabs([METHOD_META.get(m, (m.upper(), "", ""))[0] for m in output])
    for tab, result in zip(tabs, output.values()):
        with tab:
            if not run_llm:
                show_status(result)
                show_citations(result, compact=False)
            show_evidence_list(result, compare=True)
            show_stance_panel(result)
            show_prompt_expander(result)


def render_kpi_cards(items: list[tuple[str, str, str, str]], grid_cls: str = "kpi-grid"):
    """Render equal-height theme-aware KPI cards (zero white delta-pill bugs)."""
    cards = []
    for label, value, sub, sub_cls in items:
        sub_html = f'<div class="kpi-sub {sub_cls}">{html.escape(sub)}</div>' if sub else '<div class="kpi-sub neutral">—</div>'
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="{grid_cls}">{"".join(cards)}</div>', unsafe_allow_html=True)


def show_benchmark(dark_mode: bool = False):
    try:
        tables = format_benchmark_display_tables(ROOT / "experiments")
        raw = tables["raw"]
        summary = raw["summary"]
        quality = summary["quality"]
        best = max(quality, key=lambda m: quality[m]["metrics"]["ndcg@10"])
        ndcg = quality[best]["metrics"]["ndcg@10"]
        baseline = quality["tfidf"]["metrics"]["ndcg@10"]
        recall = max(v["metrics"]["recall@10"] for v in quality.values())
        pilot = raw["rag_summary"]["modes"]
        best_name = METHOD_META.get(best, (best.upper(), "", ""))[0]
        delta_txt = f"{best_name} · {(ndcg / baseline - 1) * 100:+.1f}% vs TF-IDF" if baseline else best_name
        render_kpi_cards([
            ("最佳 nDCG@10", f"{ndcg:.4f}", delta_txt, ""),
            ("最佳 Recall@10", f"{recall:.4f}", f"{best_name} 召回率", ""),
            ("保留測試集規模", f"{quality[best]['num_evaluated_queries']:,} 題", "50,000 篇子集語料", "neutral"),
            ("RAG Pilot 引用有效性", f"{min(v['all_citations_in_context_rate'] for v in pilot.values()):.0%}", f"無效 ID：{sum(v['invalid_citation_count'] for v in pilot.values())} 筆", ""),
        ])
        st.caption("註：數據來自 50,000 篇 `subset_main` 與 1,075 題保留測試集；高解析 2× PNG 圖檔已同步匯出至 `experiments/charts/`。")

        tabs = st.tabs(["核心檢索與延遲", "Top-K 與 Reranker", "立場分析與粒度對齊", "查詢類型與勝負案例", "RAG 實測試跑"])
        with tabs[0]:
            c1, c2 = st.columns([1.1, 1.0], gap="large")
            with c1:
                st.altair_chart(build_retrieval_quality_chart(summary, dark=dark_mode), theme=None, width="stretch")
            with c2:
                st.altair_chart(build_latency_tradeoff_chart(summary, dark=dark_mode), theme=None, width="stretch")
            with st.expander("檢視格式化數據明細表"):
                render_table(tables["core"])
        with tabs[1]:
            st.altair_chart(build_topk_tradeoff_chart(raw["topk"], dark=dark_mode), theme=None, width="stretch")
            st.caption("K=5 與 K=10 的取捨：隨 K 增加召回率上升，但 K=10 時上下文丟檔率急升（Dense 達 97.5%）。")
            st.altair_chart(build_reranker_comparison_chart(raw["reranker"], dark=dark_mode), theme=None, width="stretch")
            with st.expander("檢視格式化數據明細表"):
                render_table(tables["topk_reranker"])
        with tabs[2]:
            alignment = raw["alignment_report"]
            render_kpi_cards([
                ("頁面層級對齊率", f"{alignment['page_match_rate']:.0%}", f"{alignment['page_matched_count']:,} / {alignment['total_evidence_items']:,} 筆", ""),
                ("摘要逐字句子對齊率", f"{alignment['sentence_match_rate']:.2%}", f"僅 {alignment['sentence_in_doc_matched_count']} 筆（摘要 vs 全文落差）", "warn"),
                ("原句層級 NLI Macro-F1", f"{raw['stance_metrics']['sentence_level_gold_eval']['macro_f1']:.4f}", "n = 300 句原句評測", "neutral"),
            ], grid_cls="kpi-grid-3")
            st.altair_chart(build_stance_confusion_heatmap(raw["stance_metrics"], dark=dark_mode), theme=None, width="stretch")
            st.caption("原始 Climate-FEVER 證據句取自維基全文，而 MTEB 語料以摘要為主，因此兩者分開呈報。")
            with st.expander("檢視格式化數據明細表"):
                render_table(tables["stance_alignment"])
        with tabs[3]:
            dimensions = {"長度（短 / 中 / 長）": "length_bucket", "是否複合句": "is_compound", "是否含數值": "has_numeric", "詞彙重疊率": "lexical_overlap_bucket"}
            dimension = st.selectbox("選擇查詢類型維度", list(dimensions))
            st.altair_chart(build_query_type_chart(raw["query_type"], dimensions[dimension], dark=dark_mode), theme=None, width="stretch")
            st.caption("表面規則僅供誤差分析；低詞彙重疊組僅 20 題，估計具波動性。")
            st.markdown("##### 代表性勝負案例")
            case_cols = st.columns(2, gap="medium")
            for idx, (category, cases) in enumerate(raw["cases"].items()):
                with case_cols[idx % 2]:
                    with st.expander(f"案例類別：{category}（{len(cases)} 筆）"):
                        for case in cases[:2]:
                            st.markdown(f"**{case.get('text', '')}**")
                            st.caption(" · ".join(f"{m}: nDCG@10 {v['metrics'].get('ndcg@10', 0):.3f}" for m, v in case.get("methods", {}).items()))
            with st.expander("檢視格式化數據明細表"):
                render_table(tables["query_types"])
        with tabs[4]:
            st.altair_chart(build_rag_pilot_chart(raw["rag_summary"], dark=dark_mode), theme=None, width="stretch")
            st.caption("每模式 6 題保留測試集真機實測（24 次 Ollama 呼叫）；四組無效引用 ID 皆為 0。")
            with st.expander("檢視格式化數據明細表"):
                render_table(tables["rag_pilot"])
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"無法載入基準實驗結果：{exc}")


def main():
    st.set_page_config(page_title="Climate-RAG · 氣候主張證據檢索與 RAG", page_icon="🌍", layout="wide")
    has_weighted = weighted_available()

    with st.sidebar:
        st.markdown("### ⚙️ 系統控制面板")
        dark_mode = st.toggle("🌙 深色模式", value=False, key="dark_mode")

        st.markdown('<div class="sb-section">檢索設定</div>', unsafe_allow_html=True)
        subset = st.selectbox("資料子集", ["subset_main", "smoke"])
        view = st.radio("檢視模式", ["單一方法", "三方法比較模式"])
        method_options = (["weighted_rrf"] if has_weighted else []) + ["rrf", "dense", "tfidf", "no_rag"]
        method = st.selectbox("檢索方法", method_options, disabled=view != "單一方法")
        irrelevant = view == "單一方法" and method == "no_rag"
        top_k = st.slider("檢索文件數 Top-K", 1, 10, 5, disabled=irrelevant)

        st.markdown('<div class="sb-section">進階模組</div>', unsafe_allow_html=True)
        enable_reranker = st.checkbox("啟用 CrossEncoder Reranker（前 50 重排）", value=False, disabled=irrelevant)
        enable_stance = st.checkbox("啟用 NLI 證據立場分組", value=False, disabled=irrelevant)
        if irrelevant:
            enable_reranker = False
            enable_stance = False
        run_llm = st.toggle("啟用本機 Ollama 生成回答", value=True)

        st.markdown('<div class="sb-section">本機服務狀態</div>', unsafe_allow_html=True)
        cfg = load_config(ROOT / "config" / f"{subset}.yaml").get("rag", {})
        model_name = cfg.get("model", "llama3.1:8b")
        client = OllamaClient(cfg.get("ollama_url", "http://localhost:11434/api/generate"), model_name)
        health = client.check_health()
        if not health["reachable"]:
            status_chip = '<span class="chip chip-err"><span class="dot dot-err"></span>Ollama 未連線</span>'
            st.markdown(f'<div class="sb-status"><strong style="color:#F43F5E;">● Ollama 未連線</strong><br><span style="color:var(--cr-text-subtle);">{html.escape(str(health["error"]))}</span></div>', unsafe_allow_html=True)
        elif not health["model_available"]:
            status_chip = '<span class="chip chip-warn"><span class="dot dot-warn"></span>缺少 llama3.1:8b</span>'
            st.markdown(f'<div class="sb-status"><strong style="color:#F59E0B;">● 缺少模型 {html.escape(model_name)}</strong><br>請執行 <code>ollama pull {html.escape(model_name)}</code></div>', unsafe_allow_html=True)
        else:
            status_chip = f'<span class="chip chip-ok"><span class="dot dot-ok"></span>Ollama · {html.escape(model_name)} 就緒</span>'
            st.markdown(f'<div class="sb-status"><strong style="color:#10B981;">● 本機推論就緒</strong><br><span style="color:var(--cr-text-subtle);">模型：{html.escape(model_name)}（離線可用）</span></div>', unsafe_allow_html=True)

    st.markdown(build_theme_css(dark_mode), unsafe_allow_html=True)

    # Compact editorial header bar (clears sticky stHeader with zero clipping)
    corpus_label = "50,000 篇語料" if subset == "subset_main" else "2,000 篇測試語料"
    st.markdown(
        f'<div class="top-header">'
        f'<div><div class="brand-title">Climate-RAG</div>'
        f'<div class="brand-sub">英文氣候主張證據檢索與本機 RAG 驗證平台</div></div>'
        f'<div class="header-chips">'
        f'<span class="chip chip-teal">{corpus_label}</span>'
        f'<span class="chip">僅支援英文主張查詢</span>'
        f'{status_chip}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    live, benchmark = st.tabs(["🔎 即時檢索與 RAG 展示", "📊 數據視覺化與基準實驗總覽"])
    with live:
        current_settings = build_settings_signature(subset, view, method, top_k, run_llm, enable_reranker, enable_stance)
        if st.session_state.get("last_output") is not None and is_result_stale(
            st.session_state.get("last_settings"), current_settings
        ):
            st.session_state.pop("last_output", None)
            st.session_state.pop("last_settings", None)
            st.info("側邊欄設定已變更，舊結果已清除；請點擊「執行檢索」以套用目前設定。")

        if "_pending_query" in st.session_state:
            st.session_state["query"] = st.session_state.pop("_pending_query")

        # Unified single-row search bar
        with st.form("query_form"):
            c_in, c_go, c_clr = st.columns([7.5, 1.5, 1.0], vertical_alignment="bottom")
            with c_in:
                query = st.text_input(
                    "英文氣候主張",
                    key="query",
                    placeholder="輸入英文氣候主張，例如：Human activity is causing global warming.",
                    label_visibility="collapsed",
                )
            with c_go:
                submitted = st.form_submit_button("🔍 執行檢索", type="primary", width="stretch")
            with c_clr:
                cleared = st.form_submit_button("清除", width="stretch")

        # Compact 1-row quick example chips
        ex_cols = st.columns(len(EXAMPLE_CLAIMS), gap="small")
        for col, (label, example) in zip(ex_cols, EXAMPLE_CLAIMS):
            if col.button(label, help=example, width="stretch"):
                st.session_state["_pending_query"] = example
                st.rerun()

        if cleared:
            st.session_state["_pending_query"] = ""
            st.session_state.pop("last_output", None)
            st.session_state.pop("last_settings", None)
            st.rerun()

        if query and is_likely_non_english(query):
            st.warning("偵測到中文或非 ASCII 字元；Climate-FEVER 資料集為英文，請改用英文主張以獲得可靠檢索結果。")

        if submitted:
            if not query.strip():
                st.warning("請輸入英文氣候主張。")
            else:
                try:
                    with st.spinner("檢索證據與生成回答中…"):
                        service, lock = get_service(subset)
                        modes = (
                            (["tfidf", "dense", "rrf"] + (["weighted_rrf"] if "weighted_rrf" in service.retrievers else []))
                            if view == "三方法比較模式"
                            else [method]
                        )
                        with lock:
                            output = service.run_comparison(query, modes, top_k, run_llm, enable_reranker, enable_stance)
                        st.session_state["last_output"] = output
                        st.session_state["last_settings"] = current_settings
                        st.session_state["last_query"] = query
                except Exception as exc:
                    st.session_state.pop("last_output", None)
                    st.session_state.pop("last_settings", None)
                    st.error(f"無法載入或執行檢索：{exc}")

        output = st.session_state.get("last_output")
        if output is not None:
            saved_query = html.escape(str(st.session_state.get("last_query", "")))
            summary_str = format_settings_summary(st.session_state["last_settings"])
            if view == "三方法比較模式" and "weighted_rrf" in output:
                summary_str = summary_str.replace("三方法比較 (TF-IDF / Dense / RRF)", "4 方法比較 (TF-IDF / Dense / RRF / Weighted RRF)")
            summary_str = html.escape(summary_str)
            st.markdown(
                f'<div class="run-ribbon">'
                f'<div class="run-claim">“{saved_query}”</div>'
                f'<div class="run-meta">{summary_str}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if view == "三方法比較模式":
                show_comparison(output, run_llm)
            else:
                show_single_result(next(iter(output.values())))
        else:
            st.markdown(
                '<div class="empty-hero">'
                '<div class="empty-hero-title">輸入英文氣候主張，或點擊上方範例按鈕開始</div>'
                '<div style="font-size:0.86rem;">左側面板可切換深色／淺色主題、單一方法（預設 <b>Weighted RRF</b>）與多方法比較、調整 Top-K、開啟 Reranker 與 NLI 立場分析</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with benchmark:
        show_benchmark(dark_mode=dark_mode)


if __name__ == "__main__":
    main()
