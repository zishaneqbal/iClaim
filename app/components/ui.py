"""Shared Streamlit helpers: path setup, cached model loading, modern automotive UI styling with SVG vector icons and advanced gradients."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "app"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.config import load_config
from src.predict import load_trained_model, model_available

CFG = load_config()

SVG_ICONS = {
    "car": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/><circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/></svg>',
    "camera": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/></svg>',
    "dashboard": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M7 16v-4"/><path d="M12 16v-8"/><path d="M17 16v-2"/></svg>',
    "chart": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><line x1="18" x2="18" y1="20" y2="10"/><line x1="12" x2="12" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="14"/></svg>',
    "brain": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-2.04"/><path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-2.04"/></svg>',
    "microscope": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M6 18h8"/><path d="M3 22h18"/><path d="m14 22 3-3-3-3"/><path d="M9 14h2"/><path d="M9 12a2 2 0 0 1-2-2V6h6v4a2 2 0 0 1-2 2Z"/><path d="m12 6 4-4 3 3-4 4"/></svg>',
    "shield_check": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/></svg>',
    "scales": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/></svg>',
    "tag": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M12 2H2v10l9.29 9.29c.94.94 2.48.94 3.42 0l6.58-6.58c.94-.94.94-2.48 0-3.42L12 2Z"/><circle cx="7" cy="7" r="1.5" fill="{c}"/></svg>',
    "cpu": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "activity": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "alert": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>',
    "currency": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M6 3h12"/><path d="M6 8h12"/><path d="m6 13 8.5 8"/><path d="M6 13h3a4 4 0 0 0 0-8"/></svg>',
    "search": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
    "target": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "zap": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/></svg>',
    "hammer": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="m15 12-8.5 8.5c-.83.83-2.17.83-3 0a2.12 2.12 0 0 1 0-3L12 9"/><path d="M17.64 15 22 10.64"/><path d="m20.91 3.26-6.36 6.36"/><path d="m9.64 6 4.25-4.24c.78-.78 2.05-.78 2.83 0l3.53 3.53c.78.78.78 2.05 0 2.83L16 12.36"/></svg>',
    "spark": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>',
    "glass": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><polygon points="6 2 18 2 18 6 6 6 6 2"/><path d="M14 18v3a1 1 0 0 1-1 1h-2a1 1 0 0 1-1-1v-3"/><path d="M6 6c0 4 3 7 6 7s6-3 6-7"/><path d="m10 6 2 4-2 2"/></svg>',
    "flame": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>',
    "clipboard": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><rect width="8" height="4" x="8" y="2" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/></svg>',
    "download": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/></svg>',
    "filter": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>',
    "home": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
    "check": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><polyline points="20 6 9 17 4 12"/></svg>',
    "layers": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="{cls}"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
}


def svg_icon(name: str, size: int = 18, color: str = "currentColor", class_name: str = "") -> str:
    """Return crisp inline SVG markup for a given icon name."""
    template = SVG_ICONS.get(name, SVG_ICONS["activity"])
    return template.format(s=size, c=color, cls=class_name)


def _theme_token_blocks() -> tuple[str, str]:
    """Return CSS variable blocks for dark and light optical glass themes."""
    dark_vars = """
          --lg-blur-1: blur(24px) saturate(160%);
          --lg-blur-2: blur(28px) saturate(180%) contrast(105%);
          --lg-blur-3: blur(32px) saturate(180%) contrast(105%);
          --lg-ease: cubic-bezier(0.16, 1, 0.3, 1);

          --app-bg: #080A12;
          --secondary-bg: #10131D;
          --sidebar-bg: rgba(11, 14, 23, 0.90);
          --app-text: #F5F6FA;
          --silver-text: #C6CBD6;
          --app-muted: #949BAA;
          --muted: #949BAA;
          --panel: rgba(16, 19, 29, 0.88);
          --app-line: rgba(255, 255, 255, 0.13);
          --line: rgba(255, 255, 255, 0.13);
          --grid-line: rgba(255, 255, 255, 0.025);
          --grid-major: rgba(212, 148, 58, 0.045);

          --glass-bg: linear-gradient(175deg, rgba(255, 255, 255, 0.068) 0%, rgba(255, 255, 255, 0.015) 25%, rgba(23, 26, 37, 0.74) 55%, rgba(12, 15, 23, 0.90) 100%);
          --glass-card: linear-gradient(175deg, rgba(255, 255, 255, 0.065) 0%, rgba(255, 255, 255, 0.015) 25%, rgba(23, 26, 37, 0.72) 55%, rgba(12, 15, 23, 0.88) 100%);
          --glass-card-hover: linear-gradient(175deg, rgba(255, 255, 255, 0.095) 0%, rgba(255, 255, 255, 0.025) 25%, rgba(34, 38, 51, 0.78) 55%, rgba(18, 22, 33, 0.92) 100%);
          --glass-pill-bg: linear-gradient(175deg, rgba(255, 255, 255, 0.09) 0%, rgba(255, 255, 255, 0.02) 28%, rgba(16, 19, 29, 0.88) 60%, rgba(10, 12, 20, 0.95) 100%);
          --glass-dropdown-bg: linear-gradient(170deg, rgba(255, 255, 255, 0.10) 0%, rgba(255, 255, 255, 0.02) 25%, rgba(16, 19, 29, 0.95) 60%, rgba(10, 12, 20, 0.98) 100%);
          --glass-nested-bg: linear-gradient(165deg, rgba(255, 255, 255, 0.065) 0%, rgba(255, 255, 255, 0.018) 35%, rgba(23, 26, 37, 0.55) 100%);
          --glass-nested-hover: linear-gradient(165deg, rgba(255, 255, 255, 0.09) 0%, rgba(255, 255, 255, 0.025) 35%, rgba(34, 38, 51, 0.65) 100%);

          --glass-border: rgba(255, 255, 255, 0.13);
          --glass-border-top: rgba(255, 255, 255, 0.34);
          --glass-border-bottom: rgba(255, 255, 255, 0.06);
          --glass-border-hover: rgba(212, 148, 58, 0.55);
          --glass-border-top-hover: rgba(255, 255, 255, 0.52);

          --glass-shadow:
            0 4px 14px -2px rgba(0, 0, 0, 0.45),
            0 20px 48px -10px rgba(0, 0, 0, 0.78),
            inset 0 1px 1px 0 rgba(255, 255, 255, 0.32),
            inset 1px 0 1px 0 rgba(255, 255, 255, 0.08),
            inset 0 -1px 1.5px 0 rgba(0, 0, 0, 0.55);
          --hover-shadow:
            0 12px 30px -4px rgba(0, 0, 0, 0.62),
            0 26px 60px -12px rgba(0, 0, 0, 0.85),
            inset 0 1.5px 1px 0 rgba(255, 255, 255, 0.48),
            inset 1px 0 1px 0 rgba(255, 255, 255, 0.12),
            inset 0 -1px 2px 0 rgba(0, 0, 0, 0.65);
          --active-shadow:
            0 2px 8px -1px rgba(0, 0, 0, 0.55),
            inset 0 2px 4px 0 rgba(0, 0, 0, 0.55),
            inset 0 -1px 0 0 rgba(255, 255, 255, 0.12);

          --input-bg: rgba(16, 19, 29, 0.78);
          --input-border: rgba(255, 255, 255, 0.12);
          --input-border-top: rgba(255, 255, 255, 0.08);
          --input-border-bottom: rgba(255, 255, 255, 0.22);
          --input-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.5), inset 0 -1px 0 0 rgba(255, 255, 255, 0.12);
          --input-focus-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.4), 0 0 0 1.5px rgba(212, 148, 58, 0.45), inset 0 -1px 0 0 rgba(255, 255, 255, 0.24);

          --accent-cyan: #D4943A;
          --accent-blue: #E5B567;
          --cyan: #D4943A;
          --blue: #10B981;
          --text-color: #F5F6FA;
          --bg: #080A12;

          --btn-primary-bg: linear-gradient(180deg, #D4943A 0%, #B57622 100%);
          --btn-primary-hover: linear-gradient(180deg, #E2A34B 0%, #C4822A 100%);
          --btn-primary-text: #080A12;
          --btn-sec-bg: linear-gradient(180deg, rgba(255, 255, 255, 0.11) 0%, rgba(255, 255, 255, 0.035) 45%, rgba(255, 255, 255, 0.015) 100%);
          --btn-sec-hover: linear-gradient(180deg, rgba(255, 255, 255, 0.17) 0%, rgba(255, 255, 255, 0.065) 45%, rgba(255, 255, 255, 0.025) 100%);
          --btn-sec-border: rgba(255, 255, 255, 0.18);
          --btn-sec-text: #F5F6FA;
          --edge-mask-grad: linear-gradient(140deg, rgba(255, 255, 255, 0.48) 0%, rgba(255, 255, 255, 0.22) 20%, rgba(198, 203, 214, 0.12) 42%, rgba(116, 123, 139, 0.04) 70%, rgba(255, 255, 255, 0.26) 100%);
          --glare-grad: linear-gradient(140deg, rgba(255, 255, 255, 0.12) 0%, rgba(255, 255, 255, 0.038) 24%, rgba(255, 255, 255, 0.008) 45%, transparent 70%);
          --hero-bg: linear-gradient(170deg, rgba(255, 255, 255, 0.09) 0%, rgba(255, 255, 255, 0.02) 28%, rgba(16, 19, 29, 0.90) 62%, rgba(8, 10, 18, 0.96) 100%);
          --hero-title-grad: linear-gradient(135deg, #FFFFFF 20%, #E7D8BE 65%, #D4943A 100%);
          --hero-sub: #C6CBD6;
          --nav-active-bg: linear-gradient(180deg, rgba(212, 148, 58, 0.28) 0%, rgba(212, 148, 58, 0.12) 50%, rgba(255, 255, 255, 0.04) 100%);
          --nav-active-shadow: 0 2px 12px -1px rgba(212, 148, 58, 0.30), inset 0 1px 1px 0 rgba(255, 255, 255, 0.45);
    """
    light_vars = """
          --lg-blur-1: blur(24px) saturate(160%);
          --lg-blur-2: blur(28px) saturate(180%) contrast(105%);
          --lg-blur-3: blur(32px) saturate(180%) contrast(105%);
          --lg-ease: cubic-bezier(0.16, 1, 0.3, 1);

          --app-bg: #EEF1F5;
          --secondary-bg: #E4E8EE;
          --sidebar-bg: rgba(235, 239, 245, 0.88);
          --app-text: #111827;
          --silver-text: #334155;
          --app-muted: #475569;
          --muted: #475569;
          --panel: rgba(255, 255, 255, 0.88);
          --app-line: rgba(15, 23, 42, 0.10);
          --line: rgba(15, 23, 42, 0.10);
          --grid-line: rgba(15, 23, 42, 0.026);
          --grid-major: rgba(180, 105, 20, 0.045);

          --glass-bg: linear-gradient(175deg, rgba(255, 255, 255, 0.92) 0%, rgba(255, 255, 255, 0.72) 55%, rgba(238, 241, 245, 0.88) 100%);
          --glass-card: linear-gradient(175deg, rgba(255, 255, 255, 0.92) 0%, rgba(255, 255, 255, 0.74) 55%, rgba(241, 245, 249, 0.88) 100%);
          --glass-card-hover: linear-gradient(175deg, rgba(255, 255, 255, 0.98) 0%, rgba(255, 255, 255, 0.86) 55%, rgba(248, 250, 252, 0.95) 100%);
          --glass-pill-bg: linear-gradient(175deg, rgba(255, 255, 255, 0.95) 0%, rgba(248, 250, 252, 0.85) 55%, rgba(235, 240, 247, 0.92) 100%);
          --glass-dropdown-bg: linear-gradient(170deg, rgba(255, 255, 255, 0.97) 0%, rgba(248, 250, 252, 0.92) 60%, rgba(241, 245, 249, 0.96) 100%);
          --glass-nested-bg: linear-gradient(165deg, rgba(255, 255, 255, 0.88) 0%, rgba(241, 245, 249, 0.72) 100%);
          --glass-nested-hover: linear-gradient(165deg, rgba(255, 255, 255, 0.98) 0%, rgba(248, 250, 252, 0.90) 100%);

          --glass-border: rgba(15, 23, 42, 0.11);
          --glass-border-top: rgba(255, 255, 255, 0.95);
          --glass-border-bottom: rgba(15, 23, 42, 0.08);
          --glass-border-hover: rgba(180, 105, 20, 0.55);
          --glass-border-top-hover: #FFFFFF;

          --glass-shadow:
            0 4px 12px -2px rgba(15, 23, 42, 0.07),
            0 18px 40px -10px rgba(15, 23, 42, 0.12),
            inset 0 1px 1px 0 rgba(255, 255, 255, 0.95),
            inset 0 -1px 1px 0 rgba(15, 23, 42, 0.04);
          --hover-shadow:
            0 12px 28px -4px rgba(15, 23, 42, 0.13),
            0 24px 52px -12px rgba(15, 23, 42, 0.16),
            inset 0 1.5px 1px 0 #FFFFFF,
            inset 0 -1px 1.5px 0 rgba(15, 23, 42, 0.06);
          --active-shadow:
            0 2px 6px -1px rgba(15, 23, 42, 0.10),
            inset 0 2px 4px 0 rgba(15, 23, 42, 0.12);

          --input-bg: rgba(232, 236, 242, 0.72);
          --input-border: rgba(15, 23, 42, 0.12);
          --input-border-top: rgba(15, 23, 42, 0.16);
          --input-border-bottom: rgba(255, 255, 255, 0.95);
          --input-shadow: inset 0 2px 4px 0 rgba(15, 23, 42, 0.10), inset 0 -1px 0 0 rgba(255, 255, 255, 0.90);
          --input-focus-shadow: inset 0 2px 4px 0 rgba(15, 23, 42, 0.08), 0 0 0 1.5px rgba(180, 105, 20, 0.45), inset 0 -1px 0 0 #FFFFFF;

          --accent-cyan: #B46914;
          --accent-blue: #92530E;
          --cyan: #B46914;
          --blue: #059669;
          --text-color: #111827;
          --bg: #EEF1F5;

          --btn-primary-bg: linear-gradient(180deg, #B46914 0%, #92530E 100%);
          --btn-primary-hover: linear-gradient(180deg, #C7771B 0%, #A35E12 100%);
          --btn-primary-text: #FFFFFF;
          --btn-sec-bg: linear-gradient(180deg, rgba(255, 255, 255, 0.92) 0%, rgba(241, 245, 249, 0.80) 100%);
          --btn-sec-hover: linear-gradient(180deg, #FFFFFF 0%, rgba(248, 250, 252, 0.95) 100%);
          --btn-sec-border: rgba(15, 23, 42, 0.14);
          --btn-sec-text: #111827;
          --edge-mask-grad: linear-gradient(140deg, rgba(255, 255, 255, 0.95) 0%, rgba(255, 255, 255, 0.6) 25%, rgba(15, 23, 42, 0.10) 65%, rgba(255, 255, 255, 0.8) 100%);
          --glare-grad: linear-gradient(140deg, rgba(255, 255, 255, 0.55) 0%, rgba(255, 255, 255, 0.18) 28%, transparent 65%);
          --hero-bg: linear-gradient(170deg, rgba(255, 255, 255, 0.95) 0%, rgba(248, 250, 252, 0.86) 55%, rgba(232, 237, 244, 0.90) 100%);
          --hero-title-grad: linear-gradient(135deg, #111827 20%, #334155 60%, #B46914 100%);
          --hero-sub: #475569;
          --nav-active-bg: linear-gradient(180deg, rgba(180, 105, 20, 0.18) 0%, rgba(180, 105, 20, 0.08) 55%, rgba(255, 255, 255, 0.72) 100%);
          --nav-active-shadow: 0 2px 10px -1px rgba(180, 105, 20, 0.18), inset 0 1px 1px 0 rgba(255, 255, 255, 0.95);
    """
    return dark_vars, light_vars


def inject_css() -> None:
    """Inject custom CSS for modern automotive UI styling."""
    dark_vars, light_vars = _theme_token_blocks()
    try:
        server_theme = getattr(getattr(st.context, "theme", None), "type", None)
    except Exception:
        server_theme = None
    default_vars = light_vars if server_theme == "light" else dark_vars
    token_css = (
        "<style>\n"
        "@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');\n\n"
        "html, body, [class*=\"css\"], .stApp, button, input, select, textarea {\n"
        "  font-family: -apple-system, BlinkMacSystemFont, \"SF Pro Display\", \"SF Pro Text\", \"Plus Jakarta Sans\", \"Inter\", -system-ui, \"Segoe UI\", Roboto, Helvetica, Arial, sans-serif !important;\n"
        "  letter-spacing: -0.012em;\n"
        "  -webkit-font-smoothing: antialiased;\n"
        "  -moz-osx-font-smoothing: grayscale;\n"
        "}\n\n"
        "[data-testid=\"stSidebarNav\"] {\n"
        "  display: none !important;\n"
        "}\n\n"
        f":root {{\n{default_vars}\n}}\n"
        f"html[data-theme-mode=\"dark\"] {{\n{dark_vars}\n}}\n"
        f"html[data-theme-mode=\"light\"] {{\n{light_vars}\n}}\n"
        "</style>"
    )
    with st.container(key="iclaim_head_assets"):
        st.markdown(token_css, unsafe_allow_html=True)
        st.markdown(
            """
            <style>

        footer {visibility: hidden;}
        .stApp,
        [data-testid="stAppViewContainer"] {
          scroll-timeline-name: --page-scroll;
          scroll-timeline-axis: block;
          background-color: var(--app-bg) !important;
          color: var(--app-text) !important;
          background-image:
            linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
            linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px),
            linear-gradient(to right, var(--grid-major) 1px, transparent 1px),
            linear-gradient(to bottom, var(--grid-major) 1px, transparent 1px);
          background-size:
            28px 28px, 28px 28px,
            140px 140px, 140px 140px;
          background-position: 0 0, 0 0, 0 0, 0 0;
          background-attachment: fixed;
          transition: background-color 0.3s ease;
        }

        .scroll-parallax-bg {
          position: fixed;
          top: -40px;
          left: 0;
          width: 100vw;
          height: 120vh;
          pointer-events: none;
          z-index: 0;
          opacity: 0.35;
          background-image:
            radial-gradient(circle 1.5px at 140px 140px, var(--accent-cyan) 100%, transparent 100%),
            linear-gradient(to right, var(--grid-major) 1px, transparent 1px),
            linear-gradient(to bottom, var(--grid-major) 1px, transparent 1px);
          background-size: 140px 140px, 140px 140px, 140px 140px;
          animation: scroll-parallax-shift auto linear both;
          animation-timeline: --page-scroll;
        }

        @keyframes scroll-parallax-shift {
          0% { transform: translateY(0px); }
          100% { transform: translateY(-80px); }
        }

        .scroll-progress-bar {
          position: fixed;
          top: 0;
          left: 0;
          height: 3.5px;
          width: 0%;
          background: linear-gradient(90deg, var(--accent-blue) 0%, var(--accent-cyan) 100%);
          z-index: 999999;
          transition: width 0.06s linear;
        }

        .st-key-iclaim_head_assets {
          position: fixed !important;
          top: 0 !important;
          left: 0 !important;
          width: 0 !important;
          height: 0 !important;
          min-height: 0 !important;
          margin: 0 !important;
          padding: 0 !important;
          overflow: visible !important;
          pointer-events: none !important;
          z-index: 999999 !important;
        }

        [data-testid="stMainBlockContainer"],
        .block-container {
          position: relative;
          z-index: 1;
          padding-top: 0.65rem !important;
          padding-bottom: 2.2rem !important;
          padding-left: 2.5rem !important;
          padding-right: 2.5rem !important;
          max-width: 1720px !important;
        }
        @media (max-width: 1680px) and (min-width: 769px) {
          [data-testid="stMainBlockContainer"],
          .block-container {
            padding-left: 5.5rem !important;
            padding-right: 5.5rem !important;
          }
        }

        [data-testid="stHeader"], header {
          background: transparent !important;
          border-bottom: none !important;
          height: 2.5rem !important;
          min-height: 2.5rem !important;
          pointer-events: none !important;
        }
        [data-testid="stHeader"] [data-testid="stToolbar"],
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] a {
          pointer-events: auto !important;
        }
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] a,
        [data-testid="stHeader"] span,
        [data-testid="stHeader"] svg {
          color: var(--app-text) !important;
        }

        [data-testid="stSidebar"],
        section[data-testid="stSidebar"],
        [data-testid="stSidebarNav"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stSidebarResizeHandle"],
        [data-testid="stSidebarResizerHandle"],
        [data-testid="stSidebarResizerRoot"] {
          display: none !important;
          width: 0 !important;
          min-width: 0 !important;
          visibility: hidden !important;
          pointer-events: none !important;
        }

        .st-key-top_nav_capsule {
          position: sticky !important;
          top: 0.65rem !important;
          z-index: 95 !important;
          display: flex !important;
          align-items: center !important;
          width: 100% !important;
          max-width: 100% !important;
          margin: 0 !important;
          border-radius: 9999px !important;
          padding: 0.5rem 0.65rem 0.5rem 0.5rem !important;
          min-height: 54px !important;
          background: var(--glass-pill-bg) !important;
          backdrop-filter: var(--lg-blur-2) !important;
          -webkit-backdrop-filter: var(--lg-blur-2) !important;
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-bottom-color: var(--glass-border-bottom) !important;
          box-shadow: var(--hover-shadow) !important;
          overflow: hidden !important;
          transition: padding 0.28s var(--lg-ease), transform 0.28s var(--lg-ease) !important;
        }
        .st-key-top_nav_capsule.is-compact {
          padding-top: 0.38rem !important;
          padding-bottom: 0.38rem !important;
          transform: scale(0.985) !important;
        }
        .st-key-top_nav_capsule::before {
          content: "";
          pointer-events: none;
          position: absolute;
          inset: 0;
          border-radius: inherit;
          background: var(--glare-grad);
          -webkit-mask-image: linear-gradient(180deg, #000 0%, rgba(0, 0, 0, 0.55) 38%, transparent 80%);
          mask-image: linear-gradient(180deg, #000 0%, rgba(0, 0, 0, 0.55) 38%, transparent 80%);
          opacity: 0.72;
          z-index: 0;
        }
        .st-key-top_nav_capsule::after {
          content: "";
          position: absolute;
          inset: 0;
          border-radius: inherit;
          padding: 1px;
          background: var(--edge-mask-grad);
          -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          -webkit-mask-composite: xor;
          mask-composite: exclude;
          pointer-events: none;
          opacity: 0.88;
          z-index: 1;
        }
        .st-key-top_nav_capsule > [data-testid="stContainer"],
        .st-key-top_nav_capsule > [data-testid="stContainer"]:hover,
        .st-key-top_nav_capsule [data-testid="stContainer"],
        .st-key-top_nav_capsule [data-testid="stContainer"]:hover,
        .st-key-top_nav_capsule > [data-testid="stHorizontalBlock"],
        .st-key-top_nav_links > [data-testid="stContainer"] {
          background: transparent !important;
          backdrop-filter: none !important;
          -webkit-backdrop-filter: none !important;
          border: none !important;
          box-shadow: none !important;
          padding: 0 !important;
          transform: none !important;
          position: relative;
          z-index: 2;
        }
        .st-key-top_nav_capsule > [data-testid="stHorizontalBlock"],
        .st-key-top_nav_capsule > [data-testid="stContainer"] > [data-testid="stVerticalBlock"],
        .st-key-top_nav_capsule > [data-testid="stVerticalBlock"] {
          display: flex !important;
          flex-direction: row !important;
          align-items: center !important;
          justify-content: space-between !important;
          width: 100% !important;
          gap: 1rem !important;
        }
        .st-key-top_nav_capsule [data-testid="stElementContainer"],
        .st-key-top_nav_capsule [data-testid="stLayoutWrapper"],
        .st-key-top_nav_capsule [data-testid="stMarkdown"],
        .st-key-top_nav_capsule [data-testid="stMarkdownContainer"] {
          margin: 0 !important;
          padding: 0 !important;
          display: flex !important;
          align-items: center !important;
        }
        .st-key-top_nav_links {
          width: auto !important;
          flex: 0 0 auto !important;
          margin-left: auto !important;
        }
        .st-key-top_nav_links > [data-testid="stHorizontalBlock"],
        .st-key-top_nav_links > [data-testid="stVerticalBlock"] {
          display: flex !important;
          flex-direction: row !important;
          align-items: center !important;
          justify-content: flex-end !important;
          gap: 0.35rem !important;
          width: auto !important;
        }
        [data-testid="stContainer"] [data-testid="stPageLink"] a {
          border-radius: 12px !important;
          padding: 0.55rem 0.9rem !important;
          min-height: 44px !important;
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-bottom-color: var(--glass-border-bottom) !important;
          background: var(--glass-nested-bg) !important;
          color: var(--app-text) !important;
          box-shadow: 0 3px 10px -2px rgba(0, 0, 0, 0.14), inset 0 1px 0 0 rgba(255, 255, 255, 0.22) !important;
          transition: all 0.22s var(--lg-ease) !important;
        }
        [data-testid="stContainer"] [data-testid="stPageLink"] a:hover {
          background: var(--glass-nested-hover) !important;
          border-color: var(--glass-border-hover) !important;
          border-top-color: var(--glass-border-top-hover) !important;
          transform: translateX(3px);
        }
        [data-testid="stContainer"] [data-testid="stPageLink"] a * {
          color: var(--app-text) !important;
        }
        .lg-nav-brand {
          display: inline-flex;
          align-items: center;
          gap: 0.65rem;
          height: 38px;
          white-space: nowrap;
        }
        .lg-nav-emblem {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 38px;
          height: 38px;
          border-radius: 9999px;
          background: var(--glass-nested-bg);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          color: var(--accent-cyan);
          box-shadow: 0 3px 10px -2px rgba(0, 0, 0, 0.25);
          flex-shrink: 0;
        }
        .lg-nav-emblem svg {
          display: block;
          transform: translateY(-0.5px);
        }
        .lg-nav-text {
          display: inline-flex;
          align-items: baseline;
          gap: 0.5rem;
          line-height: 1;
        }
        .lg-nav-title {
          font-size: 0.98rem;
          font-weight: 800;
          letter-spacing: -0.025em;
          color: var(--app-text);
          line-height: 1;
        }
        .lg-nav-sub {
          font-size: 0.76rem;
          font-weight: 500;
          color: var(--app-muted);
          line-height: 1;
        }
        .st-key-top_nav_links [data-testid="stPageLink"] a {
          border-radius: 9999px !important;
          padding: 0 1.05rem !important;
          height: 38px !important;
          min-height: 38px !important;
          display: inline-flex !important;
          align-items: center !important;
          justify-content: center !important;
          white-space: nowrap !important;
          width: auto !important;
          border: 1px solid transparent !important;
          background: transparent !important;
          color: var(--silver-text) !important;
          box-shadow: none !important;
          transition: all 0.22s var(--lg-ease) !important;
          margin: 0 !important;
          transform: none !important;
        }
        .st-key-top_nav_links [data-testid="stPageLink"] a * {
          color: var(--silver-text) !important;
          fill: currentColor !important;
        }
        .st-key-top_nav_links [data-testid="stPageLink"] a:not([disabled]):hover {
          background: var(--glass-nested-bg) !important;
          border-color: var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          color: var(--app-text) !important;
        }
        .st-key-top_nav_links [data-testid="stPageLink"] a:not([disabled]):hover * {
          color: var(--app-text) !important;
        }
        .st-key-top_nav_links [data-testid="stPageLink"] a[disabled],
        .st-key-top_nav_links [data-testid="stPageLink"] a[disabled]:hover {
          background: var(--nav-active-bg) !important;
          border-color: var(--glass-border-hover) !important;
          border-top-color: var(--glass-border-top-hover) !important;
          color: var(--app-text) !important;
          font-weight: 700 !important;
          box-shadow: var(--nav-active-shadow) !important;
          cursor: default !important;
          opacity: 1 !important;
        }
        .st-key-top_nav_links [data-testid="stPageLink"] a[disabled] * {
          color: var(--app-text) !important;
          opacity: 1 !important;
        }
        .st-key-top_nav_links [data-testid="stPageLink"] a:focus-visible {
          outline: 2px solid var(--accent-cyan) !important;
          outline-offset: 2px !important;
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stCaptionContainer"] p {
          color: var(--app-text) !important;
        }
        [data-testid="stCaptionContainer"] p {
          color: var(--app-muted) !important;
        }

        .section-header {
          display: flex;
          align-items: center;
          gap: 0.85rem;
          margin: 1.25rem 0 0.75rem 0;
          animation: rise-in .48s cubic-bezier(.16,1,.3,1) both;
        }
        .section-header-text {
          display: flex;
          flex-direction: column;
          gap: 0.15rem;
        }
        .section-header-icon {
          display: inline-grid;
          place-items: center;
          width: 38px;
          height: 38px;
          border-radius: 11px;
          background: var(--glass-nested-bg);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          color: var(--accent-cyan);
          box-shadow: 0 4px 12px -2px rgba(0, 0, 0, 0.22), inset 0 1px 0 0 rgba(255, 255, 255, 0.2);
          transition: all 0.25s var(--lg-ease);
          flex-shrink: 0;
        }
        .section-header:hover .section-header-icon {
          box-shadow: var(--hover-shadow);
          border-color: var(--glass-border-hover);
        }
        .section-header h2 {
          margin: 0;
          font-size: 1.35rem;
          color: var(--app-text) !important;
          font-weight: 800;
          letter-spacing: -0.025em;
          line-height: 1.2;
        }
        .section-header-sub {
          margin: 0 !important;
          font-size: 0.84rem !important;
          color: var(--app-muted) !important;
          font-weight: 500 !important;
          letter-spacing: -0.01em !important;
          line-height: 1.35 !important;
        }
        .section-header .divider {
          flex: 1;
          height: 1px;
          background: linear-gradient(90deg, var(--glass-border), transparent);
          margin-left: 0.5rem;
        }

        .hero-card {
          position: relative;
          overflow: hidden;
          padding: 2.2rem 2.6rem;
          border-radius: 24px;
          background: var(--hero-bg);
          backdrop-filter: var(--lg-blur-2);
          -webkit-backdrop-filter: var(--lg-blur-2);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          border-bottom-color: var(--glass-border-bottom);
          box-shadow: var(--glass-shadow);
          color: var(--app-text) !important;
          margin-top: 0;
          margin-bottom: 1rem;
          animation: hero-enter .5s cubic-bezier(.2,.8,.2,1) both;
          transition: all 0.35s var(--lg-ease);
        }
        .hero-card::before {
          content: "";
          pointer-events: none;
          position: absolute;
          inset: 0;
          border-radius: inherit;
          background: var(--glare-grad);
          -webkit-mask-image: linear-gradient(180deg, rgba(0,0,0,1) 0%, rgba(0,0,0,0.6) 35%, rgba(0,0,0,0) 80%);
          mask-image: linear-gradient(180deg, rgba(0,0,0,1) 0%, rgba(0,0,0,0.6) 35%, rgba(0,0,0,0) 80%);
          opacity: 0.72;
          transition: opacity 0.35s ease;
        }
        .hero-card::after,
        .hud-card::after {
          content: "";
          position: absolute;
          inset: 0;
          border-radius: inherit;
          padding: 1px;
          background: var(--edge-mask-grad);
          -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          -webkit-mask-composite: xor;
          mask-composite: exclude;
          pointer-events: none;
          opacity: 0.88;
        }
        .hero-card:hover {
          border-color: var(--glass-border-hover);
          border-top-color: var(--glass-border-top-hover);
          box-shadow: var(--hover-shadow);
          transform: translateY(-4px);
        }
        .hero-card:hover::before {
          opacity: 0.96;
        }
        .hero-card:active {
          box-shadow: var(--active-shadow);
        }
        .hero-card h1 {
          margin: 0;
          font-size: 2.25rem;
          font-weight: 800;
          letter-spacing: -0.8px;
          background: var(--hero-title-grad);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
        }
        .hero-card p {
          margin: 0.5rem 0 0;
          color: var(--hero-sub) !important;
          font-size: 1.02rem;
          max-width: 820px;
          line-height: 1.55;
          letter-spacing: -0.01em;
        }
        .hero-icon {
          display: grid;
          place-items: center;
          width: 58px;
          height: 58px;
          border-radius: 16px;
          background: var(--glass-nested-bg);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          color: var(--accent-cyan);
          box-shadow: 0 4px 12px -2px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.2);
          transition: all 0.25s ease;
        }
        .hero-card:hover .hero-icon {
          border-color: var(--glass-border-hover);
        }
        .hero-chips-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 0.6rem;
          margin-top: 1.2rem;
        }
        .hero-chip {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          gap: 0.45rem;
          min-width: 138px;
          height: 32px;
          padding: 0 0.9rem;
          border-radius: 999px;
          background: var(--glass-nested-bg);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          border-bottom-color: var(--glass-border-bottom);
          font-size: 0.78rem;
          font-weight: 600;
          color: var(--app-text) !important;
          letter-spacing: 0.2px;
          box-shadow: 0 4px 10px -2px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.22);
          transition: all 0.25s var(--lg-ease);
          cursor: pointer;
        }
        .hero-chip:hover {
          background: var(--glass-nested-hover);
          border-color: var(--glass-border-hover);
          transform: translateY(-2px);
        }
        .hero-chip:active {
          transform: scale(0.97);
        }

        [data-testid="stHorizontalBlock"] {
          align-items: stretch !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
          display: flex !important;
          flex-direction: column !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > div > [data-testid="stVerticalBlock"] {
          flex: 1 1 auto !important;
          height: 100% !important;
        }
        [data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stContainer"]),
        [data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has(.metric-card-pro, .hud-card),
        [data-testid="stColumn"] [data-testid="stContainer"] {
          flex: 1 1 auto !important;
          height: 100% !important;
          width: 100% !important;
        }
        [data-testid="stColumn"] [data-testid="stContainer"] > [data-testid="stVerticalBlock"] {
          height: 100% !important;
          display: flex !important;
          flex-direction: column !important;
        }
        [data-testid="stContainer"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]),
        [data-testid="stContainer"] [data-testid="stLayoutWrapper"]:has([data-testid="stPageLink"]) {
          margin-top: auto !important;
          padding-top: 0.45rem !important;
        }
        [data-testid="stColumn"] [data-testid="stElementContainer"]:has(.metric-card-pro, .hud-card),
        [data-testid="stColumn"] [data-testid="stElementContainer"]:has(.metric-card-pro, .hud-card) > [data-testid="stMarkdown"],
        [data-testid="stColumn"] [data-testid="stMarkdownContainer"]:has(.metric-card-pro, .hud-card) {
          flex: 1 1 auto !important;
          height: 100% !important;
          width: 100% !important;
          display: flex !important;
          flex-direction: column !important;
        }
        [data-testid="stColumn"] [data-testid="stMarkdownContainer"]:has(.metric-card-pro, .hud-card) > div {
          flex: 1 1 auto !important;
          height: 100% !important;
          width: 100% !important;
        }
        [data-testid="stContainer"] [data-testid="stImage"] img {
          max-height: 290px !important;
          width: 100% !important;
          object-fit: contain !important;
          border-radius: 12px !important;
        }

        .metric-grid {
          display: grid;
          gap: 1rem;
          align-items: stretch;
          width: 100%;
          margin: 0.25rem 0 1rem 0;
        }
        .metric-grid[data-cols="4"] {
          grid-template-columns: repeat(4, minmax(0, 1fr));
        }
        .metric-grid[data-cols="5"] {
          grid-template-columns: repeat(5, minmax(0, 1fr));
        }
        .metric-grid[data-cols="5"] .metric-val {
          font-size: clamp(1rem, 1.3vw, 1.44rem);
        }

        .spec-bar {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
          margin-top: 1.35rem;
          padding-top: 1rem;
          border-top: 1px solid var(--glass-border);
        }
        .spec-item {
          padding: 0.15rem 1rem;
          border-right: 1px solid var(--glass-border);
          display: flex;
          flex-direction: column;
          gap: 0.18rem;
          min-width: 0;
        }
        .spec-item:first-child {
          padding-left: 0;
        }
        .spec-item:last-child {
          border-right: none;
          padding-right: 0;
        }
        .spec-label {
          font-size: 0.68rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          color: var(--app-muted);
        }
        .spec-val {
          font-size: 1.05rem;
          font-weight: 800;
          color: var(--app-text);
          letter-spacing: -0.02em;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .spec-sub {
          font-size: 0.74rem;
          color: var(--app-muted);
        }

        .glass-strip-panel {
          background: var(--glass-card);
          backdrop-filter: var(--lg-blur-1);
          -webkit-backdrop-filter: var(--lg-blur-1);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          border-bottom-color: var(--glass-border-bottom);
          border-radius: 18px;
          box-shadow: var(--glass-shadow);
          overflow: hidden;
        }
        .stepper-strip {
          display: grid;
          grid-template-columns: repeat(4, minmax(0, 1fr));
        }
        .stepper-cell {
          padding: 1.15rem 1.25rem;
          border-right: 1px solid var(--glass-border);
          display: flex;
          flex-direction: column;
          gap: 0.45rem;
        }
        .stepper-cell:last-child {
          border-right: none;
        }
        .stepper-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          margin-bottom: 0.15rem;
        }
        .stepper-title {
          font-size: 0.96rem;
          font-weight: 700;
          color: var(--app-text);
          letter-spacing: -0.015em;
          margin: 0;
        }
        .stepper-desc {
          font-size: 0.8rem;
          line-height: 1.45;
          color: var(--app-muted);
          margin: 0;
        }

        .taxonomy-list {
          display: flex;
          flex-direction: column;
        }
        .taxonomy-row {
          display: grid;
          grid-template-columns: 185px 124px 1fr;
          align-items: center;
          gap: 1rem;
          padding: 0.85rem 1.25rem;
          border-bottom: 1px solid var(--glass-border);
          transition: background 0.2s ease;
        }
        .taxonomy-row .badge {
          min-width: 96px;
          width: 96px;
          height: 28px;
          padding: 0 0.6rem !important;
          justify-content: center;
          text-align: center;
        }
        .taxonomy-row:last-child {
          border-bottom: none;
        }
        .taxonomy-row:hover {
          background: var(--glass-nested-bg);
        }
        .taxonomy-name {
          display: flex;
          align-items: center;
          gap: 0.55rem;
          font-size: 0.92rem;
          font-weight: 700;
          color: var(--app-text);
        }
        .taxonomy-note {
          font-size: 0.84rem;
          color: var(--app-muted);
        }

        [data-testid="stContainer"] {
          background: var(--glass-card) !important;
          backdrop-filter: var(--lg-blur-1) !important;
          -webkit-backdrop-filter: var(--lg-blur-1) !important;
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-bottom-color: var(--glass-border-bottom) !important;
          border-radius: 18px !important;
          padding: 1.2rem 1.3rem !important;
          box-shadow: var(--glass-shadow) !important;
          transition: all 0.35s var(--lg-ease) !important;
        }
        [data-testid="stContainer"]:hover {
          background: var(--glass-card-hover) !important;
          border-color: var(--glass-border-hover) !important;
          border-top-color: var(--glass-border-top-hover) !important;
          box-shadow: var(--hover-shadow) !important;
          transform: translateY(-3px);
        }
        [data-testid="stContainer"]:active {
          box-shadow: var(--active-shadow) !important;
          transform: scale(0.992);
        }

        .metric-card-pro {
          position: relative;
          background: var(--glass-card) !important;
          backdrop-filter: var(--lg-blur-1) !important;
          -webkit-backdrop-filter: var(--lg-blur-1) !important;
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-bottom-color: var(--glass-border-bottom) !important;
          border-radius: 18px;
          padding: 1.05rem 1.2rem;
          box-shadow: var(--glass-shadow) !important;
          transition: all 0.35s var(--lg-ease);
          overflow: hidden;
          min-height: 122px;
          height: 100%;
          display: flex;
          flex-direction: column;
          justify-content: space-between;
          animation: rise-in .45s ease both;
        }
        .metric-card-pro::before {
          content: "";
          position: absolute;
          top: 0; left: 18px; right: 18px;
          height: 2px;
          background: linear-gradient(90deg, transparent, var(--card-accent, var(--accent-cyan)), transparent);
          border-radius: 999px;
          opacity: 0.85;
        }
        .metric-card-pro::after {
          content: "";
          position: absolute;
          inset: 0;
          border-radius: inherit;
          padding: 1px;
          background: var(--edge-mask-grad);
          -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
          -webkit-mask-composite: xor;
          mask-composite: exclude;
          pointer-events: none;
          opacity: 0.78;
        }
        .metric-card-pro:hover {
          transform: translateY(-4px);
          background: var(--glass-card-hover) !important;
          border-color: var(--glass-border-hover) !important;
          border-top-color: var(--glass-border-top-hover) !important;
          box-shadow: var(--hover-shadow) !important;
        }
        .metric-card-pro:active {
          transform: scale(0.985);
          box-shadow: var(--active-shadow) !important;
        }
        .metric-card-top {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 0.45rem;
          margin-bottom: 0.4rem;
        }
        .metric-label {
          font-size: clamp(0.62rem, 0.72vw, 0.72rem);
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          color: var(--app-muted) !important;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
          min-width: 0;
        }
        .metric-icon-badge {
          display: inline-grid;
          place-items: center;
          width: 32px;
          height: 32px;
          border-radius: 9px;
          background: var(--glass-nested-bg);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          color: var(--card-accent, var(--accent-cyan));
          box-shadow: 0 3px 10px -2px rgba(0, 0, 0, 0.22);
          transition: all 0.22s ease;
        }
        .metric-card-pro:hover .metric-icon-badge {
          border-color: var(--card-accent, var(--accent-cyan));
        }
        .metric-val {
          font-size: clamp(1.15rem, 1.55vw, 1.72rem);
          font-weight: 800;
          letter-spacing: -0.03em;
          line-height: 1.18;
          margin: 0.25rem 0 0.35rem 0;
          font-feature-settings: "tnum" 1;
          font-variant-numeric: tabular-nums;
          color: var(--app-text) !important;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .metric-sub {
          font-size: 0.78rem;
          color: var(--app-muted) !important;
          line-height: 1.4;
          font-weight: 500;
          letter-spacing: -0.01em;
          min-height: 1.4em;
          margin-top: auto;
        }

        .pipeline-step-badge {
          font-size: 0.68rem;
          font-weight: 800;
          letter-spacing: 0.08em;
          min-width: 74px;
          height: 26px;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          padding: 0 0.6rem;
          border-radius: 6px;
          background: var(--glass-nested-bg);
          color: var(--accent-cyan);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          box-shadow: 0 2px 8px -2px rgba(0, 0, 0, 0.24);
        }
        .pipeline-icon-box {
          display: inline-grid;
          place-items: center;
          width: 36px;
          height: 36px;
          border-radius: 10px;
          background: var(--glass-nested-bg);
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          color: var(--accent-cyan);
          transition: all 0.22s ease;
        }

        .hud-card {
          position: relative;
          background: var(--glass-card) !important;
          backdrop-filter: var(--lg-blur-1) !important;
          -webkit-backdrop-filter: var(--lg-blur-1) !important;
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-bottom-color: var(--glass-border-bottom) !important;
          border-radius: 18px;
          padding: 0.95rem;
          margin-bottom: 0.8rem;
          overflow: hidden;
          box-shadow: var(--glass-shadow) !important;
          transition: all 0.35s var(--lg-ease);
        }
        .hud-card:hover {
          border-color: var(--glass-border-hover) !important;
          border-top-color: var(--glass-border-top-hover) !important;
          box-shadow: var(--hover-shadow) !important;
        }
        .hud-top-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding-bottom: 0.45rem;
          margin-bottom: 0.6rem;
          border-bottom: 1px dashed var(--glass-border);
          font-family: monospace;
        }
        .hud-tag {
          font-size: 0.72rem;
          font-weight: 700;
          letter-spacing: 0.8px;
          color: var(--accent-cyan) !important;
          display: inline-flex;
          align-items: center;
          gap: 0.4rem;
        }
        .hud-title {
          font-size: 0.82rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.5px;
          color: var(--app-text) !important;
        }
        .hud-viewport {
          position: relative;
          border-radius: 14px;
          overflow: hidden;
          border: 1px solid var(--glass-border);
        }
        .hud-viewport::before, .hud-viewport::after {
          content: "";
          position: absolute;
          width: 18px;
          height: 18px;
          pointer-events: none;
          z-index: 2;
        }
        .hud-viewport::before {
          top: 6px; left: 6px;
          border-top: 2px solid var(--accent-cyan);
          border-left: 2px solid var(--accent-cyan);
        }
        .hud-viewport::after {
          bottom: 6px; right: 6px;
          border-bottom: 2px solid var(--accent-cyan);
          border-right: 2px solid var(--accent-cyan);
        }
        .hud-scanline {
          position: absolute;
          left: 0; right: 0;
          height: 2px;
          background: linear-gradient(90deg, transparent, var(--accent-cyan), transparent);
          pointer-events: none;
          z-index: 3;
          animation: scanline-sweep 3s ease-in-out infinite alternate;
        }
        
        .stButton > button,
        .stButton > button[kind="primary"],
        [data-testid="stDownloadButton"] > button {
          border-radius: 9999px !important;
          min-height: 44px !important;
          font-weight: 700 !important;
          letter-spacing: 0.3px !important;
          backdrop-filter: blur(20px) saturate(160%) !important;
          -webkit-backdrop-filter: blur(20px) saturate(160%) !important;
          transition: all 0.22s var(--lg-ease) !important;
          cursor: pointer !important;
          position: relative !important;
        }

        .stButton > button[kind="primary"] {
          background: var(--btn-primary-bg) !important;
          color: var(--btn-primary-text) !important;
          border: 1px solid var(--glass-border-top) !important;
          box-shadow:
            0 6px 20px -2px rgba(0, 0, 0, 0.38),
            inset 0 1px 1px 0 rgba(255, 255, 255, 0.42) !important;
        }
        .stButton > button[kind="primary"]:hover {
          background: var(--btn-primary-hover) !important;
          border-color: var(--glass-border-top-hover) !important;
          box-shadow: var(--hover-shadow) !important;
          transform: translateY(-1.5px) !important;
        }
        .stButton > button[kind="primary"]:active {
          box-shadow: var(--active-shadow) !important;
          transform: translateY(0.5px) scale(0.985) !important;
        }
        .stButton > button:disabled,
        .stButton > button[kind="primary"]:disabled {
          opacity: 0.52 !important;
          cursor: not-allowed !important;
          transform: none !important;
        }

        .stButton > button:not([kind="primary"]),
        [data-testid="stDownloadButton"] > button {
          border: 1px solid var(--btn-sec-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-bottom-color: var(--glass-border-bottom) !important;
          color: var(--btn-sec-text) !important;
          background: var(--btn-sec-bg) !important;
          box-shadow:
            0 4px 14px -2px rgba(0, 0, 0, 0.28),
            inset 0 1px 0 0 rgba(255, 255, 255, 0.32),
            inset 0 -1px 1px 0 rgba(0, 0, 0, 0.24) !important;
        }
        .stButton > button:not([kind="primary"]):hover,
        [data-testid="stDownloadButton"] > button:hover {
          border-color: var(--glass-border-hover) !important;
          border-top-color: var(--glass-border-top-hover) !important;
          background: var(--btn-sec-hover) !important;
          box-shadow: var(--hover-shadow) !important;
          transform: translateY(-1.5px) !important;
        }
        .stButton > button:not([kind="primary"]):active,
        [data-testid="stDownloadButton"] > button:active {
          box-shadow: var(--active-shadow) !important;
          transform: translateY(0.5px) scale(0.985) !important;
        }
        .stButton > button:focus-visible,
        [data-testid="stDownloadButton"] > button:focus-visible {
          outline: 2px solid var(--accent-cyan) !important;
          outline-offset: 2px !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] {
          background: var(--input-bg) !important;
          border: 1px solid var(--input-border) !important;
          border-top-color: var(--input-border-top) !important;
          border-bottom-color: var(--input-border-bottom) !important;
          border-radius: 14px !important;
          color: var(--app-text) !important;
          box-shadow: var(--input-shadow) !important;
          transition: all 0.2s ease !important;
        }
        div[data-baseweb="base-input"],
        div[data-baseweb="input"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stDateInput"] input {
          background: transparent !important;
          border: none !important;
          box-shadow: none !important;
          color: var(--app-text) !important;
        }
        div[data-baseweb="input"] input::placeholder,
        [data-testid="stTextInput"] input::placeholder {
          color: var(--app-muted) !important;
          opacity: 0.85 !important;
        }
        div[data-baseweb="select"] *,
        [data-testid="stDateInput"] svg,
        [data-testid="stNumberInput"] button,
        [data-testid="stNumberInput"] button svg {
          color: var(--app-text) !important;
          fill: currentColor !important;
        }
        [data-testid="stNumberInput"] button {
          background: transparent !important;
          border-color: var(--input-border) !important;
        }
        [data-testid="stNumberInput"] button:hover {
          background: var(--glass-nested-hover) !important;
        }
        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"]:hover {
          border-color: var(--glass-border-hover) !important;
        }
        div[data-baseweb="select"]:focus-within > div,
        div[data-baseweb="input"]:focus-within {
          border-color: var(--accent-cyan) !important;
          border-bottom-color: var(--glass-border-top-hover) !important;
          box-shadow: var(--input-focus-shadow) !important;
          outline: none !important;
        }
        [data-baseweb="calendar"],
        [data-baseweb="calendar"] * {
          color: var(--app-text) !important;
          background-color: transparent !important;
        }

        div[data-baseweb="popover"] > div,
        ul[role="listbox"] {
          background: var(--glass-dropdown-bg) !important;
          backdrop-filter: var(--lg-blur-2) !important;
          -webkit-backdrop-filter: var(--lg-blur-2) !important;
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-radius: 16px !important;
          box-shadow: var(--hover-shadow) !important;
          color: var(--app-text) !important;
        }
        ul[role="listbox"] li,
        div[data-baseweb="popover"] [role="option"] {
          color: var(--app-text) !important;
          background: transparent !important;
        }
        ul[role="listbox"] li:hover,
        div[data-baseweb="popover"] [role="option"]:hover,
        div[data-baseweb="popover"] [aria-selected="true"] {
          background: var(--glass-nested-hover) !important;
          color: var(--app-text) !important;
        }
        [data-baseweb="tag"] {
          background: var(--glass-nested-bg) !important;
          border: 1px solid var(--glass-border) !important;
          color: var(--app-text) !important;
        }
        [data-baseweb="tag"] span {
          color: var(--app-text) !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
          color: var(--app-text) !important;
        }
        [data-testid="stFileUploaderDropzone"] small {
          color: var(--app-muted) !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
          background: var(--btn-sec-bg) !important;
          color: var(--btn-sec-text) !important;
          border: 1px solid var(--btn-sec-border) !important;
          border-radius: 9999px !important;
        }

        [data-testid="stFileUploaderDropzone"] {
          border: 2px dashed var(--glass-border-hover) !important;
          border-radius: 20px !important;
          background: var(--input-bg) !important;
          padding: 2rem 1.2rem !important;
          min-height: 222px !important;
          align-items: center !important;
          box-shadow: var(--input-shadow) !important;
          transition: all 0.25s var(--lg-ease) !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
          border-color: var(--accent-cyan) !important;
          background: var(--glass-card-hover) !important;
          transform: translateY(-2px);
          box-shadow: var(--hover-shadow) !important;
        }
        [data-testid="stFileUploaderDropzone"]:active {
          box-shadow: var(--active-shadow) !important;
        }

        [data-baseweb="tab-list"] {
          background: var(--glass-pill-bg) !important;
          backdrop-filter: var(--lg-blur-2) !important;
          -webkit-backdrop-filter: var(--lg-blur-2) !important;
          border-radius: 9999px !important;
          padding: 5px !important;
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          box-shadow: var(--glass-shadow) !important;
        }
        [data-baseweb="tab-list"] button {
          border-radius: 9999px !important;
          padding: 0.45rem 1.1rem !important;
          border: 1px solid transparent !important;
          transition: all 0.22s var(--lg-ease) !important;
          color: var(--app-muted) !important;
        }
        [data-baseweb="tab-list"] button:hover {
          color: var(--app-text) !important;
        }
        [data-baseweb="tab-list"] button[aria-selected="true"] {
          background: var(--glass-nested-hover) !important;
          border-color: var(--glass-border-hover) !important;
          border-top-color: var(--glass-border-top-hover) !important;
          color: var(--app-text) !important;
          font-weight: 700 !important;
          box-shadow: 0 2px 10px -1px rgba(0, 0, 0, 0.22), inset 0 1px 1px 0 rgba(255, 255, 255, 0.45) !important;
        }

        .badge {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          gap: 0.45rem;
          min-height: 28px;
          padding: 0.28rem 0.85rem;
          border-radius: 999px;
          font-size: 0.78rem;
          font-weight: 700;
          letter-spacing: 0.4px;
          white-space: nowrap;
          border: 1px solid var(--glass-border);
          border-top-color: var(--glass-border-top);
          transition: all 0.22s ease;
          cursor: default;
        }
        .card-pill {
          min-width: 78px;
          height: 28px;
          padding: 0 0.7rem !important;
          justify-content: center;
          text-align: center;
        }
        .badge:hover {
          transform: translateY(-1px);
        }
        .badge:active {
          transform: scale(0.96);
        }
        .badge-model-ready {
          background: rgba(16, 185, 129, 0.16);
          color: #10b981;
          border: 1px solid rgba(16, 185, 129, 0.4);
        }
        .badge-model-notready {
          background: rgba(100, 116, 139, 0.16);
          color: #94a3b8;
          border: 1px solid rgba(100, 116, 139, 0.35);
        }

        .pulse-indicator {
          display: inline-block;
          width: 8px;
          height: 8px;
          border-radius: 50%;
          margin-right: 6px;
          vertical-align: middle;
          transition: all 0.2s ease;
        }
        .pulse-dot-mint { background: #10b981; }
        .pulse-dot-amber { background: #f59e0b; }
        .pulse-dot-rose { background: #f43f5e; }
        .pulse-dot-cyan { background: #D97736; }

        .stDataFrame {
          border: 1px solid var(--glass-border) !important;
          border-top-color: var(--glass-border-top) !important;
          border-radius: 18px !important;
          overflow: hidden;
          backdrop-filter: var(--lg-blur-1) !important;
          box-shadow: var(--glass-shadow) !important;
        }

        @keyframes rise-in {
          from {opacity: 0; transform: translateY(10px);}
          to {opacity: 1; transform: translateY(0);}
        }
        @keyframes hero-enter {
          from {opacity: 0; transform: translateY(12px) scale(0.99);}
          to {opacity: 1; transform: translateY(0) scale(1);}
        }
        @keyframes scanline-sweep {
          0% { top: 6%; opacity: 0.2; }
          50% { opacity: 0.9; }
          100% { top: 92%; opacity: 0.2; }
        }

        @media (prefers-reduced-motion: reduce) {
          *, *:before, *:after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
          }
        }
        @media (max-width: 1080px) {
          .metric-grid[data-cols="4"],
          .metric-grid[data-cols="5"],
          .stepper-strip,
          .spec-bar {
            grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
          }
          .spec-item:nth-child(2n),
          .stepper-cell:nth-child(2n) {
            border-right: none;
          }
          .spec-item:nth-child(-n+2),
          .stepper-cell:nth-child(-n+2) {
            border-bottom: 1px solid var(--glass-border);
          }
        }
        @media (max-width: 768px) {
          [data-testid="stMainBlockContainer"],
          .block-container {
            padding-top: 2.6rem !important;
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
            padding-bottom: 1.8rem !important;
          }
          .st-key-top_nav_capsule {
            border-radius: 22px !important;
            padding: 0.6rem 0.75rem !important;
          }
          .lg-nav-sub {
            display: none;
          }
          .st-key-top_nav_links [data-testid="stPageLink"] a {
            min-height: 44px !important;
            padding: 0.45rem 0.7rem !important;
          }
          .hero-card {padding: 1.4rem;}
          .hero-card h1 {font-size: 1.6rem;}
          .metric-grid[data-cols="4"],
          .metric-grid[data-cols="5"],
          .stepper-strip,
          .spec-bar {
            grid-template-columns: 1fr !important;
          }
          .spec-item,
          .stepper-cell {
            border-right: none;
            border-bottom: 1px solid var(--glass-border);
            padding-left: 0;
          }
          .spec-item:last-child,
          .stepper-cell:last-child {
            border-bottom: none;
          }
          .taxonomy-row {
            grid-template-columns: 1fr auto;
            gap: 0.45rem;
          }
          .taxonomy-note {
            grid-column: 1 / -1;
          }
        }
        </style>
            """,
            unsafe_allow_html=True,
        )

        st.html(
            """
            <div class="scroll-progress-bar" id="scroll-progress-bar"></div>
            <div class="scroll-parallax-bg" id="scroll-parallax-bg"></div>
            <script>
        (function() {
          function readStreamlitThemeChoice() {
            try {
              const params = new URLSearchParams(window.location.search || '');
              const embed = params.getAll('embed_options');
              if (embed.indexOf('light_theme') !== -1) return 'Light';
              if (embed.indexOf('dark_theme') !== -1) return 'Dark';
              if (!window.localStorage) return null;
              const keys = [
                'stActiveTheme-' + window.location.pathname + '-v2',
                'stActiveTheme-/-v2'
              ];
              for (let i = 0; i < keys.length; i++) {
                const raw = window.localStorage.getItem(keys[i]);
                if (raw) {
                  try { return JSON.parse(raw); } catch (e) { return String(raw).replace(/"/g, ''); }
                }
              }
            } catch (e) {}
            return null;
          }

          function detectTheme() {
            try {
              let resolved = null;

              const appEl = document.querySelector('[data-testid="stApp"]')
                || document.querySelector('.stApp')
                || document.querySelector('[data-testid="stSidebar"]');
              if (appEl && window.getComputedStyle) {
                const cs = window.getComputedStyle(appEl).colorScheme || '';
                if (cs === 'light' || cs === 'dark') {
                  resolved = cs;
                }
              }

              if (!resolved && document.body && window.getComputedStyle) {
                const bg = window.getComputedStyle(document.body).backgroundColor || '';
                const rgb = bg.match(/\\d+/g);
                if (rgb && rgb.length >= 3 && !(rgb.length >= 4 && parseInt(rgb[3], 10) === 0)) {
                  const brightness = (parseInt(rgb[0], 10) * 299 + parseInt(rgb[1], 10) * 587 + parseInt(rgb[2], 10) * 114) / 1000;
                  resolved = brightness > 135 ? 'light' : 'dark';
                }
              }

              if (!resolved) {
                const choice = readStreamlitThemeChoice();
                if (choice === 'Light' || choice === 'light') {
                  resolved = 'light';
                } else if (choice === 'Dark' || choice === 'dark') {
                  resolved = 'dark';
                } else {
                  resolved = (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) ? 'light' : 'dark';
                }
              }

              if (document.documentElement.getAttribute('data-theme-mode') !== resolved) {
                document.documentElement.setAttribute('data-theme-mode', resolved);
              }
              if (document.body && document.body.getAttribute('data-theme-mode') !== resolved) {
                document.body.setAttribute('data-theme-mode', resolved);
              }
              try {
                if (window.parent && window.parent.document && window.parent.document !== document) {
                  window.parent.document.documentElement.setAttribute('data-theme-mode', resolved);
                  if (window.parent.document.body) {
                    window.parent.document.body.setAttribute('data-theme-mode', resolved);
                  }
                }
              } catch (e) {}
            } catch(e) {}
          }
          window.__iclaimDetectTheme = detectTheme;

          function getScrollMetrics() {
            const candidates = [
              document.querySelector('[data-testid="stAppViewContainer"]'),
              document.querySelector('section[data-testid="stMain"]'),
              document.querySelector('.main'),
              document.documentElement,
              document.body
            ];
            for (const el of candidates) {
              if (el) {
                const top = el.scrollTop || 0;
                const scrollRange = (el.scrollHeight || 0) - (el.clientHeight || 0);
                if (scrollRange > 10) {
                  return { top: top, scrollRange: scrollRange };
                }
              }
            }
            const winTop = window.scrollY || window.pageYOffset || document.documentElement.scrollTop || 0;
            const winRange = Math.max(1, (document.documentElement.scrollHeight || 1) - window.innerHeight);
            return { top: winTop, scrollRange: winRange };
          }

          function updateScroll() {
            const metrics = getScrollMetrics();
            const ratio = Math.max(0, Math.min(1, metrics.top / Math.max(1, metrics.scrollRange)));
            const pct = Math.round(ratio * 100);

            const bar = document.getElementById('scroll-progress-bar');
            if (bar) {
              bar.style.width = pct + '%';
            }

            const bg = document.getElementById('scroll-parallax-bg');
            if (bg) {
              bg.style.transform = 'translateY(' + Math.round(-ratio * 70) + 'px)';
            }

            const nav = document.querySelector('.st-key-top_nav_capsule');
            if (nav) {
              if (metrics.top > 60) {
                nav.classList.add('is-compact');
              } else {
                nav.classList.remove('is-compact');
              }
            }
          }

          window.addEventListener('scroll', updateScroll, { capture: true, passive: true });
          document.addEventListener('scroll', updateScroll, { capture: true, passive: true });

          if (!window.__iclaimStorageHooked && window.Storage && Storage.prototype.setItem) {
            window.__iclaimStorageHooked = true;
            const origSetItem = Storage.prototype.setItem;
            Storage.prototype.setItem = function(k, v) {
              origSetItem.apply(this, arguments);
              if (typeof k === 'string' && k.indexOf('stActiveTheme') !== -1 && window.__iclaimDetectTheme) {
                setTimeout(window.__iclaimDetectTheme, 0);
              }
            };
          }

          if (!window.__iclaimThemeListeners) {
            window.__iclaimThemeListeners = true;
            window.addEventListener('storage', function(e) {
              if (!e || !e.key || e.key.indexOf('stActiveTheme') !== -1) {
                if (window.__iclaimDetectTheme) window.__iclaimDetectTheme();
              }
            });
            document.addEventListener('click', function() {
              if (window.__iclaimDetectTheme) {
                setTimeout(window.__iclaimDetectTheme, 15);
                setTimeout(window.__iclaimDetectTheme, 90);
              }
            }, true);
            if (window.matchMedia) {
              window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', function() {
                if (window.__iclaimDetectTheme) window.__iclaimDetectTheme();
              });
            }
            window.addEventListener('popstate', function() {
              if (window.__iclaimDetectTheme) setTimeout(window.__iclaimDetectTheme, 10);
            });
            if (window.history && history.pushState) {
              const origPush = history.pushState;
              history.pushState = function() {
                origPush.apply(this, arguments);
                if (window.__iclaimDetectTheme) {
                  setTimeout(window.__iclaimDetectTheme, 10);
                  setTimeout(window.__iclaimDetectTheme, 80);
                }
              };
            }
          }

          detectTheme();
          updateScroll();

          if (window.MutationObserver && !window.__iclaimHeadObserver) {
            window.__iclaimHeadObserver = true;
            const headObs = new MutationObserver(function() {
              if (window.__iclaimDetectTheme) window.__iclaimDetectTheme();
            });
            if (document.head) {
              headObs.observe(document.head, { childList: true, subtree: true });
            }
          }

          if (window.MutationObserver) {
            const observer = new MutationObserver(function() {
              detectTheme();
            });
            const target = document.querySelector('.stApp') || document.body;
            if (target) {
              observer.observe(target, { attributes: true, attributeFilter: ['data-base-theme', 'class', 'style'] });
            }
          }

            setTimeout(function() { detectTheme(); updateScroll(); }, 80);
            setTimeout(function() { detectTheme(); updateScroll(); }, 350);
            setTimeout(function() { detectTheme(); updateScroll(); }, 1000);
          })();
          </script>
          """,
            unsafe_allow_javascript=True,
        )


def page_setup(title: str, icon: str = ":material/directions_car:", current_page: str = "Home") -> None:
    """Set page config (must be the first Streamlit call on each page)."""
    st.set_page_config(page_title=title, page_icon=icon, layout="wide", initial_sidebar_state="collapsed")
    inject_css()
    top_nav(current_page)


def section_header(title: str, subtitle: str | None = None, icon: str | None = None, first: bool = False) -> None:
    """Render a modern section header with clean SVG vector icon and divider."""
    icon_name = icon or icon_name_for(title)
    icon_svg = svg_icon(icon_name, size=18, color="var(--accent-blue)")
    sub_markup = f'<p class="section-header-sub">{subtitle}</p>' if subtitle else ''
    top_style = ' style="margin-top:0;"' if first else ''
    st.markdown(
        f"""
        <div class="section-header"{top_style}>
          <span class="section-header-icon">{icon_svg}</span>
          <div class="section-header-text">
            <h2>{title}</h2>
            {sub_markup}
          </div>
          <div class="divider"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def icon_name_for(section: str) -> str:
    """Return an SVG icon name for a section title."""
    mapping = {
        "Claim": "camera",
        "Dashboard": "dashboard",
        "Management Dashboard": "dashboard",
        "System overview": "cpu",
        "Result": "search",
        "Claim analytics": "currency",
        "Claims": "clipboard",
        "Claims register": "clipboard",
        "Key performance indicators": "activity",
        "Analytics charts": "chart",
        "Inspection pipeline": "layers",
        "Damage taxonomy": "tag",
    }
    return mapping.get(section, "activity")


def top_nav(current_page: str = "Home") -> None:
    """Render the Saquib UI floating liquid glass capsule navigation bar."""
    car_icon = svg_icon("car", size=17, color="var(--accent-cyan)")
    with st.container(
        key="top_nav_capsule",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        gap="medium",
        width="stretch",
    ):
        st.markdown(
            f'<div class="lg-nav-brand">'
            f'<span class="lg-nav-emblem">{car_icon}</span>'
            f'<span class="lg-nav-text"><span class="lg-nav-title">iClaim</span>'
            f'<span class="lg-nav-sub">Vehicle Damage AI</span></span>'
            f'</div>',
            unsafe_allow_html=True,
            width="content",
        )
        with st.container(
            key="top_nav_links",
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
            gap="small",
            width="content",
        ):
            st.page_link("app.py", label="Home", icon=":material/home:", disabled=(current_page == "Home"), width="content")
            st.page_link("pages/1_Claim.py", label="Claim Assessment", icon=":material/camera_alt:", disabled=(current_page == "Claim"), width="content")
            st.page_link("pages/2_Dashboard.py", label="Operations Dashboard", icon=":material/dashboard:", disabled=(current_page == "Dashboard"), width="content")


def _metric_card_markup(
    label: str,
    value: str,
    sub: str | None = None,
    color: str | None = None,
    icon: str | None = None,
) -> str:
    """Return HTML markup for a single metric card."""
    l_lower = label.lower()
    icon_name = icon or "activity"
    if icon is None:
        if "damage class" in l_lower or "damage type" in l_lower:
            icon_name = "tag"
        elif "severity" in l_lower:
            icon_name = "scales"
        elif "confidence" in l_lower:
            icon_name = "target"
        elif "priority" in l_lower:
            icon_name = "zap"
        elif "total claims" in l_lower:
            icon_name = "clipboard"
        elif "severe" in l_lower:
            icon_name = "alert"
        elif "manual review" in l_lower:
            icon_name = "search"
        elif "exposure" in l_lower or "cost" in l_lower:
            icon_name = "currency"
        elif "model" in l_lower:
            icon_name = "brain"
        elif "backbone" in l_lower:
            icon_name = "cpu"
        else:
            icon_name = "chart"

    if color is None:
        if "severe" in l_lower or "manual review" in l_lower or "not trained" in str(value).lower():
            color = "#f43f5e"
        elif "confidence" in l_lower or "ready" in str(value).lower() or "active" in str(value).lower():
            color = "#10b981"
        elif "severity" in l_lower or "priority" in l_lower:
            color = "#D4943A"
        else:
            color = "#14B8A6"

    icon_html = svg_icon(icon_name, size=16, color=color)
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""

    return (
        f'<div class="metric-card-pro" style="--card-accent: {color};">'
        f'<div class="metric-card-top">'
        f'<span class="metric-label" title="{label}">{label}</span>'
        f'<span class="metric-icon-badge" style="color:{color}; background:color-mix(in srgb, {color} 12%, var(--secondary-bg)); border:1px solid color-mix(in srgb, {color} 28%, transparent);">{icon_html}</span>'
        f'</div>'
        f'<div class="metric-val" title="{value}">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def metric_row(items: list[dict]) -> None:
    """Render a responsive equal-height CSS grid row of metric cards."""
    cards_html = "".join(
        _metric_card_markup(
            item["label"],
            item["value"],
            sub=item.get("sub"),
            color=item.get("color"),
            icon=item.get("icon"),
        )
        for item in items
    )
    st.markdown(
        f'<div class="metric-grid" data-cols="{len(items)}">{cards_html}</div>',
        unsafe_allow_html=True,
    )


def severity_badge(level: str) -> str:
    """Return HTML for a styled severity badge with status indicator."""
    lvl = level.lower()
    config_map = {
        "minor": ("#10b981", "pulse-dot-mint", "Minor"),
        "moderate": ("#f59e0b", "pulse-dot-amber", "Moderate"),
        "severe": ("#f43f5e", "pulse-dot-rose", "Severe"),
    }
    color, dot, display_text = config_map.get(lvl, ("#64748b", "pulse-dot-amber", level.capitalize()))
    return (
        f'<span class="badge" style="background:color-mix(in srgb, {color} 16%, var(--panel)); '
        f'color:{color}; border:1px solid color-mix(in srgb, {color} 40%, transparent);">'
        f'<span class="pulse-indicator {dot}"></span>{display_text}'
        f'</span>'
    )


def priority_badge(priority: str) -> str:
    """Return HTML for a styled claim priority badge with status indicator and SVG status icon."""
    p_lower = priority.lower()
    if "low" in p_lower:
        color, dot, icon_name = "#10b981", "pulse-dot-mint", "check"
    elif "medium" in p_lower:
        color, dot, icon_name = "#14B8A6", "pulse-dot-cyan", "activity"
    elif "high" in p_lower:
        color, dot, icon_name = "#f59e0b", "pulse-dot-amber", "zap"
    else:
        color, dot, icon_name = "#f43f5e", "pulse-dot-rose", "alert"

    status_icon_svg = svg_icon(icon_name, size=13, color=color)

    return (
        f'<span class="badge" style="background:color-mix(in srgb, {color} 16%, var(--panel)); '
        f'color:{color}; border:1px solid color-mix(in srgb, {color} 40%, transparent);">'
        f'<span class="pulse-indicator {dot}"></span>{status_icon_svg} {priority}'
        f'</span>'
    )


def model_status_badge() -> str:
    """Return HTML for the model-availability badge with animated pulsing indicator."""
    ready = model_available(CFG)
    dot_cls = "pulse-dot-mint" if ready else "pulse-dot-rose"
    cls = "badge-model-ready" if ready else "badge-model-notready"
    text = "Vision Model Active" if ready else "Model Not Trained"
    return (
        f'<span class="badge {cls}">'
        f'<span class="pulse-indicator {dot_cls}"></span>'
        f'{text}'
        f'</span>'
    )


def synthetic_notice() -> None:
    """Explain that sample claims are synthetic using vector icon styling."""
    info_icon = svg_icon("alert", size=18, color="var(--accent-cyan)")
    st.markdown(
        f"""
        <div style="background:color-mix(in srgb, var(--cyan) 8%, var(--panel)); border:1px solid color-mix(in srgb, var(--cyan) 30%, transparent); border-radius:12px; padding:0.75rem 1.1rem; margin-bottom:1rem; display:flex; align-items:center; gap:0.75rem;">
          <span style="display:inline-grid; place-items:center; color:var(--cyan);">{info_icon}</span>
          <span style="font-size:0.85rem; color:var(--app-text);">
            <code>synthetic</code> rows are simulated records; cost ranges reflect <code>config.yaml</code> assumptions.
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hud_image_frame(title: str, telemetry: str = "CAM_INSPECTION // ACTIVE", icon: str = "camera") -> str:
    """Return HTML header banner for automotive vision inspection HUD viewport with SVG icon."""
    icon_svg = svg_icon(icon, size=14, color="var(--cyan)")
    return f"""
    <div class="hud-top-bar">
      <span class="hud-tag"><span class="pulse-indicator pulse-dot-cyan"></span>{icon_svg} {telemetry}</span>
      <span class="hud-title">{title}</span>
    </div>
    """


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    """Load the trained model once per server process."""
    return load_trained_model(cfg=CFG)


def require_model() -> bool:
    """Show setup help and return False if no trained model exists."""
    if model_available(CFG):
        return True
    st.error("No trained model found at `models/best_model.keras`.")
    st.markdown(
        "Train one first:\n\n"
        "```bash\n"
        "python -m src.data_loader --prepare\n"
        "python -m src.train --config config.yaml\n"
        "```\n"
        "See `docs/DATASET_GUIDE.md` for the dataset download steps."
    )
    return False


def label(text: str) -> str:
    """'major_body_damage' -> 'Major body damage'."""
    return text.replace("_", " ").capitalize()
