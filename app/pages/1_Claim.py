"""Upload a vehicle image + claim details, run the CNN, and review the result."""

import base64
import io
import sys
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT, _ROOT / "app"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import importlib
import pandas as pd
import streamlit as st
from PIL import Image

from components import charts, ui
import src.vehicle_gate
import src.predict

try:
    importlib.reload(charts)
    importlib.reload(ui)
    importlib.reload(src.vehicle_gate)
    importlib.reload(src.predict)
except Exception:
    pass

from components.charts import probability_chart
from components.ui import (
    CFG,
    get_model,
    hud_image_frame,
    label,
    metric_row,
    page_setup,
    priority_badge,
    require_model,
    section_header,
    severity_badge,
    svg_icon,
)
from src.analytics import append_prediction_log, build_claim_record, validate_claim_id
from src.config import get_logger
from src.predict import predict
from src.utils import ImageValidationError, estimate_blur, format_range_inr, validate_image

BLUR_THRESHOLD = 60.0
logger = get_logger(__name__)

page_setup("Claim Assessment", ":material/camera_alt:", current_page="Claim")

section_header("Claim", "AI damage classification, Grad-CAM, and cost triage", icon="camera", first=True)

if not require_model():
    st.stop()

upload = None
claim_id = ""
claim_date = date.today()
vehicle_type = CFG["synthetic_claims"]["vehicle_types"][0]
policy_type = CFG["synthetic_claims"]["policy_types"][0]
claimed_amount = 0.0

left, right = st.columns(2, gap="medium")

with left:
    cam_svg = svg_icon("camera", size=18, color="var(--accent-cyan)")
    with st.container(border=True, height="stretch"):
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.6rem;">
              <div style="display:flex; align-items:center; gap:0.5rem;">
                <span style="color:var(--accent-cyan); display:inline-grid; place-items:center;">{cam_svg}</span>
                <h3 style="margin:0; font-size:1.1rem; font-weight:700;">Inspection Photo</h3>
              </div>
              <span class="badge card-pill" style="background:var(--glass-nested-bg); color:var(--accent-cyan); font-size:0.7rem; border:1px solid var(--glass-border); border-top-color:var(--glass-border-top);">Photo</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        upload = st.file_uploader(
            "Upload a photo of the damaged vehicle",
            label_visibility="collapsed",
            type=[e.lstrip(".") for e in CFG["data"]["allowed_extensions"]],
            help=f"Max {CFG['data']['max_upload_mb']} MB. Clear, well-lit, close-up photos of vehicle panels work best.",
        )
        if upload is not None:
            encoded = base64.b64encode(upload.getvalue()).decode("ascii")
            mime = upload.type or "image/jpeg"
            st.markdown(
                f"""
                <style>
                [data-testid="stFileUploaderDropzone"],
                [data-testid="stFileUploaderDropzone"]:hover,
                [data-testid="stFileUploaderDropzone"]:active,
                [data-testid="stFileUploaderDropzone"]:focus-within {{
                  background-image: url("data:{mime};base64,{encoded}") !important;
                  background-size: cover !important;
                  background-position: center !important;
                  background-repeat: no-repeat !important;
                  border: 1.5px solid var(--glass-border-hover) !important;
                  align-items: flex-end !important;
                  justify-content: flex-start !important;
                  padding: 0.75rem !important;
                  height: 222px !important;
                  min-height: 222px !important;
                }}
                [data-testid="stFileUploaderDropzone"]:hover {{
                  border-color: var(--accent-cyan) !important;
                  transform: none !important;
                }}
                [data-testid="stFileUploaderDropzone"] > div {{
                  background: var(--glass-pill-bg) !important;
                  backdrop-filter: blur(18px) saturate(160%) !important;
                  -webkit-backdrop-filter: blur(18px) saturate(160%) !important;
                  border: 1px solid var(--glass-border) !important;
                  border-top-color: var(--glass-border-top) !important;
                  border-radius: 14px !important;
                  padding: 0.35rem 0.65rem !important;
                  box-shadow: 0 8px 24px -4px rgba(0, 0, 0, 0.45) !important;
                  width: fit-content !important;
                  max-width: 100% !important;
                }}
                </style>
                """,
                unsafe_allow_html=True,
            )

with right:
    doc_svg = svg_icon("clipboard", size=18, color="#14B8A6")
    with st.container(border=True, height="stretch"):
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.6rem;">
              <div style="display:flex; align-items:center; gap:0.5rem;">
                <span style="color:#14B8A6; display:inline-grid; place-items:center;">{doc_svg}</span>
                <h3 style="margin:0; font-size:1.1rem; font-weight:700;">Claim Metadata</h3>
              </div>
              <span class="badge card-pill" style="background:var(--glass-nested-bg); color:#14B8A6; font-size:0.7rem; border:1px solid var(--glass-border); border-top-color:var(--glass-border-top);">Policy</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        claim_id = st.text_input("Claim ID (optional)", placeholder="e.g. CLM-2026-0142", label_visibility="collapsed")
        c1, c2 = st.columns(2, gap="small")
        claim_date = c1.date_input("Claim date", value=date.today())
        vehicle_type = c2.selectbox("Vehicle type", CFG["synthetic_claims"]["vehicle_types"])
        policy_type = c1.selectbox("Policy type", CFG["synthetic_claims"]["policy_types"])
        claimed_amount = c2.number_input(
            f"Claimed amount ({CFG['analytics']['currency']}, optional)", min_value=0.0, step=1000.0, value=0.0
        )

st.markdown("<div style='margin-top: 0.5rem;'></div>", unsafe_allow_html=True)
analyse = st.button("Run AI Damage Assessment", icon=":material/auto_fix_high:", type="primary", disabled=upload is None, use_container_width=True)

if analyse and upload is not None:
    data = upload.getvalue()
    check = validate_image(data, filename=upload.name, size_bytes=len(data), cfg=CFG)
    if not check.ok:
        st.error(check.message)
        st.session_state.pop("result", None)
    else:
        try:
            safe_claim_id = validate_claim_id(claim_id)
            with st.spinner("Executing MobileNetV2 neural forward pass and Grad-CAM generation..."):
                pred = predict(data, model=get_model(), cfg=CFG, return_overlay=True)
            claim_info = {
                "claim_id": safe_claim_id,
                "claim_date": claim_date,
                "vehicle_type": vehicle_type,
                "policy_type": policy_type,
                "claimed_amount": claimed_amount or None,
            }
            record = build_claim_record(claim_info, pred, CFG, data_source="user")
            st.session_state["result"] = {
                "pred": pred,
                "record": record,
                "image_bytes": data,
                "blur": estimate_blur(data),
                "saved": False,
            }
        except ImageValidationError as exc:
            st.error(str(exc))
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Image analysis failed")
            st.error("Image analysis failed. Please try a different image or verify the model setup.")

res = st.session_state.get("result")
if res:
    pred, record = res["pred"], res["record"]
    is_valid_vehicle = pred.get("is_valid_vehicle_claim", True)
    v_data = pred.get("vehicle_verification", {})

    section_header("Result", "Inference summary and claim triage", icon="search")

    display_date = (
        record["claim_date"].strftime("%Y-%m-%d")
        if hasattr(record["claim_date"], "strftime")
        else str(record["claim_date"])
    )

    if not is_valid_vehicle:
        gate_info = v_data.get("gatekeeper", {})
        ood_info = v_data.get("ood_metrics", {})
        det_obj = gate_info.get("detected_object", "Unknown non-vehicle object")
        det_conf = gate_info.get("confidence", 0.0)
        reasons = ood_info.get("reasons", [])

        st.markdown(
            f"""
            <div style="background:linear-gradient(135deg, rgba(239,68,68,0.12), rgba(239,68,68,0.04)); border:1px solid rgba(239,68,68,0.35); border-radius:14px; padding:1rem 1.4rem; margin-bottom:1.3rem; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.8rem;">
              <div style="display:flex; align-items:center; gap:0.75rem;">
                <span style="color:#ef4444; display:inline-grid; place-items:center;">{svg_icon("alert", size=22, color="#ef4444")}</span>
                <div>
                  <strong style="font-size:1.05rem; color:#ef4444;">Verification Failed: Claim Assessment Halted</strong>
                  <div style="color:var(--muted); font-size:0.85rem; margin-top:2px;">Claim ID: <code>{record['claim_id']}</code> • Date: {display_date}</div>
                </div>
              </div>
              <div>
                <span class="badge" style="background:rgba(239,68,68,0.18); color:#ef4444; border:1px solid rgba(239,68,68,0.4); font-weight:700; padding:0.35rem 0.8rem; border-radius:6px; font-size:0.8rem;">
                  {v_data.get("status", "REJECTED_NON_VEHICLE")}
                </span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.error(
            f"**Automated Damage Assessment Halted**\n\n"
            f"{v_data.get('message', 'No recognized motor vehicle detected.')} "
            "Upload a clear photo of an insured vehicle to run damage classification."
        )

        img_col, diag_col = st.columns([1, 1.15], gap="medium")
        with img_col:
            with st.container(border=True, height="stretch"):
                st.markdown(hud_image_frame("Uploaded Image", "SENSOR: OPTICAL RGB INPUT", icon="camera"), unsafe_allow_html=True)
                st.image(Image.open(io.BytesIO(res["image_bytes"])), width="stretch")
        with diag_col:
            with st.container(border=True, height="stretch"):
                st.markdown(
                    f"""
                    <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.8rem;">
                      <span style="color:var(--accent-cyan); display:inline-grid; place-items:center;">{svg_icon("shield_check", size=18, color="var(--accent-cyan)")}</span>
                      <h3 style="margin:0; font-size:1.1rem; font-weight:700;">Vehicle Verification Diagnostics</h3>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Gatekeeper Detection:** `{det_obj}` ({det_conf:.1%} confidence)")
                st.markdown(f"**Vehicle Component Detected:** `{'Yes' if gate_info.get('is_vehicle') else 'No'}`")
                st.markdown(f"**Distribution Status:** `{'Normal' if ood_info.get('passed') else 'Out-of-Distribution / Diffuse'}`")
                st.markdown(f"**Prediction Entropy:** `{ood_info.get('norm_entropy', 0.0):.2f}` *(limit: {CFG.get('vehicle_verification', {}).get('ood_gating', {}).get('max_norm_entropy', 0.85):.2f})*")
                if reasons:
                    st.markdown("**Gating triggers:**")
                    for r in reasons:
                        st.markdown(f"- *{r}*")
                top_preds = gate_info.get("top_predictions", [])
                if top_preds:
                    st.caption("Detector candidate classes: " + ", ".join([f"{lbl} ({c:.1%})" for lbl, c in top_preds[:4]]))

        st.info("Tip: Ensure the vehicle panel is clearly framed and well-lit.")
    else:
        st.markdown(
            f"""
            <div style="background:linear-gradient(135deg, color-mix(in srgb, var(--panel) 95%, transparent), color-mix(in srgb, var(--panel) 85%, var(--blue))); border:1px solid var(--line); border-radius:14px; padding:0.9rem 1.3rem; margin-bottom:1.3rem; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.8rem;">
              <div style="display:flex; align-items:center; gap:0.65rem;">
                <span class="pulse-indicator pulse-dot-mint"></span>
                <strong style="font-size:0.95rem;">Assessment Completed</strong>
                <span style="color:var(--muted); font-size:0.85rem;">• Claim ID: <code>{record['claim_id']}</code> • Date: {display_date} • <span style="color:#10b981;">Vehicle Verified</span></span>
              </div>
              <div>
                {priority_badge(record['priority'])}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if res["blur"] < BLUR_THRESHOLD:
            st.warning(f"Low sharpness detected (variance of Laplacian: {res['blur']:.1f} < {BLUR_THRESHOLD:.1f}). Prediction confidence may be affected. A sharper photo is recommended.")
        if pred["low_confidence"]:
            st.warning(
                f"Low neural confidence ({pred['class_confidence']:.0%}). "
                "This claim has been automatically routed to Manual Review. The image may not show an identifiable vehicle panel "
                "or the damage is outside standard distribution."
            )

        metric_row(
            [
                {"label": "Damage class", "value": label(pred["damage_class"]), "sub": "CNN prediction", "icon": "tag", "color": "#D4943A"},
                {"label": "Severity", "value": pred["severity"].capitalize(), "sub": f"Score {pred['severity_score']:.2f}", "icon": "scales", "color": "#f59e0b"},
                {"label": "Confidence", "value": f"{pred['class_confidence']:.0%}", "sub": "Top-1 probability", "icon": "target", "color": "#10b981"},
                {"label": "Priority triage", "value": record["priority"], "sub": "Workflow routing", "icon": "zap", "color": "#14B8A6"},
            ]
        )

        img_col, cam_col, prob_col = st.columns(3, gap="medium")
        with img_col:
            with st.container(border=True, height="stretch"):
                st.markdown(hud_image_frame("Uploaded Image", "OPTICAL RGB INPUT", icon="camera"), unsafe_allow_html=True)
                st.image(Image.open(io.BytesIO(res["image_bytes"])), caption="Original vehicle photograph", width="stretch")
        with cam_col:
            with st.container(border=True, height="stretch"):
                st.markdown(hud_image_frame("Grad-CAM Heatmap", "CONV ACTIVATION", icon="microscope"), unsafe_allow_html=True)
                if pred.get("gradcam_overlay") is not None:
                    st.image(pred["gradcam_overlay"], caption="CNN attention focus regions", width="stretch")
                else:
                    st.caption("Grad-CAM overlay unavailable.")
        with prob_col:
            with st.container(border=True, height="stretch"):
                st.markdown(hud_image_frame("Class Probabilities", "SOFTMAX SCORES", icon="chart"), unsafe_allow_html=True)
                st.plotly_chart(probability_chart(pred["class_probabilities"], pred["damage_class"]), width="stretch")

        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.7rem;">
                  <span style="color:#10B981; display:inline-grid; place-items:center;">{svg_icon("currency", size=18, color="#10B981")}</span>
                  <h3 style="margin:0; font-size:1.1rem; font-weight:700;">Claim Analytics & Actuarial Triage</h3>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cost = format_range_inr(record["est_cost_low"], record["est_cost_high"])
            flag_text = {
                "within_range": "Claimed amount is within the indicative range.",
                "above_range": "Claimed amount is above the indicative range - physical adjuster review recommended.",
                "below_range": "Claimed amount is below the indicative range.",
                "no_amount": "No claimed amount entered.",
            }[record["amount_flag"]]

            ca1, ca2 = st.columns(2)
            with ca1:
                st.markdown(f"**Indicative repair cost:** <span style='font-size:1.15rem; font-weight:800; color:var(--cyan);'>{cost}</span> *(assumption-based estimate)*", unsafe_allow_html=True)
                st.markdown(f"**Severity level:** {severity_badge(pred['severity'])}", unsafe_allow_html=True)
            with ca2:
                st.markdown(f"**Routing priority:** {priority_badge(record['priority'])}", unsafe_allow_html=True)
                st.markdown(f"**Amount audit flag:** {flag_text}")

            area_txt = ""
            if pred.get("damage_area_ratio") is not None:
                area_txt = f"Grad-CAM activated damage area: {pred['damage_area_ratio']:.0%}"
            st.caption(f"Severity score: {pred['severity_score']:.2f}" + (f"  •  {area_txt}" if area_txt else "") + "  •  Subject to manual adjuster verification.")

        with st.expander("View full claim JSON / tabular record", expanded=False):
            st.dataframe(pd.DataFrame([record]), width="stretch", hide_index=True)

        if st.button("Save Record to Operations Dashboard", icon=":material/save:", type="primary", disabled=res["saved"], use_container_width=True):
            append_prediction_log(record, CFG)
            res["saved"] = True
            st.success("Claim record saved successfully to the dashboard register.")
        elif res["saved"]:
            st.success("Claim record saved to the dashboard register.")
