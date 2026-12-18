import importlib
import streamlit as st

from components import ui

try:
    importlib.reload(ui)
except Exception:
    pass

from components.ui import (
    CFG,
    model_available,
    model_status_badge,
    page_setup,
    section_header,
    svg_icon,
)

page_setup("iClaim", ":material/directions_car:", current_page="Home")

car_hero_icon = svg_icon("car", size=32, color="var(--accent-cyan)")
brain_icon = svg_icon("brain", size=14, color="var(--accent-cyan)")
microscope_icon = svg_icon("microscope", size=14, color="var(--accent-blue)")
zap_icon = svg_icon("zap", size=14, color="#f59e0b")
currency_icon = svg_icon("currency", size=14, color="#10b981")
is_ready = model_available(CFG)

st.markdown(
    f"""
    <div class="hero-card">
      <div style="display:flex; align-items:flex-start; gap:1.35rem;">
        <span class="hero-icon">{car_hero_icon}</span>
        <div style="flex:1;">
          <h1>Vehicle Damage Intelligence</h1>
          <p>
            AI vehicle damage assessment with Grad-CAM explainability, severity triage, and INR repair estimation.
          </p>
          <div class="hero-chips-row">
            <span class="hero-chip">{brain_icon} MobileNetV2</span>
            <span class="hero-chip">{microscope_icon} Grad-CAM</span>
            <span class="hero-chip">{zap_icon} Severity Triage</span>
            <span class="hero-chip">{currency_icon} INR Estimate</span>
          </div>
        </div>
        <div style="position:relative; z-index:1;">
          {model_status_badge()}
        </div>
      </div>
      <div class="spec-bar">
        <div class="spec-item">
          <span class="spec-label">Damage Classes</span>
          <span class="spec-val">{len(CFG["data"]["class_names"])}</span>
          <span class="spec-sub">5 damage categories</span>
        </div>
        <div class="spec-item">
          <span class="spec-label">Severity Tiers</span>
          <span class="spec-val">3</span>
          <span class="spec-sub">Minor, moderate, severe</span>
        </div>
        <div class="spec-item">
          <span class="spec-label">Model State</span>
          <span class="spec-val" style="color:{'#10b981' if is_ready else '#f43f5e'};">{"Active" if is_ready else "Not trained"}</span>
          <span class="spec-sub">{"Ready for inference" if is_ready else "Train model first"}</span>
        </div>
        <div class="spec-item">
          <span class="spec-label">Backbone</span>
          <span class="spec-val">MobileNetV2</span>
          <span class="spec-sub">ImageNet transfer</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c_act1, c_act2 = st.columns(2, gap="medium")
with c_act1:
    camera_act_icon = svg_icon("camera", size=22, color="var(--accent-cyan)")
    with st.container(border=True, height="stretch"):
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:0.4rem;">
              <span style="display:inline-grid; place-items:center; width:38px; height:38px; border-radius:10px; background:var(--glass-nested-bg); border:1px solid var(--glass-border); border-top-color:var(--glass-border-top); color:var(--accent-cyan);">
                {camera_act_icon}
              </span>
              <h3 style="margin:0; font-size:1.15rem; font-weight:700;">Claim Assessment</h3>
            </div>
            <p style="color:var(--muted); font-size:0.88rem; line-height:1.45; margin-bottom:0.75rem;">
              Classify vehicle damage, view Grad-CAM focus, and estimate repair priority.
            </p>
            """,
            unsafe_allow_html=True,
        )
        st.page_link("pages/1_Claim.py", label="Launch Claim Assessment", icon=":material/camera_alt:")

with c_act2:
    dash_act_icon = svg_icon("dashboard", size=22, color="#14B8A6")
    with st.container(border=True, height="stretch"):
        st.markdown(
            f"""
            <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:0.4rem;">
              <span style="display:inline-grid; place-items:center; width:38px; height:38px; border-radius:10px; background:var(--glass-nested-bg); border:1px solid var(--glass-border); border-top-color:var(--glass-border-top); color:#14B8A6;">
                {dash_act_icon}
              </span>
              <h3 style="margin:0; font-size:1.15rem; font-weight:700;">Operations Dashboard</h3>
            </div>
            <p style="color:var(--muted); font-size:0.88rem; line-height:1.45; margin-bottom:0.75rem;">
              Track claim volume, severity distribution, cost exposure, and audit flags.
            </p>
            """,
            unsafe_allow_html=True,
        )
        st.page_link("pages/2_Dashboard.py", label="Open Operations Dashboard", icon=":material/dashboard:")

section_header("Inspection pipeline", "4-stage automated workflow", icon="layers")

icon_step1 = svg_icon("camera", size=18, color="var(--accent-cyan)")
icon_step2 = svg_icon("brain", size=18, color="#14B8A6")
icon_step3 = svg_icon("microscope", size=18, color="#10B981")
icon_step4 = svg_icon("scales", size=18, color="var(--accent-cyan)")

st.markdown(
    f"""
    <div class="glass-strip-panel">
      <div class="stepper-strip">
        <div class="stepper-cell">
          <div class="stepper-head">
            <span class="pipeline-step-badge">STEP 01</span>
            <span class="pipeline-icon-box">{icon_step1}</span>
          </div>
          <h3 class="stepper-title">Image Intake & QA</h3>
          <p class="stepper-desc">Checks format, 10 MB limit, and Laplacian blur score.</p>
        </div>
        <div class="stepper-cell">
          <div class="stepper-head">
            <span class="pipeline-step-badge">STEP 02</span>
            <span class="pipeline-icon-box">{icon_step2}</span>
          </div>
          <h3 class="stepper-title">CNN Classification</h3>
          <p class="stepper-desc">Predicts damage category and class probabilities.</p>
        </div>
        <div class="stepper-cell">
          <div class="stepper-head">
            <span class="pipeline-step-badge">STEP 03</span>
            <span class="pipeline-icon-box">{icon_step3}</span>
          </div>
          <h3 class="stepper-title">Grad-CAM Saliency</h3>
          <p class="stepper-desc">Highlights image regions driving the CNN prediction.</p>
        </div>
        <div class="stepper-cell">
          <div class="stepper-head">
            <span class="pipeline-step-badge">STEP 04</span>
            <span class="pipeline-icon-box">{icon_step4}</span>
          </div>
          <h3 class="stepper-title">Triage & Cost Routing</h3>
          <p class="stepper-desc">Assigns severity, INR repair range, and priority.</p>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

section_header("Damage taxonomy", "Supported classes and baseline triage", icon="tag")

spark_icon = svg_icon("spark", size=16, color="var(--accent-cyan)")
hammer_icon = svg_icon("hammer", size=16, color="#f59e0b")
crack_icon = svg_icon("zap", size=16, color="#f59e0b")
glass_icon = svg_icon("glass", size=16, color="#f59e0b")
flame_icon = svg_icon("flame", size=16, color="#f43f5e")

st.markdown(
    f"""
    <div class="glass-strip-panel">
      <div class="taxonomy-list">
        <div class="taxonomy-row">
          <span class="taxonomy-name">{spark_icon} Scratch</span>
          <span><span class="badge" style="background:rgba(16,185,129,0.15); color:#10b981; font-size:0.7rem;">Minor</span></span>
          <span class="taxonomy-note">Surface paint marks. Fast-track candidate.</span>
        </div>
        <div class="taxonomy-row">
          <span class="taxonomy-name">{hammer_icon} Dent</span>
          <span><span class="badge" style="background:rgba(245,158,11,0.15); color:#f59e0b; font-size:0.7rem;">Moderate</span></span>
          <span class="taxonomy-note">Sheet metal panel deformations.</span>
        </div>
        <div class="taxonomy-row">
          <span class="taxonomy-name">{crack_icon} Crack</span>
          <span><span class="badge" style="background:rgba(245,158,11,0.15); color:#f59e0b; font-size:0.7rem;">Moderate</span></span>
          <span class="taxonomy-note">Bumper, trim, or body fractures.</span>
        </div>
        <div class="taxonomy-row">
          <span class="taxonomy-name">{glass_icon} Broken Glass</span>
          <span><span class="badge" style="background:rgba(245,158,11,0.15); color:#f59e0b; font-size:0.7rem;">Moderate</span></span>
          <span class="taxonomy-note">Windshield, window, or lamp damage.</span>
        </div>
        <div class="taxonomy-row">
          <span class="taxonomy-name">{flame_icon} Major Body</span>
          <span><span class="badge" style="background:rgba(244,63,94,0.15); color:#f43f5e; font-size:0.7rem;">Severe</span></span>
          <span class="taxonomy-note">Structural impact. Adjuster review required.</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not model_available(CFG):
    st.markdown("<br>", unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Train a model first")
        st.write(
            "No trained model found at `models/best_model.keras`. The Dashboard still works "
            "using synthetic sample claims, but live photo analysis requires trained weights."
        )
        st.code("python -m src.data_loader --prepare\npython -m src.train --config config.yaml", language="bash")
        st.caption("See `docs/DATASET_GUIDE.md` for dataset download steps.")
