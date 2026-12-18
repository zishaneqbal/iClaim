# 🚗 iClaim: Vehicle Damage Intelligence

<div align="center">

### **Autonomous CNN Damage Classification • Explainable Grad-CAM • Actuarial Claim Analytics**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-MobileNetV2-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Tests](https://img.shields.io/badge/Pytest-89%20Passed-10b981?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

<br/>

> **Decision-Support Tool for Motor Insurance Operations**: Accelerates preliminary claim triaging and damage validation from vehicle photographs while providing explainable AI heatmaps and actuarial repair estimates.

[⚡ Quick Start](#-quick-start) • [📸 How It Works](#-how-it-works) • [📊 Dashboard Analytics](#-management-dashboard) • [🧠 ML Pipeline](#-machine-learning-architecture) • [🧪 Testing](#-test-suite)

</div>

---

## 🌟 Overview & Architecture

**iClaim** bridges the gap between deep computer vision and insurance claims processing. Rather than acting as a black-box model, it combines:
1. **Vehicle Verification Gatekeeper & OOD Filter**: Hybrid pre-filter verifying genuine automotive components (including windshield radial crazing patterns) and blocking non-vehicle subjects (animals, food, consumer items) using confidence & Shannon entropy gating.
2. **Computer Vision Head**: MobileNetV2 transfer learning trained on multi-class vehicle panel damage.
3. **Explainable AI (XAI)**: Grad-CAM gradient saliency maps pinpointing where the model focused.
4. **Automated Actuarial Triage**: Multi-signal severity scoring (class prior + confidence + activation area ratio) mapped into automated claim priority routing (Low / Medium / High / Manual Review).
5. **Segment-Aware Cost Estimation**: Indicative INR repair cost benchmarking across 8 vehicle segments (from Two-Wheelers to Luxury EVs and Heavy Commercial).

```
   ┌────────────────────────────────────────────────────────────────────────┐
   │                   iClaim Operational Vision Pipeline                   │
   └────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
       [ 📸 Image Upload ] ──► (Quality & Blur Gate) ──► [ Laplacian Variance >= 60 ]
                                    │
                                    ▼
                     [ 🛡️ Vehicle & OOD Gatekeeper ]
            (45+ Automotive Signatures / 460+ Negative Classes / Entropy)
                                    │
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
          [ ⚠️ Non-Vehicle / OOD ]        [ ✅ Vehicle Verified ]
          (Halt Assessment & Alert)                 │
                                                    ▼
                                        [ MobileNetV2 CNN Head ]
                                                    │
                                  ┌─────────────────┴─────────────────┐
                                  ▼                                   ▼
                        { Class Probabilities }             { Convolutional Saliency }
                        (Scratch, Dent, Crack, Glass, Body)           │
                                  │                                   ▼
                                  │                         [ Grad-CAM Heatmap ]
                                  │                         (Activated Area Ratio)
                                  └─────────────────┬─────────────────┘
                                                    │
                                                    ▼
                                    [ ⚖️ Rule-Based Severity Engine ]
                                    (Class Prior + Confidence + Area)
                                                    │
                                  ┌─────────────────┴─────────────────┐
                                  ▼                                   ▼
                       [ 🎯 Claim Priority ]               [ 💰 Indicative Repair Cost ]
                     (Low / Medium / High / Review)       (Base Class Range x Vehicle Multiplier)
                                                    │
                                                    ▼
                                   [ 📊 Operations Management Dashboard ]
```

---

## 🚀 Key Features

| Capability | Technical Details | Operational Impact |
| :--- | :--- | :--- |
| 🛡️ **Vehicle & OOD Gatekeeper** | Dual-stage verification: ImageNet automotive & glass-crazing detection, 460+ non-vehicle negative filter, and Shannon entropy OOD gating. | Prevents spurious damage predictions on non-vehicles (animals, food, gadgets) while accepting genuine close-up damage panels. |
| 📸 **Damage Classification** | Deep MobileNetV2 transfer learning trained across 5 critical damage types. | Instant damage identification in **<25 ms** per photograph. |
| 🔬 **Grad-CAM Explainability** | Layer-by-layer gradient activation tracking with JET colormap alpha overlay. | Transparent inspection: claims adjusters can see exactly which panels triggered the classification. |
| 🛡️ **Optical QA & Blur Gate** | Laplacian variance edge-filtering rejects blurry or corrupt images (<60 score). | Prevents hallucinated or unconfident assessments on degraded photos. |
| ⚖️ **Severity Triage** | Multi-factor weighted formulation deriving Minor, Moderate, or Severe ratings. | Standardizes repair complexity evaluation across adjuster teams. |
| 🎯 **Workflow Priority Routing** | Rule-driven routing: Low, Medium, High, or Mandatory Manual Review. | Fast-tracks minor scratch claims while routing ambiguous or severe claims to senior appraisers. |
| 💰 **Vehicle-Segment Costs** | Actuarial multiplier matrix across 8 vehicle segments (Hatchbacks to Heavy Commercial). | Generates realistic, segment-adjusted INR repair exposure ranges. |
| 📊 **Modern Telemetry Dashboard** | Multi-tab Plotly interface with rounded caps, drilldown Sunburst, and timelines. | Provides portfolio executives with frequency, risk exposure, and intake velocity insights. |

---

## 🏷️ Damage Taxonomy & Actuarial Matrix

### 1. Recognized Damage Classes
| Category | Typical Impact Area | Base Severity | Operational Routing |
| :--- | :--- | :--- | :--- |
| **Scratch** | Clear-coat and surface paint abrasions | Minor | Fast-Track Auto Approval |
| **Dent** | Sheet metal and panel deformations | Moderate | PDR / Body Panel Repair |
| **Crack** | Structural plastics, bumpers, fiber composites | Moderate | Component Replacement |
| **Broken Glass** | Windshields, windows, lamp assemblies | Moderate | Glazing Fast-Track |
| **Major Body Damage** | Crumple-zone, chassis, multi-panel structural collapse | Severe | Physical Adjuster Inspection |

### 2. Vehicle Segment Multiplier Matrix
| Segment | Multiplier | Benchmark Description |
| :--- | :---: | :--- |
| 🏍️ **Two-Wheeler / Bike** | `0.45x` | Compact fairing and exterior panel repairs |
| 🚗 **Hatchback** | `0.85x` | Standard entry-level passenger bodywork |
| 🚙 **Sedan** | `1.00x` | Baseline actuarial benchmark |
| 🛞 **SUV** | `1.25x` | Higher ground clearance and reinforced panels |
| 🚚 **Commercial / Light Truck** | `1.35x` | Fleet bodywork and utility panels |
| ⚡ **Electric Vehicle (EV)** | `1.45x` | Specialized sensor calibration and high-voltage safety protocols |
| 🚛 **Heavy Commercial** | `1.85x` | Heavy chassis and commercial fabrication |
| 💎 **Luxury / Premium** | `2.20x` | OEM aluminum alloys, specialized paint, and advanced ADAS |

---

## 🛠 Tech Stack

```
Backend & Machine Learning:
  • Python 3.13            - Core runtime
  • TensorFlow 2.15 & Keras- Deep learning backbone & custom preprocessing layers
  • MobileNetV2            - ImageNet-pretrained transfer head
  • OpenCV & Pillow        - Computer vision, blur analysis, and heatmap overlay
  • NumPy & Pandas         - Tensor manipulation and tabular claim analytics
  • PyYAML                 - Centralized configuration management

Frontend & Visual Telemetry:
  • Streamlit 1.66+        - Interactive multipage web app with System / Light / Dark theming
  • Plotly 5.18+           - Interactive charts with custom HTML tooltips and sunburst drilldowns
  • Optical Liquid Glass   - Dual Light/Dark glassmorphism CSS, capsule top navbar, and HUD viewports

Quality & Engineering:
  • Pytest                 - 89 automated unit & regression test cases
  • GitHub Actions CI      - Automated multi-OS build and test verification
```

---

## 📂 Project Structure

```
iClaim/
├── .streamlit/
│   └── config.toml            # Dual Light/Dark theme tokens and 10 MB upload limit
├── app/
│   ├── app.py                 # Home portal (Hero + spec bar, launch cards, pipeline strip, taxonomy)
│   ├── pages/
│   │   ├── 1_Claim.py         # Image intake preview, CNN forward pass, HUD & Grad-CAM
│   │   └── 2_Dashboard.py     # 4-tab management telemetry dashboard
│   └── components/
│       ├── charts.py          # Plotly visualizations (Sunburst, timeline, cost bars)
│       └── ui.py              # Optical Liquid Glass CSS, floating capsule top navbar, KPI grids & HUD frames
├── src/
│   ├── config.py              # YAML config loader (single source of truth)
│   ├── vehicle_gate.py        # Automotive gatekeeper & Shannon entropy OOD gating
│   ├── data_loader.py         # Dataset preparation, stratified splits & class weights
│   ├── model.py               # MobileNetV2, ResNet50, and EfficientNet architectures
│   ├── train.py               # Two-stage transfer learning (head + fine-tuning)
│   ├── evaluate.py            # Test set evaluation and metrics reporter
│   ├── predict.py             # Inference pipeline with error isolation
│   ├── gradcam.py             # Feature map gradient computation & heatmap overlay
│   ├── severity.py            # Rule-based multi-signal severity assessment
│   ├── analytics.py           # Claim logging, priority rules, and cost estimation
│   └── utils.py               # Laplacian blur validation and image helpers
├── tests/                     # 89-test automated suite (verification & regression)
│   ├── test_vehicle_gate.py   # Gatekeeper, glass proxy, and OOD entropy test cases
│   └── ...                    # Analytics, model, gradcam, image validation tests
├── models/                    # Trained damage model, vehicle gatekeeper, and class index
├── data/                      # Dataset directories and synthetic claim registers
├── reports/                   # Training curves, confusion matrices, and results.md
├── config.yaml                # Single source of truth configuration
├── requirements.txt           # Python package dependencies
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Set Up Environment

```bash
# Clone the repository
git clone https://github.com/zishaneqbal/iClaim.git
cd iClaim

# Create and activate a virtual environment
py -m venv .venv
.venv\Scripts\Activate.ps1    # On Windows
# source .venv/bin/activate   # On macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Application

```bash
streamlit run app/app.py
```
Open your browser at `http://localhost:8501`. The application runs immediately using synthetic portfolio data!

### 3. Model Training & Evaluation (Optional)

If you wish to train the MobileNetV2 transfer head locally:

```bash
# 1. Prepare raw images into stratified splits (train/val/test)
python -m src.data_loader --prepare

# 2. Train the CNN model (saves weights to models/best_model.keras)
python -m src.train --config config.yaml

# 3. Evaluate metrics on the held-out test split
python -m src.evaluate
```

---

## 📸 Application Walkthrough

- **Floating Glass Capsule Navbar & Adaptive Theme**: Sidebar-free top capsule navigation across `Home`, `Claim Assessment`, and `Operations Dashboard` with live **System / Light / Dark** appearance switching via Streamlit Settings.

### 1. Home Portal (`app.py`)
- **Hero & Integrated Spec Bar**: Displays live model status, backbone specifications, and a 4-item system telemetry bar inside the primary glass hero surface.
- **Quick-Launch Action Cards**: Equal-height cards routing directly into Claim Assessment or Operations Dashboard.
- **Inspection Pipeline Strip**: Compact 4-stage horizontal workflow overview (`STEP 01` to `STEP 04`).
- **Damage Taxonomy List**: Clean 5-row reference table pairing damage categories, uniform severity pills, and handling guidance.

### 2. Claim Assessment Bay (`1_Claim.py`)
- **Full-Area Upload Preview & Metadata Form**: Displays the selected vehicle photo directly inside the upload dropzone alongside policy and claim metadata inputs.
- **Vehicle Verification & Safety Pre-filter**: Validates photos against automotive criteria. Rejects non-vehicle objects (animals, food, everyday clutter) with a dedicated diagnostics panel while recognizing fractured safety glass and close-up body panels.
- **AI Vision Inspection HUD**: Uploaded images, Grad-CAM attention heatmaps, and class probabilities render side by side inside aligned HUD viewports with consistent KPI metrics.
- **Confidence & Blur Telemetry**: Automatic Laplacian sharpness scoring warns if an image is blurry (<60).
- **Actuarial Summary Dossier**: Calculates indicative repair ranges in INR, checks claimed amounts against expected intervals, and assigns triage priority.

### 3. Operations Management Dashboard (`2_Dashboard.py`)
Organized into 4 interactive analysis tabs:
- **📊 Overview & Vehicle Mix**: Damage frequency, severity breakdown, vehicle segment distribution, and priority queues.
- **💰 Cost & Exposure Ranges**: Floating range bars showing average low, midpoint, and high repair costs with hover details.
- **📈 Intake Velocity & Timeline**: Dual-axis spline chart displaying weekly claim intake volume alongside cumulative financial exposure in INR.
- **🔬 Interactive Hierarchy (Sunburst)**: Multi-level drilldown (`Vehicle Segment ➔ Damage Type ➔ Severity Level`). Click any segment to zoom in; click the center to zoom out.

---

## 🧪 Test Suite

The comprehensive test suite runs without requiring pre-trained weights or GPU downloads:

```bash
pytest tests -v
```

---

## ⚠️ Limitations & Governance

- **Decision-Support Scope**: Outputs are preliminary recommendations. They are intended to augment, not replace, licensed insurance adjusters.
- **Indicative Actuarial Assumptions**: Repair cost estimates in INR are benchmark approximations based on standard industry distributions, not binding repairer quotes.
- **Optical Variations**: Severe occlusions, extreme lighting glare, or non-vehicle inputs can affect prediction confidence; such instances are automatically routed to **Manual Review**.
- **Data Privacy**: The demonstration interface operates offline and does not transmit customer or policyholder data to external cloud services.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

**iClaim** · Vehicle Damage Intelligence & Claim Analytics

[⬆ Back to Top](#-iclaim-vehicle-damage-intelligence)

</div>
