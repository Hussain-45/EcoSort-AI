import json
import os
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
import pandas as pd

# 1. Page Configuration
st.set_page_config(
    page_title="EcoSort AI - Waste Classification Console",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Tight, zero-waste Bento dashboard theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 10% 10%, #0f1c2e 0%, #090d16 45%, #070a12 100%);
        color: #f1f5f9;
    }

    /* Eliminate wasted outer padding */
    .block-container {
        padding-top: 1.1rem !important;
        padding-bottom: 1.25rem !important;
        padding-left: 1.75rem !important;
        padding-right: 1.75rem !important;
        max-width: 100% !important;
    }

    header[data-testid="stHeader"] {
        background: transparent;
        height: 0.5rem;
    }

    .hero-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 1rem;
        padding: 1rem 1.4rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(15, 23, 42, 0.9) 55%, rgba(59, 130, 246, 0.12) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        margin-bottom: 1rem;
    }

    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #ffffff 0%, #34d399 55%, #60a5fa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.15;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.9rem;
        margin: 0.25rem 0 0 0;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.42rem 0.9rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(16, 185, 129, 0.35);
        background: rgba(16, 185, 129, 0.12);
        color: #6ee7b7;
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1rem;
    }

    .kpi-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }

    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 600;
    }

    .kpi-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 0.15rem;
    }

    .panel-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        height: 100%;
    }

    .panel-title {
        font-size: 1rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.6rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .bin-box {
        padding: 14px 16px;
        border-radius: 10px;
        color: #ffffff;
        font-weight: 700;
        margin: 10px 0 12px 0;
        text-align: center;
        font-size: 1.05rem;
        letter-spacing: 0.02em;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }

    .impact-box {
        background-color: rgba(16, 185, 129, 0.1);
        border-left: 4px solid #10b981;
        padding: 12px 14px;
        border-radius: 8px;
        font-size: 0.9rem;
        color: #d1fae5;
        margin-top: 12px;
    }

    .ref-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.6rem;
        margin-top: 0.6rem;
    }

    .ref-tile {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
    }

    .ref-tile-title {
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .ref-tile-items {
        font-size: 0.76rem;
        color: #cbd5e1;
        line-height: 1.35;
    }

    /* Reduce vertical gap between Streamlit elements */
    [data-testid="stVerticalBlock"] {
        gap: 0.6rem !important;
    }
</style>
""", unsafe_allow_html=True)

# 2. Globals and Metadata
MODEL_PATH = "models/best_waste_model.pth"
CLASSES_PATH = "models/class_names.json"
DEFAULT_CLASS_NAMES = [
    'Battery', 'Cardboard', 'Food Organics', 'Glass', 'Keyboard',
    'Metal', 'Microwave', 'Miscellaneous Trash', 'Mobile', 'Mouse',
    'PCB', 'Paper', 'Plastic', 'Player', 'Printer',
    'Television', 'Textile Trash', 'Vegetation', 'Washing Machine'
]

if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)
else:
    CLASS_NAMES = DEFAULT_CLASS_NAMES

WASTE_METADATA = {
    "cardboard": {
        "title": "Cardboard",
        "recyclable": True,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Flatten boxes completely to save space.",
            "Remove all packaging tape, plastic straps, and bubble wraps.",
            "Must be clean and dry. Throw greasy pizza boxes in the compost/trash."
        ],
        "impact": "Recycling 1 ton of cardboard saves 46 gallons of oil and 9 cubic yards of landfill space."
    },
    "food organics": {
        "title": "Food Organics",
        "recyclable": True,
        "bin": "Compost Bin (Green)",
        "color": "#10b981",
        "instructions": [
            "Place fruit skins, vegetable scraps, leftover meals, and tea bags here.",
            "Ensure no plastic stickers, plastic wraps, or metal twist ties are attached.",
            "Paper towels soiled with food are also compostable."
        ],
        "impact": "Composting redirects organic waste to create nutrient-rich soil and reduces landfill gas."
    },
    "glass": {
        "title": "Glass Bottles & Jars",
        "recyclable": True,
        "bin": "Glass Bin / Recycle Bin (Blue)",
        "color": "#eab308",
        "instructions": [
            "Empty and rinse all glass containers.",
            "Remove metal caps and rings (metal can be recycled separately).",
            "Do not mix drinking glasses, Pyrex, window glass, or mirrors (non-recyclable)."
        ],
        "impact": "Glass is 100% recyclable and can be recycled endlessly without loss of quality."
    },
    "metal": {
        "title": "Metal & Cans",
        "recyclable": True,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Rinse out aluminum soda cans and steel soup/food cans.",
            "Crumple clean aluminum foil into a ball (fist-sized) before recycling.",
            "No need to remove paper labels from tin/steel cans."
        ],
        "impact": "Making cans from recycled aluminum uses 95% less energy than using raw bauxite."
    },
    "miscellaneous trash": {
        "title": "General Trash / Landfill",
        "recyclable": False,
        "bin": "Landfill Bin (Black/Gray)",
        "color": "#6b7280",
        "instructions": [
            "For non-recyclable materials like diapers, chip bags, wipes, and Styrofoam.",
            "Make sure items are dry and bag them securely.",
            "Try to substitute single-use items in this category with reusable alternatives."
        ],
        "impact": "Landfill waste stays buried for centuries. Minimizing this bin is our primary goal."
    },
    "paper": {
        "title": "Mixed Paper",
        "recyclable": True,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Includes clean mail, notebooks, flyers, envelopes, and paper bags.",
            "Shredded paper must be placed in a paper bag to prevent it blowing away during collection.",
            "Ensure paper is clean and dry. Wet paper cannot be recycled."
        ],
        "impact": "Recycling one ton of paper saves 17 trees, 7,000 gallons of water, and 3.3 cubic yards of landfill."
    },
    "plastic": {
        "title": "Recyclable Plastics",
        "recyclable": True,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Includes plastic bottles, juice jugs, detergent containers, and tubs (types #1 and #2).",
            "Rinse all residue thoroughly. Crush bottles to save bin space.",
            "Soft plastics (grocery bags, bubble wrap) must be returned to store drop-offs, not curbside."
        ],
        "impact": "Plastic takes up to 500 years to decompose. Recycling prevents plastic ocean pollution."
    },
    "textile trash": {
        "title": "Textile Trash / Clothing",
        "recyclable": False,
        "bin": "Donation / Fabric Recycling",
        "color": "#8b5cf6",
        "instructions": [
            "Donate wearable clothing and shoes to charity or donation bins.",
            "Unwearable textiles can be cut up into cleaning rags.",
            "Look for specialized municipal fabric collection centers."
        ],
        "impact": "Nearly 85% of textiles end up in landfills. Repurposing fabrics prevents landfill clogging."
    },
    "vegetation": {
        "title": "Yard Waste / Vegetation",
        "recyclable": True,
        "bin": "Yard Waste Bin (Green)",
        "color": "#10b981",
        "instructions": [
            "Includes grass clippings, leaves, twigs, weeds, and small branches.",
            "Do not mix rocks, soil, plastic bags, or treated wood here.",
            "Place loose in the bin or use approved paper yard bags."
        ],
        "impact": "Yard waste is composted on a large scale to provide high-quality mulch for farms and parks."
    },
    "battery": {
        "title": "Battery (Hazardous E-Waste)",
        "recyclable": True,
        "bin": "Battery / E-Waste Drop-Off (Red)",
        "color": "#ef4444",
        "instructions": [
            "NEVER dispose of batteries in regular household trash or recycling bins.",
            "Tape the terminals of lithium-ion and 9V batteries to prevent short circuits.",
            "Drop off at certified battery or e-waste collection points."
        ],
        "impact": "Proper battery recycling prevents toxic heavy metals from contaminating soil and groundwater."
    },
    "keyboard": {
        "title": "Keyboard (E-Waste)",
        "recyclable": True,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove batteries if the keyboard is wireless.",
            "Bundle attached cables neatly.",
            "Take to a certified e-waste collection center."
        ],
        "impact": "Recycling keyboards recovers reusable plastics, copper, and circuit metals."
    },
    "microwave": {
        "title": "Microwave (Appliance E-Waste)",
        "recyclable": True,
        "bin": "Appliance / E-Waste (Orange)",
        "color": "#f97316",
        "instructions": [
            "Unplug and remove the glass turntable before disposal.",
            "Do not place in curbside recycling bins.",
            "Use municipal bulk appliance or e-waste pickup."
        ],
        "impact": "Recycling microwaves recovers steel, aluminum, and copper components."
    },
    "mobile": {
        "title": "Mobile Phone (E-Waste)",
        "recyclable": True,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Back up your data and perform a factory reset.",
            "Remove SIM cards and memory cards.",
            "Use a carrier take-back program or certified e-waste drop-off."
        ],
        "impact": "1 million recycled cell phones recover about 75 lbs of gold and 35,000 lbs of copper."
    },
    "mouse": {
        "title": "Computer Mouse (E-Waste)",
        "recyclable": True,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove batteries if wireless.",
            "Coil USB cables if wired.",
            "Drop off at an e-waste recycling site."
        ],
        "impact": "Keeps small electronics and plastics out of landfills."
    },
    "pcb": {
        "title": "Circuit Board / PCB (E-Waste)",
        "recyclable": True,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Handle carefully and keep dry.",
            "Do not throw in regular household trash.",
            "Deliver to certified electronics recyclers."
        ],
        "impact": "PCBs contain valuable gold, silver, and copper alongside hazardous materials like lead."
    },
    "player": {
        "title": "Media Player (E-Waste)",
        "recyclable": True,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove any discs, tapes, or batteries.",
            "Bundle power cords if available.",
            "Drop off at an e-waste recycling facility."
        ],
        "impact": "Proper recycling recovers metals and keeps electronics out of landfills."
    },
    "printer": {
        "title": "Printer (E-Waste)",
        "recyclable": True,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove ink or toner cartridges and recycle them separately.",
            "Clear any stored print jobs if applicable.",
            "Take to an office supply store or e-waste drop-off."
        ],
        "impact": "Prevents toner contamination and recovers valuable plastics and motors."
    },
    "television": {
        "title": "Television (E-Waste)",
        "recyclable": True,
        "bin": "Appliance / E-Waste (Orange)",
        "color": "#f97316",
        "instructions": [
            "Do not break the screen glass.",
            "Remove remote batteries and recycle separately.",
            "Schedule certified e-waste pickup or drop-off."
        ],
        "impact": "Screens can contain lead or mercury; proper recycling keeps them safely contained."
    },
    "washing machine": {
        "title": "Washing Machine (Appliance)",
        "recyclable": True,
        "bin": "Appliance / E-Waste (Orange)",
        "color": "#f97316",
        "instructions": [
            "Disconnect water and power safely before moving.",
            "Donate if the machine is still working.",
            "Use municipal or retailer bulk appliance recycling."
        ],
        "impact": "Large appliances are primarily steel and can be almost completely recycled."
    }
}

# Image transforms (must match validation transform in train.py)
transform_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Cache Model Loader
@st.cache_resource
def load_resnet_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if os.path.exists(MODEL_PATH):
        try:
            # Load empty architecture
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
            # Load trained weights
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            model = model.to(device)
            model.eval()
            return model, device, "Trained ResNet18 Weights"
        except Exception as e:
            return None, device, f"Failed to load: {e}"
    return None, device, "No trained weights found (Running in Sandbox Mode)"

model, device, status_msg = load_resnet_model()

# 4. Session State Initialization for Stats
if 'total_scans' not in st.session_state:
    st.session_state.total_scans = 0
if 'recyclables' not in st.session_state:
    st.session_state.recyclables = 0
if 'compostables' not in st.session_state:
    st.session_state.compostables = 0

# Calculate diversion rate for top KPI strip
if st.session_state.total_scans > 0:
    div_rate = int(((st.session_state.recyclables + st.session_state.compostables) / st.session_state.total_scans) * 100)
else:
    div_rate = 0

# Sidebar Layout (kept concise for advanced reset/info)
with st.sidebar:
    st.title("♻️ EcoSort AI")
    st.caption(f"Model: **{status_msg}**")
    st.caption(f"Compute: **{str(device).upper()}**")
    st.caption(f"Classes: **{len(CLASS_NAMES)} unified categories**")
    st.write("---")
    if st.button("Reset Session Stats", use_container_width=True):
        st.session_state.total_scans = 0
        st.session_state.recyclables = 0
        st.session_state.compostables = 0
        st.rerun()

# Hero Header Bar
status_label = f"🟢 {status_msg} · {len(CLASS_NAMES)} Classes · {str(device).upper()}" if model is not None else f"🟡 Sandbox Mode · {len(CLASS_NAMES)} Classes"
st.markdown(f"""
<div class="hero-bar gsap-reveal">
    <div>
        <h1 class="hero-title">EcoSort AI Command Console</h1>
        <p class="hero-subtitle">Real-world waste &amp; e-waste classification across 19 unified categories (RealWaste + Balanced Waste).</p>
    </div>
    <div class="status-pill">{status_label}</div>
</div>
""", unsafe_allow_html=True)

# 4-Column KPI Strip (zero wasted vertical space)
st.markdown(f"""
<div class="kpi-grid gsap-reveal">
    <div class="kpi-card">
        <div class="kpi-label">Total Scans</div>
        <div class="kpi-value">{st.session_state.total_scans}</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Recyclables Sorted</div>
        <div class="kpi-value" style="color:#60a5fa;">{st.session_state.recyclables}</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Compostables Sorted</div>
        <div class="kpi-value" style="color:#34d399;">{st.session_state.compostables}</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">Diversion Rate</div>
        <div class="kpi-value" style="color:#fbbf24;">{div_rate}%</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Main 2-Column Workspace
col1, col2 = st.columns([1.05, 0.95], gap="medium")

image_input = None

with col1:
    st.markdown('<div class="panel-card gsap-reveal">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">📸 Scanner Input Console</div>', unsafe_allow_html=True)

    input_method = st.radio(
        "Input Method",
        ["Upload Image File", "Live Camera Capture"],
        horizontal=True,
        label_visibility="collapsed"
    )

    if input_method == "Live Camera Capture":
        camera_photo = st.camera_input("Point camera at your waste item:")
        if camera_photo is not None:
            image_input = Image.open(camera_photo).convert("RGB")
    else:
        uploaded_file = st.file_uploader(
            "Upload a photo of waste or e-waste (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            image_input = Image.open(uploaded_file).convert("RGB")
            st.image(image_input, caption="Uploaded Image Preview", use_container_width=True)
        else:
            st.info("Drop an image above or switch to **Live Camera Capture** to scan an item.")
    st.markdown('</div>', unsafe_allow_html=True)

# 5. Prediction Execution / Rich Empty State
with col2:
    st.markdown('<div class="panel-card gsap-reveal">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">🎯 Classification &amp; Sorting Guide</div>', unsafe_allow_html=True)

    if image_input is not None:
        with st.spinner("Analyzing material textures..."):
            time.sleep(0.2)

            if model is not None:
                try:
                    tensor = transform_pipeline(image_input).unsqueeze(0).to(device)
                    with torch.no_grad():
                        outputs = model(tensor)
                        probs = torch.nn.functional.softmax(outputs[0], dim=0)
                        confidence, pred_idx = torch.max(probs, dim=0)
                        prediction_key = CLASS_NAMES[pred_idx.item()].lower()
                        confidence_val = confidence.item()
                        is_mocked = False
                except Exception as e:
                    st.error(f"Inference error: {e}")
                    model = None

            if model is None:
                is_mocked = True
                confidence_val = 0.88
                import random
                prediction_key = random.choice(list(WASTE_METADATA.keys()))

            meta = WASTE_METADATA.get(prediction_key, WASTE_METADATA["miscellaneous trash"])

            st.session_state.total_scans += 1
            if meta["recyclable"]:
                st.session_state.recyclables += 1
            if prediction_key in ["food organics", "vegetation"]:
                st.session_state.compostables += 1

            st.markdown(f"### {meta['title']}")
            st.progress(min(max(float(confidence_val), 0.0), 1.0))
            st.caption(f"Confidence: **{confidence_val*100:.2f}%** " + ("(Sandbox Simulation)" if is_mocked else ""))

            st.markdown(
                f'<div class="bin-box" style="background-color: {meta["color"]}">'
                f'ROUTE TO: {meta["bin"]}'
                f'</div>',
                unsafe_allow_html=True
            )

            if meta["recyclable"]:
                st.success("✅ **Recyclable / Divertible Material**")
            else:
                st.error("⚠️ **Non-Recyclable (Landfill / Special Handling)**")

            st.markdown("**Sorting Directives:**")
            for inst in meta["instructions"]:
                st.write(f"- {inst}")

            st.markdown(
                f'<div class="impact-box">'
                f'💡 <strong>Impact Fact:</strong> {meta["impact"]}'
                f'</div>',
                unsafe_allow_html=True
            )
    else:
        st.caption("Awaiting scan — here is your **19-class sorting route reference**:")
        st.markdown("""
        <div class="ref-grid">
            <div class="ref-tile" style="border-left: 3px solid #3b82f6;">
                <div class="ref-tile-title" style="color:#60a5fa;">♻️ Recycle (Blue)</div>
                <div class="ref-tile-items">Cardboard · Paper · Plastic · Metal</div>
            </div>
            <div class="ref-tile" style="border-left: 3px solid #eab308;">
                <div class="ref-tile-title" style="color:#fde047;">🫙 Glass Bin</div>
                <div class="ref-tile-items">Glass Bottles &amp; Jars</div>
            </div>
            <div class="ref-tile" style="border-left: 3px solid #10b981;">
                <div class="ref-tile-title" style="color:#34d399;">🌱 Compost / Yard (Green)</div>
                <div class="ref-tile-items">Food Organics · Vegetation</div>
            </div>
            <div class="ref-tile" style="border-left: 3px solid #f97316;">
                <div class="ref-tile-title" style="color:#fb923c;">🔌 E-Waste (Orange)</div>
                <div class="ref-tile-items">Keyboard · Mouse · Mobile · PCB · Player · Printer · Microwave · TV · Washing Machine</div>
            </div>
            <div class="ref-tile" style="border-left: 3px solid #ef4444;">
                <div class="ref-tile-title" style="color:#f87171;">⚠️ Hazardous (Red)</div>
                <div class="ref-tile-items">Battery Drop-Off</div>
            </div>
            <div class="ref-tile" style="border-left: 3px solid #8b5cf6;">
                <div class="ref-tile-title" style="color:#a78bfa;">👕 Donation / Trash</div>
                <div class="ref-tile-items">Textile Trash · Miscellaneous Trash</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# 6. Balanced 2-Column Bottom Analytics Row
st.write("")
ana1, ana2 = st.columns([1.2, 0.8], gap="medium")

with ana1:
    st.markdown('<div class="panel-card gsap-reveal">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">📊 Combined Dataset Distribution (11,150 Images · 19 Classes)</div>', unsafe_allow_html=True)

    chart_data = {
        "Category": [
            "Plastic", "Metal", "Paper", "Miscellaneous Trash", "Glass",
            "Food Organics", "Cardboard", "Vegetation", "Mobile", "Washing Machine",
            "Keyboard", "Microwave", "Mouse", "Player", "Battery",
            "PCB", "Television", "Printer", "Textile Trash"
        ],
        "Images": [
            1321, 1190, 900, 892, 820,
            769, 519, 436, 400, 400,
            399, 399, 399, 399, 398,
            398, 398, 395, 318
        ],
        "Color": [
            "#3b82f6", "#3b82f6", "#3b82f6", "#6b7280", "#eab308",
            "#10b981", "#3b82f6", "#10b981", "#f97316", "#f97316",
            "#f97316", "#f97316", "#f97316", "#f97316", "#ef4444",
            "#f97316", "#f97316", "#f97316", "#8b5cf6"
        ]
    }
    df = pd.DataFrame(chart_data)

    fig, ax = plt.subplots(figsize=(9, 4.4))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#0f172a')

    ax.barh(df["Category"][::-1], df["Images"][::-1], color=df["Color"][::-1], height=0.68)
    ax.tick_params(colors='#cbd5e1', labelsize=8.5)
    ax.spines['bottom'].set_color('#334155')
    ax.spines['top'].set_color('none')
    ax.spines['left'].set_color('#334155')
    ax.spines['right'].set_color('none')
    ax.xaxis.grid(True, linestyle='--', alpha=0.15, color='#94a3b8')
    ax.set_axisbelow(True)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with ana2:
    st.markdown('<div class="panel-card gsap-reveal">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">📈 Model Training Curves</div>', unsafe_allow_html=True)
    curves_path = "outputs/training_curves.png"
    if os.path.exists(curves_path):
        st.image(curves_path, caption="ResNet18 · Best Val Acc: 88.97% (Epoch 3)", use_container_width=True)
    else:
        st.info("Run `python src/train.py` to generate training curves.")
    st.markdown('</div>', unsafe_allow_html=True)

# 7. Offline GSAP 3.15.1 Entrance Choreography (scoped & reduced-motion aware)
gsap_js_path = os.path.join(os.path.dirname(__file__), "assets", "gsap", "gsap.min.js")
if os.path.exists(gsap_js_path):
    with open(gsap_js_path, "r", encoding="utf-8") as gf:
        gsap_src = gf.read()
    components.html(f"""
    <script>{gsap_src}</script>
    <script>
    (function() {{
        const parentDoc = window.parent.document;
        const mm = gsap.matchMedia();
        mm.add("(prefers-reduced-motion: no-preference)", () => {{
            const ctx = gsap.context(() => {{
                const targets = parentDoc.querySelectorAll(".gsap-reveal");
                if (targets.length) {{
                    gsap.from(targets, {{
                        y: 18,
                        opacity: 0,
                        duration: 0.6,
                        stagger: 0.08,
                        ease: "power3.out",
                        clearProps: "transform,opacity"
                    }});
                }}
            }}, parentDoc.body);
            return () => ctx.revert();
        }});
    }})();
    </script>
    """, height=0)
