import base64
import io
import json
import os
import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
from torchvision import models, transforms

# Resolve project root cleanly regardless of cwd
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEB_DIR = os.path.join(ROOT_DIR, "web")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_waste_model.pth")
CLASSES_PATH = os.path.join(ROOT_DIR, "models", "class_names.json")

DEFAULT_CLASS_NAMES = [
    "Battery", "Cardboard", "Food Organics", "Glass", "Keyboard",
    "Metal", "Microwave", "Miscellaneous Trash", "Mobile", "Mouse",
    "PCB", "Paper", "Plastic", "Player", "Printer",
    "Television", "Textile Trash", "Vegetation", "Washing Machine",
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
        "compostable": False,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Flatten boxes completely to save space.",
            "Remove all packaging tape, plastic straps, and bubble wrap.",
            "Keep clean and dry; greasy pizza boxes go in compost/trash.",
        ],
        "impact": "Recycling 1 ton of cardboard saves 46 gallons of oil and 9 cubic yards of landfill space.",
    },
    "food organics": {
        "title": "Food Organics",
        "recyclable": True,
        "compostable": True,
        "bin": "Compost Bin (Green)",
        "color": "#10b981",
        "instructions": [
            "Place fruit skins, vegetable scraps, leftover meals, and tea bags here.",
            "Remove plastic stickers, wraps, and metal twist ties.",
            "Paper towels soiled with food are compostable.",
        ],
        "impact": "Composting creates nutrient-rich soil and reduces landfill methane emissions.",
    },
    "glass": {
        "title": "Glass Bottles & Jars",
        "recyclable": True,
        "compostable": False,
        "bin": "Glass / Recycle Bin (Yellow)",
        "color": "#eab308",
        "instructions": [
            "Empty and rinse all glass containers.",
            "Remove metal caps and rings (recycle separately).",
            "Do not mix drinking glasses, mirrors, or Pyrex.",
        ],
        "impact": "Glass is 100% recyclable endlessly without loss of quality.",
    },
    "metal": {
        "title": "Metal & Cans",
        "recyclable": True,
        "compostable": False,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Rinse out aluminum soda cans and steel food cans.",
            "Crumple clean foil into a fist-sized ball.",
            "Paper labels on cans do not need to be removed.",
        ],
        "impact": "Recycled aluminum uses 95% less energy than producing from raw ore.",
    },
    "miscellaneous trash": {
        "title": "General Trash / Landfill",
        "recyclable": False,
        "compostable": False,
        "bin": "Landfill Bin (Gray/Black)",
        "color": "#6b7280",
        "instructions": [
            "For non-recyclables like chip bags, diapers, wipes, and Styrofoam.",
            "Keep items dry and bag securely.",
            "Aim to reduce single-use items in this stream.",
        ],
        "impact": "Landfill waste stays buried for centuries—minimizing this bin is the goal.",
    },
    "paper": {
        "title": "Mixed Paper",
        "recyclable": True,
        "compostable": False,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Includes clean mail, notebooks, flyers, and paper bags.",
            "Bag shredded paper in a paper bag before recycling.",
            "Keep paper clean and dry; wet paper cannot be recycled.",
        ],
        "impact": "Recycling 1 ton of paper saves 17 trees and 7,000 gallons of water.",
    },
    "plastic": {
        "title": "Recyclable Plastics",
        "recyclable": True,
        "compostable": False,
        "bin": "Recycle Bin (Blue)",
        "color": "#3b82f6",
        "instructions": [
            "Includes plastic bottles, jugs, and tubs (#1 and #2).",
            "Rinse thoroughly and crush bottles to save space.",
            "Soft plastic bags go to store drop-offs, not curbside.",
        ],
        "impact": "Plastic takes up to 500 years to decompose—recycling protects oceans.",
    },
    "textile trash": {
        "title": "Textile Trash / Clothing",
        "recyclable": False,
        "compostable": False,
        "bin": "Donation / Fabric Recycling",
        "color": "#8b5cf6",
        "instructions": [
            "Donate wearable clothing and shoes to charity.",
            "Cut unwearable fabric into cleaning rags.",
            "Use municipal fabric recycling drop-offs.",
        ],
        "impact": "Nearly 85% of textiles end up in landfills—repurposing prevents waste.",
    },
    "vegetation": {
        "title": "Yard Waste / Vegetation",
        "recyclable": True,
        "compostable": True,
        "bin": "Yard Waste Bin (Green)",
        "color": "#10b981",
        "instructions": [
            "Includes leaves, grass clippings, twigs, and weeds.",
            "No rocks, soil, plastic bags, or treated wood.",
            "Place loose or in paper yard bags.",
        ],
        "impact": "Yard waste is composted into high-quality mulch for parks and farms.",
    },
    "battery": {
        "title": "Battery (Hazardous E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "Battery / E-Waste Drop-Off (Red)",
        "color": "#ef4444",
        "instructions": [
            "NEVER throw batteries in regular trash or curbside recycling.",
            "Tape terminals of lithium-ion and 9V batteries.",
            "Drop off at certified battery or e-waste collection points.",
        ],
        "impact": "Prevents toxic heavy metals from contaminating soil and groundwater.",
    },
    "keyboard": {
        "title": "Keyboard (E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove batteries if wireless.",
            "Bundle attached cables neatly.",
            "Take to a certified e-waste collection center.",
        ],
        "impact": "Recovers reusable plastics, copper, and circuit metals.",
    },
    "microwave": {
        "title": "Microwave (Appliance E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "Appliance / E-Waste (Orange)",
        "color": "#f97316",
        "instructions": [
            "Unplug and remove the glass turntable.",
            "Do not place in curbside bins.",
            "Use municipal bulk appliance or e-waste pickup.",
        ],
        "impact": "Recovers steel, aluminum, and copper components.",
    },
    "mobile": {
        "title": "Mobile Phone (E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Back up data and perform a factory reset.",
            "Remove SIM and memory cards.",
            "Use a phone take-back or certified e-waste bin.",
        ],
        "impact": "1 million recycled phones recover ~75 lbs of gold and 35,000 lbs of copper.",
    },
    "mouse": {
        "title": "Computer Mouse (E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove batteries if wireless.",
            "Coil USB cables if wired.",
            "Drop off at an e-waste recycling site.",
        ],
        "impact": "Keeps small electronics and plastics out of landfills.",
    },
    "pcb": {
        "title": "Circuit Board / PCB (E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Handle carefully and keep dry.",
            "Do not throw in regular household trash.",
            "Deliver to certified electronics recyclers.",
        ],
        "impact": "PCBs contain gold, silver, and copper alongside lead.",
    },
    "player": {
        "title": "Media Player (E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove discs, tapes, or batteries.",
            "Bundle power cords if available.",
            "Drop off at an e-waste facility.",
        ],
        "impact": "Recovers metals and keeps electronics out of landfills.",
    },
    "printer": {
        "title": "Printer (E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "E-Waste Recycle (Orange)",
        "color": "#f97316",
        "instructions": [
            "Remove ink or toner cartridges and recycle separately.",
            "Clear stored print data if applicable.",
            "Take to an office supply store or e-waste drop-off.",
        ],
        "impact": "Prevents toner contamination and recovers plastics and motors.",
    },
    "television": {
        "title": "Television (E-Waste)",
        "recyclable": True,
        "compostable": False,
        "bin": "Appliance / E-Waste (Orange)",
        "color": "#f97316",
        "instructions": [
            "Do not break the screen glass.",
            "Remove remote batteries separately.",
            "Schedule certified e-waste pickup or drop-off.",
        ],
        "impact": "Screens can contain lead or mercury; recycling keeps them safe.",
    },
    "washing machine": {
        "title": "Washing Machine (Appliance)",
        "recyclable": True,
        "compostable": False,
        "bin": "Appliance / E-Waste (Orange)",
        "color": "#f97316",
        "instructions": [
            "Disconnect water and power safely.",
            "Donate if still working.",
            "Use bulk appliance recycling pickup.",
        ],
        "impact": "Large appliances are primarily steel and almost completely recyclable.",
    },
}

DATASET_DISTRIBUTION = [
    {"category": "Plastic", "count": 1321, "color": "#3b82f6"},
    {"category": "Metal", "count": 1190, "color": "#3b82f6"},
    {"category": "Paper", "count": 900, "color": "#3b82f6"},
    {"category": "Miscellaneous Trash", "count": 892, "color": "#6b7280"},
    {"category": "Glass", "count": 820, "color": "#eab308"},
    {"category": "Food Organics", "count": 769, "color": "#10b981"},
    {"category": "Cardboard", "count": 519, "color": "#3b82f6"},
    {"category": "Vegetation", "count": 436, "color": "#10b981"},
    {"category": "Mobile", "count": 400, "color": "#f97316"},
    {"category": "Washing Machine", "count": 400, "color": "#f97316"},
    {"category": "Keyboard", "count": 399, "color": "#f97316"},
    {"category": "Microwave", "count": 399, "color": "#f97316"},
    {"category": "Mouse", "count": 399, "color": "#f97316"},
    {"category": "Player", "count": 399, "color": "#f97316"},
    {"category": "Battery", "count": 398, "color": "#ef4444"},
    {"category": "PCB", "count": 398, "color": "#f97316"},
    {"category": "Television", "count": 398, "color": "#f97316"},
    {"category": "Printer", "count": 395, "color": "#f97316"},
    {"category": "Textile Trash", "count": 318, "color": "#8b5cf6"},
]

transform_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
model_status = "Sandbox Mode"

if os.path.exists(MODEL_PATH):
    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model = model.to(device)
        model.eval()
        model_status = "Trained ResNet18 Weights"
    except Exception as e:
        model = None
        model_status = f"Load Error: {e}"

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="")


@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/outputs/<path:filename>")
def serve_outputs(filename):
    return send_from_directory(OUTPUTS_DIR, filename)


@app.route("/api/stats")
def api_stats():
    return jsonify({
        "model_loaded": model is not None,
        "status": model_status,
        "device": str(device).upper(),
        "num_classes": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "total_images": sum(item["count"] for item in DATASET_DISTRIBUTION),
        "distribution": DATASET_DISTRIBUTION,
        "has_training_curves": os.path.exists(os.path.join(OUTPUTS_DIR, "training_curves.png")),
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    img = None
    if "image" in request.files:
        img = Image.open(request.files["image"].stream).convert("RGB")
    elif request.is_json and "image_base64" in request.json:
        data_url = request.json["image_base64"]
        if "," in data_url:
            data_url = data_url.split(",", 1)[1]
        img_bytes = base64.b64decode(data_url)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    if img is None:
        return jsonify({"error": "No image provided"}), 400

    if model is not None:
        tensor = transform_pipeline(img).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            top_probs, top_idxs = torch.topk(probs, k=min(3, len(CLASS_NAMES)))
            top_predictions = [
                {
                    "class": CLASS_NAMES[idx.item()],
                    "confidence": round(prob.item() * 100, 2),
                }
                for prob, idx in zip(top_probs, top_idxs)
            ]
            pred_key = CLASS_NAMES[top_idxs[0].item()].lower()
            confidence = round(top_probs[0].item() * 100, 2)
    else:
        return jsonify({"error": "Model weights not loaded"}), 503

    meta = WASTE_METADATA.get(pred_key, WASTE_METADATA["miscellaneous trash"])
    return jsonify({
        "class": pred_key,
        "confidence": confidence,
        "meta": meta,
        "top3": top_predictions,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
