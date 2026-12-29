"""Test screen for the API.   Start the API first, then:   python -m streamlit run streamlit_app.py"""
import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")
API = (os.getenv("API_URL") or "http://localhost:8000").rstrip("/")
HEADERS = {"X-API-Key": os.getenv("API_KEY", "")}
st.set_page_config(page_title="OUTAPES", layout="wide")
st.title("OUTAPES")

try:
    r = requests.get(f"{API}/options", headers=HEADERS, timeout=10)
    r.raise_for_status()
    opt = r.json()
except requests.RequestException:
    st.error(f"The API isn't answering at {API}. Start it with: python -m uvicorn api:app --port 8000")
    st.stop()

START = dict(height_cm=171, weight_kg=70, neck_cm=38, shoulder_width_cm=44, chest_cm=96, waist_cm=82, hips_cm=95,
             arm_length_cm=60, inseam_cm=78, pant_waist_inches=32, shoe_size_uk=8)
SIZES = ["XS", "S", "M", "L", "XL", "XXL"]


def pick(label, name, order=None):
    values = opt[name]
    return st.selectbox(label, sorted(values, key=order.index) if order else values)


with st.sidebar.form("customer"):
    gender, occasion = pick("Gender", "gender"), pick("Occasion", "occasion")
    st.subheader("Appearance")
    undertone = pick("Undertone", "undertone")
    skin = pick("Skin tone", "skin_tone_name", ["Light", "Light-Medium", "Medium", "Medium-Deep", "Deep"])
    contrast = pick("Contrast", "contrast_level", ["Low", "Medium", "High"])
    hair, eyes = pick("Hair", "hair_color_name"), pick("Eyes", "eye_color_name")
    st.subheader("Body")
    shape, fit = pick("Body shape", "body_shape"), pick("Fit preference", "fit_preference")
    size = pick("Shirt size", "shirt_size", SIZES)
    m = {k: st.number_input(k.replace("_", " ").capitalize(), lo, hi, START[k]) for k, (lo, hi) in opt["measurement_ranges"].items()}
    go = st.form_submit_button("Get 5 outfits", type="primary")

if not go:
    st.info("Fill in the customer on the left, then press Get 5 outfits.")
    st.stop()

customer = {"body": {"gender": gender, "body_shape": shape, "shirt_size": size, "fit_preference": fit, **m},
            "appearance": {"skin_tone": {"name": skin}, "undertone": undertone, "contrast_level": contrast,
                           "hair_color": {"name": hair}, "eye_color": {"name": eyes}},
            "occasion": {"primary_occasion": occasion}}
try:
    r = requests.post(f"{API}/recommend", json=customer, headers=HEADERS, timeout=60)
except requests.RequestException:
    st.error("The API stopped answering.")
    st.stop()
if r.status_code != 200:
    st.error(r.json().get("detail", "Something went wrong"))
    st.stop()
data = r.json()
if data["products"] != "ok":
    st.warning("Products are off. Run: python check_setup.py")
for o in data["recommendations"]:
    st.subheader(f"Outfit {o['rank']}")
    parts = [o[k] for k in ("topwear", "full_outfit", "bottomwear", "layer", "outerwear") if o[k]]
    for col, g in zip(st.columns(4), parts):
        with col:
            st.markdown(f"<div style='height:14px;border-radius:4px;background:{g['color']['hex']}'></div>", unsafe_allow_html=True)
            st.markdown(f"**{g['color']['name']} {g['subcategory']}**  \n{g['fit']}, size {g['size']}")