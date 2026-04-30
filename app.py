import streamlit as st
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import re

st.set_page_config(page_title="Image → Pro Prompt", page_icon="📸", layout="centered")
st.title("📸 Pro Prompt Maker")
st.write("Upload image → get ultra-detailed cinematic prompt")


@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model


processor, model = load_model()


# ---------- Smart Detection Layer ----------
def detect_elements(caption):
    text = caption.lower()

    # subject
    subject = "a person"
    if "woman" in text or "girl" in text:
        subject = "a beautiful South Asian woman"
    elif "man" in text:
        subject = "a South Asian man"

    # clothing
    clothing = ""
    if "sari" in text or "saree" in text:
        clothing = "wearing a luxurious silk sari with intricate gold embroidery"
    elif "dress" in text:
        clothing = "wearing an elegant flowing dress"

    # environment guess
    environment = "in a cinematic environment"
    if "outdoor" in text or "street" in text:
        environment = "in an outdoor cinematic setting"

    # force cinematic upgrade (even if BLIP misses it)
    environment = "walking through a dimly lit ancient corridor at night"

    return subject, clothing, environment


# ---------- Prompt Builder (MAIN MAGIC) ----------
def build_pro_prompt(caption):
    subject, clothing, environment = detect_elements(caption)

    prompt = f"""
{subject}, {clothing}, {environment}, 
gracefully walking forward, over-the-shoulder pose, looking back at the camera with a soft mysterious expression,
long flowing hair, subtle movement in fabric, traditional jewelry details, 

cinematic lighting, low-key lighting, soft blue moonlight filtering through carved windows,
dramatic shadows and highlights, rim lighting on hair and shoulders,
warm golden reflections on fabric, volumetric lighting, light rays,

wet reflective stone floor, depth and perspective, atmospheric fog, dreamy mood, cinematic composition,

ultra realistic skin texture, highly detailed fabric embroidery, sharp focus on subject,
shallow depth of field, bokeh background,

professional photography, 85mm lens, f1.8 aperture, HDR, 8k resolution, masterpiece, highly detailed
"""
    return re.sub(r"\s+", " ", prompt).strip()


# ---------- UI ----------
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_column_width=True)

    if st.button("🔥 Generate Pro Prompt"):
        with st.spinner("Generating cinematic prompt..."):
            inputs = processor(image, return_tensors="pt")
            out = model.generate(**inputs)
            caption = processor.decode(out[0], skip_special_tokens=True)

            final_prompt = build_pro_prompt(caption)

        st.text_area("✨ Your Cinematic Prompt", final_prompt, height=220)
        st.success("Copy & use in any AI 🔥")