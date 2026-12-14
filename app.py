import streamlit as st
from PIL import Image

from predict import load_model, model_exists, predict
from utils import load_info, pretty_name

st.set_page_config(page_title="Skin Disease Detector", page_icon="🩺", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


st.title("🩺 Skin Disease Detector")
st.write("Upload a clear, well-lit photo of the affected skin and the AI will suggest "
         "what it might be, with information about it.")

st.warning("**Medical disclaimer:** This tool is for education only and is NOT a medical "
           "diagnosis. It can be wrong. Please see a doctor or dermatologist for any skin "
           "concern, especially if a spot is changing, bleeding, painful or spreading.")

if not model_exists():
    st.error("The model has not been trained yet. Run `python train.py` first.")
    st.stop()

model, classes = get_model()
info = load_info()

tab_upload, tab_camera = st.tabs(["📁 Upload a photo", "📷 Take a photo"])
with tab_upload:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
with tab_camera:
    camera = st.camera_input("Take a picture of the skin area")

source = uploaded or camera

if source is not None:
    image = Image.open(source)
    st.image(image, caption="Your photo", use_container_width=True)

    with st.spinner("Analysing..."):
        results = predict(model, classes, image, top_k=3)

    best_name, best_prob = results[0]
    st.subheader(f"Most likely: {pretty_name(best_name)}")
    st.progress(best_prob, text=f"Confidence: {best_prob * 100:.1f}%")

    if best_prob < 0.5:
        st.info("The AI is not very sure about this photo. Try a clearer, closer, "
                "well-lit picture, and please consult a doctor.")

    with st.expander("Other possibilities"):
        for name, prob in results[1:]:
            st.write(f"**{pretty_name(name)}**: {prob * 100:.1f}%")

    details = info.get(best_name)
    if details:
        st.markdown("### 📖 About this condition")
        st.write(details.get("description", ""))
        st.markdown("### 🔍 What causes it")
        st.write(details.get("causes", ""))
        st.markdown("### 💊 What to do / treatment")
        st.write(details.get("treatment", ""))
    else:
        st.info("No detailed information has been added for this condition yet.")

    st.caption("Remember: this is not a diagnosis. Consult a healthcare professional.")