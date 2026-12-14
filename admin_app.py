import io
import re
import uuid
import zipfile
from pathlib import Path

import streamlit as st
from PIL import Image

from training import DATA_DIR, train_model
from utils import load_info, pretty_name, save_info

st.set_page_config(page_title="Admin Portal", page_icon="🔒", layout="wide")
st.title("🔒 Admin Portal (private)")
st.caption("Run this only on your own computer. Do not deploy it publicly.")

IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def clean_folder_name(name):
    name = re.sub(r"\s+", "_", name.strip())
    return re.sub(r"[^A-Za-z0-9_\-]", "", name)


def save_images(folder_name, files):
    """Save uploaded images (or a zip of images) into data/train/<folder_name>/."""
    target = DATA_DIR / folder_name
    target.mkdir(parents=True, exist_ok=True)
    saved = skipped = 0

    def store(raw_bytes):
        nonlocal saved, skipped
        try:
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            img.save(target / f"{uuid.uuid4().hex}.jpg", "JPEG", quality=92)
            saved += 1
        except Exception:
            skipped += 1

    for f in files:
        if f.name.lower().endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                for member in z.namelist():
                    if Path(member).suffix.lower() in IMAGE_EXT:
                        store(z.read(member))
        else:
            store(f.read())
    return saved, skipped


def count_images(folder):
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


info = load_info()
existing = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir()) if DATA_DIR.exists() else []

tab_new, tab_more, tab_edit, tab_train = st.tabs(
    ["➕ Add new disease", "🖼️ Add images to existing", "✏️ Edit info", "🧠 Retrain model"]
)

# ---------- Add new disease ----------
with tab_new:
    st.subheader("Add a new disease")
    name = st.text_input("Disease name (e.g. Vitiligo)")
    description = st.text_area("Short description")
    causes = st.text_area("What causes it")
    treatment = st.text_area("What to do / treatment")
    files = st.file_uploader("Upload images (many images, or one .zip of images)",
                             type=["jpg", "jpeg", "png", "zip"],
                             accept_multiple_files=True, key="new_files")
    st.caption("Tip: aim for at least 100 varied images per disease (300+ is much better).")

    if st.button("Save new disease"):
        folder = clean_folder_name(name)
        if not folder:
            st.error("Please enter a disease name.")
        elif folder in existing:
            st.error("That disease already exists. Use the 'Add images to existing' tab.")
        elif not files:
            st.error("Please upload some images.")
        else:
            saved, skipped = save_images(folder, files)
            info[folder] = {"description": description, "causes": causes,
                            "treatment": treatment}
            save_info(info)
            st.success(f"Saved {saved} images (skipped {skipped} unreadable files) and "
                       f"added '{pretty_name(folder)}'. Now go to the Retrain tab.")

# ---------- Add images to existing ----------
with tab_more:
    st.subheader("Add more images to an existing disease")
    if not existing:
        st.info("No diseases found yet.")
    else:
        choice = st.selectbox("Disease", existing,
                              format_func=lambda n: f"{pretty_name(n)} "
                                                    f"({count_images(DATA_DIR / n)} images)")
        more_files = st.file_uploader("Upload images or a .zip",
                                      type=["jpg", "jpeg", "png", "zip"],
                                      accept_multiple_files=True, key="more_files")
        if st.button("Add images"):
            if not more_files:
                st.error("Please upload some images.")
            else:
                saved, skipped = save_images(choice, more_files)
                st.success(f"Added {saved} images (skipped {skipped}). "
                           "Now go to the Retrain tab.")

# ---------- Edit info ----------
with tab_edit:
    st.subheader("Edit disease information")
    if not existing:
        st.info("No diseases found yet.")
    else:
        pick = st.selectbox("Disease to edit", existing, format_func=pretty_name,
                            key="edit_pick")
        current = info.get(pick, {})
        d = st.text_area("Description", current.get("description", ""), key=f"d_{pick}")
        c = st.text_area("Causes", current.get("causes", ""), key=f"c_{pick}")
        t = st.text_area("Treatment", current.get("treatment", ""), key=f"t_{pick}")
        if st.button("Save changes"):
            info[pick] = {"description": d, "causes": c, "treatment": t}
            save_info(info)
            st.success("Saved.")

# ---------- Retrain ----------
with tab_train:
    st.subheader("Retrain the model")
    st.write("Training uses ALL images in `data/train`. It can take a long time on a CPU. "
             "Keep this page open until it finishes.")
    epochs = st.slider("Epochs (more = better but slower)", 2, 15, 6)
    max_per_class = st.slider("Max images per disease", 100, 3000, 1500, step=100)

    if st.button("Start training"):
        log_box = st.empty()
        lines = []

        def show(msg):
            lines.append(str(msg))
            log_box.code("\n".join(lines[-15:]))

        try:
            acc = train_model(epochs=epochs, max_per_class=max_per_class,
                              progress_callback=show)
            st.success(f"Done! Best validation accuracy: {acc * 100:.1f}%. "
                       "Restart the public app to use the new model.")
        except Exception as e:
            st.error(f"Training failed: {e}")