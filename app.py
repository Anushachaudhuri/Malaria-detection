import base64
from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

OUT = Path(__file__).resolve().parent / "results"
st.set_page_config(page_title="Malaria cell study", layout="wide")
st.sidebar.title("Malaria cell study")
page = st.sidebar.radio("Workspace", ["Overview", "Dataset exploration", "Preprocessing",
                                      "CNN architecture", "Performance", "Predict a cell"])
st.sidebar.divider()
st.sidebar.caption("Educational prototype. No clinical validation. For single-cell microscopy crops only.")


def inline_png(data):
    """Carry the figure with the page, including when accessed through a proxy."""
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def cell_png(rgb):
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return inline_png(buffer.getvalue())


def show(name, caption=None):
    if (OUT / f"{name}.png").exists():
        st.image(inline_png((OUT / f"{name}.png").read_bytes()), caption=caption)
    else:
        st.info(f"The {name} figure becomes available after running figures.py.")


@st.cache_resource
def load_model(timestamp):
    from tensorflow import keras
    return keras.models.load_model(OUT / "optimized.keras", compile=False)


def notes():
    path = OUT / "observations.txt"
    return path.read_text(encoding="utf8").splitlines() if path.exists() else [None]*5


if page == "Overview":
    st.title("Malaria detection from blood cell images")
    st.write("Explore how a convolutional neural network learns to classify a single red blood cell from a stained thin smear.")
    a,b,c = st.columns(3)
    a.metric("Published NIH cell crops", "27,558")
    b.metric("Input resolution", "128 × 128")
    c.metric("Cell classes", 2)
    st.subheader("Follow the experiment")
    st.write("Start with Dataset exploration to inspect the cells. Open Performance to see how the two CNNs perform on held-out patients, or Predict a cell to inspect one image.")
    st.image(str(OUT.parent/"workflow.svg"))
    st.caption("Source: NIH National Library of Medicine · Malaria cell images")
elif page == "Dataset exploration":
    st.title(page)
    n = notes()
    a,b = st.columns(2)
    with a:
        show("classes", n[0])
    with b:
        show("dimensions", n[2])
    show("samples", n[1])
    if (OUT/"manifest.csv").exists():
        df = pd.read_csv(OUT/"manifest.csv")
        st.subheader("Patient-disjoint partitions")
        st.dataframe(pd.crosstab(df.split,df.label).rename(columns={0:"Uninfected",1:"Parasitized"}).assign(Patients=df.groupby("split").patient.nunique()))
elif page == "Preprocessing":
    st.title(page)
    n = notes()
    show("preprocessing", n[3])
    show("augmentation", n[4])
    st.caption("Augmentation is enabled during optimized training. Validation, testing and uploaded images follow deterministic preprocessing.")
elif page == "CNN architecture":
    st.title(page)
    st.write("Convolutions learn small patterns. ReLU keeps positive responses. Pooling reduces spatial size, and the dense head combines features into an infection score.")
    variant = st.radio("Model", ["baseline", "optimized"], horizontal=True)
    p = OUT/f"{variant}_summary.txt"
    if p.exists():
        st.code(p.read_text(encoding="utf8"), language=None)
    else:
        st.info("The layer summary is written when training begins.")
elif page == "Performance":
    st.title("Held-out test performance")
    if (OUT/"comparison.csv").exists():
        st.dataframe(pd.read_csv(OUT/"comparison.csv").set_index("model"))
        for name in ["learning","confusion","roc"]:
            show(name)
        for model in ["baseline","optimized"]:
            with st.expander(model.title()+" classification report"):
                st.code((OUT/f"{model}_classification.txt").read_text())
        fit = OUT/"fit_notes.txt"
        if fit.exists():
            st.write(fit.read_text(encoding="utf8"))
        for name in ["correct","incorrect"]:
            if (OUT/f"{name}.png").exists():
                st.subheader(name.title()+" predictions")
                show(name)
    else:
        st.info("Run the training and evaluation steps to populate the comparison.")
else:
    st.title("Predict a cell")
    st.write("Upload one cropped red blood cell from a thin blood smear.")
    file = st.file_uploader("Cell image",type=["png","jpg","jpeg"])
    if file is None and (OUT/"gradcam.png").is_file():
        show("gradcam", "Held-out example and its predicted-class Grad-CAM overlay")
    if file:
        try:
            with Image.open(file) as src:
                rgb = np.asarray(ImageOps.exif_transpose(src).convert("RGB"))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            st.error("This file could not be decoded as an image.")
            st.stop()
        path = OUT/"optimized.keras"
        if not path.exists():
            st.info("Train the optimized model to enable predictions.")
            st.stop()
        from experiment import resize, gradcam
        model = load_model(path.stat().st_mtime_ns)
        img = resize(rgb)
        probability = float(model(img[None],training=False).numpy().item())
        infected = probability >= .5
        confidence = probability if infected else 1-probability
        st.metric("Predicted class", "Malaria-infected (Parasitized)" if infected else "Healthy (Uninfected)")
        st.write(f"Model confidence for this class: **{confidence:.1%}**. This score is uncalibrated.")
        a,b = st.columns(2)
        a.image(cell_png(img),caption="Resized input",width=280)
        b.image(cell_png(gradcam(model,img)),caption="Grad-CAM for the predicted class",width=280)
        st.caption("Warm regions indicate stronger positive influence on the class score. The overlay provides a coarse explanation and cannot identify a parasite with certainty.")

