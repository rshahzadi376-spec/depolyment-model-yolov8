
import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
import yaml
from ultralytics import YOLO


# Page Configuration
st.set_page_config(
    page_title="YOLOv8 Traffic Object Detection",
    page_icon="🚗",
    layout="wide"
)

st.title("Traffic Road Object Detection with YOLOv8")
st.write("Upload an image to detect cars and other road objects.")


# Load YOLOv8 Model
@st.cache_resource
def load_model():

    model_path = Path("best.pt")

    if not model_path.exists():
        st.error("Model file best.pt not found!")
        return None

    try:
        model = YOLO(str(model_path))
        return model

    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None


# Load Class Names
@st.cache_data
def load_class_names():

    data_yaml_path = Path("data.yaml")

    if not data_yaml_path.exists():
        return {}

    try:
        with open(data_yaml_path, "r") as file:
            data_config = yaml.safe_load(file)

        names = data_config.get("names", [])

        if isinstance(names, dict):
            return {int(k): v for k, v in names.items()}

        return {i: name for i, name in enumerate(names)}

    except Exception:
        return {}


model = load_model()
class_names = load_class_names()

if model is None:
    st.stop()


# Image Upload Section
st.subheader("Upload Traffic Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    key="traffic_image"
)


if uploaded_file is not None:

    try:

        # Read Image
        image = Image.open(uploaded_file).convert("RGB")

        st.success("Image uploaded successfully!")

        # Display Original Image
        st.subheader("Original Image")

        st.image(
            image,
            caption="Uploaded Traffic Image",
            use_container_width=True
        )

        # Convert Image to NumPy
        img_np = np.array(image)

        # Detection Button
        if st.button("Detect Objects", type="primary"):

            with st.spinner("Detecting road objects..."):

                # YOLOv8 Prediction
                results = model.predict(
                    source=img_np,
                    conf=0.25,
                    iou=0.7,
                    verbose=False
                )

                # Process Results
                for result in results:

                    # Get Annotated Image
                    annotated_img = result.plot()

                    # Display Detection Result
                    st.subheader("Detection Results")

                    st.image(
                        annotated_img,
                        caption="YOLOv8 Detection Output",
                        use_container_width=True
                    )

                    # Object Information
                    if len(result.boxes) > 0:

                        st.success(
                            f"Total objects detected: {len(result.boxes)}"
                        )

                        st.subheader("Detected Objects Details")

                        for box in result.boxes:

                            class_id = int(box.cls[0])
                            confidence = float(box.conf[0])

                            bbox = (
                                box.xyxy[0]
                                .cpu()
                                .numpy()
                                .astype(int)
                            )

                            label = class_names.get(
                                class_id,
                                model.names.get(
                                    class_id,
                                    f"Class {class_id}"
                                )
                            )

                            st.write(
                                f"**Object:** {label}"
                            )

                            st.write(
                                f"**Confidence:** {confidence:.2%}"
                            )

                            st.write(
                                f"**Coordinates:** {bbox.tolist()}"
                            )

                            st.divider()

                    else:

                        st.warning("No objects detected in this image.")

    except Exception as e:

        st.error(f"Image processing error: {e}")

else:

    st.info("Please upload an image to start detection.")


