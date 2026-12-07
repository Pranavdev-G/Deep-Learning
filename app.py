
import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Digital Image Processing Simulator",
    page_icon="🖼️",
    layout="wide"
)

st.title("Digital Image Processing Simulator")
st.write("Upload an image and explore image processing operations.")

# ---------------------------------
# STEP 1: UPLOAD IMAGE
# ---------------------------------

uploaded_file = st.file_uploader(
    "Upload an Image (JPG or PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image using Pillow
    image = Image.open(uploaded_file).convert("RGB")

    # Convert image into NumPy array
    rgb_image = np.array(image)

    # Convert RGB image into Grayscale using OpenCV
    gray_image = cv2.cvtColor(
        rgb_image, cv2.COLOR_RGB2GRAY
    )

    height, width, channels = rgb_image.shape

    # ---------------------------------
    # CREATE FOUR MODULES
    # ---------------------------------

    tab1, tab2, tab3, tab4 = st.tabs([
        "Image Viewer",
        "Bits & Bytes Analyzer",
        "Image Sampling",
        "Image Quantization"
    ])

    # =================================
    # MODULE 1: DIGITAL IMAGE VIEWER
    # =================================

    with tab1:

        st.header("Module 1: Digital Image Viewer")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original RGB Image")
            st.image(
                rgb_image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.subheader("Grayscale Image")
            st.image(
                gray_image,
                caption="Grayscale Image",
                clamp=True,
                use_container_width=True
            )

        st.subheader("Image Information")

        st.write("Width:", width, "pixels")
        st.write("Height:", height, "pixels")
        st.write("Color Channels:", channels)

        # Select pixel position
        st.subheader("Individual Pixel Values")

        x = st.slider(
            "Select X Coordinate",
            0, width - 1, 0
        )

        y = st.slider(
            "Select Y Coordinate",
            0, height - 1, 0
        )

        st.write("RGB Pixel Value:", rgb_image[y, x])
        st.write("Grayscale Pixel Value:", int(gray_image[y, x]))

    # =================================
    # MODULE 2: BITS AND BYTES ANALYZER
    # =================================

    with tab2:

        st.header("Module 2: Bits and Bytes Analyzer")

        total_pixels = width * height

        bits_per_pixel = 24

        memory_bytes = rgb_image.nbytes
        memory_kb = memory_bytes / 1024
        memory_mb = memory_bytes / (1024 * 1024)

        col1, col2, col3 = st.columns(3)

        col1.metric("Image Width", width)
        col2.metric("Image Height", height)
        col3.metric("Total Pixels", total_pixels)

        col1, col2, col3 = st.columns(3)

        col1.metric("Bits Per Pixel", bits_per_pixel)
        col2.metric("Memory in Bytes", memory_bytes)
        col3.metric("Memory in KB", round(memory_kb, 2))

        st.write("Memory in MB:", round(memory_mb, 2), "MB")

        st.info(
            "RGB image uses 24 bits per pixel "
            "(8 bits for Red, 8 bits for Green, 8 bits for Blue)."
        )

        st.subheader("Pixel Analysis")

        px = st.number_input(
            "Enter X Coordinate",
            min_value=0,
            max_value=width - 1,
            value=0
        )

        py = st.number_input(
            "Enter Y Coordinate",
            min_value=0,
            max_value=height - 1,
            value=0
        )

        pixel = rgb_image[int(py), int(px)]

        st.write("Red Value:", int(pixel[0]))
        st.write("Green Value:", int(pixel[1]))
        st.write("Blue Value:", int(pixel[2]))

        st.write("Pixel RGB Value:", pixel.tolist())

    # =================================
    # MODULE 3: IMAGE SAMPLING
    # =================================

    with tab3:

        st.header("Module 3: Image Sampling")

        factor = st.selectbox(
            "Select Sampling Factor",
            [2, 4, 8]
        )

        # Calculate new dimensions
        new_width = max(1, width // factor)
        new_height = max(1, height // factor)

        # Reduce image resolution
        sampled_image = cv2.resize(
            rgb_image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(
                rgb_image,
                use_container_width=True
            )

        with col2:
            st.subheader("Sampled Image")
            st.image(
                sampled_image,
                use_container_width=True
            )

        st.subheader("Sampling Analysis")

        original_pixels = width * height
        sampled_pixels = new_width * new_height

        col1, col2 = st.columns(2)

        col1.metric(
            "Original Dimensions",
            f"{width} × {height}"
        )

        col2.metric(
            "Sampled Dimensions",
            f"{new_width} × {new_height}"
        )

        col1.metric("Original Pixel Count", original_pixels)
        col2.metric("Sampled Pixel Count", sampled_pixels)

        reduction = (
            (1 - sampled_pixels / original_pixels) * 100
        )

        st.write(
            "Pixel Count Reduction:",
            round(reduction, 2),
            "%"
        )

    # =================================
    # MODULE 4: IMAGE QUANTIZATION
    # =================================

    with tab4:

        st.header("Module 4: Image Quantization")

        levels = st.selectbox(
            "Select Intensity Levels",
            [2, 4, 8, 16]
        )

        # Convert grayscale into selected intensity levels
        quantized_image = (
            np.round(
                gray_image / 255 * (levels - 1)
            ) * (255 / (levels - 1))
        ).astype(np.uint8)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Grayscale Image")
            st.image(
                gray_image,
                clamp=True,
                use_container_width=True
            )

        with col2:
            st.subheader("Quantized Image")
            st.image(
                quantized_image,
                clamp=True,
                use_container_width=True
            )

        st.subheader("Quantization Analysis")

        st.write("Original Intensity Levels: 256")
        st.write("Selected Intensity Levels:", levels)

        st.write(
            "Bits Required Per Pixel:",
            int(np.log2(levels))
        )

        st.write(
            "Intensity Levels Reduced By:",
            256 - levels
        )

        # Display intensity histogram
        st.subheader("Intensity Histogram")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(
            gray_image.ravel(),
            bins=256,
            range=(0, 256)
        )

        ax.set_title("Original Grayscale Intensity")
        ax.set_xlabel("Intensity Value")
        ax.set_ylabel("Number of Pixels")

        st.pyplot(fig)
        plt.close(fig)

        st.success(
            "Image quantization completed successfully!"
        )

else:

    st.info("Please upload a JPG or PNG image to start.")

    st.write("The application contains four modules:")
    st.write("1. Digital Image Viewer")
    st.write("2. Bits and Bytes Analyzer")
    st.write("3. Image Sampling")
    st.write("4. Image Quantization")
