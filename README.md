# Real-Time Sensor Fusion: Development of a Hybrid Camera System for Enhanced Scene Perception using RGB and Infrared Data

**This README is AI generated based on my thesis**

## Abstract

This thesis presents the design and implementation of a real-time sensor fusion system that integrates high-resolution Red-Green-Blue (RGB) imagery with radiometric thermal (LWIR) data to significantly enhance the visual interpretability of thermal scenes. A custom hardware setup was constructed using an i3system TE-Q2 thermal camera and a Logitech C270 HD webcam, aligned in parallel to minimize parallax errors. To process the heterogeneous, asynchronous data streams, a robust, multi-threaded C++ application was developed utilizing OpenCV. The system employs homography-based image registration and features four distinct fusion modes: weighted alpha-blending, threshold-based thermal masking, a high-definition texture mode (inspired by MSX technology), and an edge-preserving guided filter mode. Evaluation results demonstrate that the system achieves real-time performance (30–35 FPS) on standard hardware without relying on dedicated GPUs. It successfully improves spatial orientation, object detection, and anomaly recognition across various domains, including building thermography and electronics inspection.

## Images

**Thermal Image**

![Thermal](images/thermal.png)

**RGB Image**

![RGB](images/rgb.png)

**Blend Mode**

![Blend Mode](images/blend.png)


**Threshhold Mode**

![Threshhold Mode](images/threshhold.png)


**High Texture Mode (MSX style)**

![High-Texture](images/high_resolution_texture.png)


**Guided Filter Mode**

![Guided Filter](images/guided_filter.png)


---

## 1. Core Objectives and Motivation

Thermal cameras provide critical insights by visualizing infrared radiation (heat signatures) invisible to the human eye, enabling applications like night vision and thermal anomaly detection. However, they suffer from low spatial resolution and a lack of texture information, making it difficult for users to contextualize the thermal data within a physical environment. 
This thesis addresses this "interpretability gap" by developing a hybrid camera system that fuses visible light (RGB) with thermal data at the pixel level. The objective is to retain the rich structural details of the RGB spectrum while accurately overlaying radiometric temperature data in real time.

## 2. Methodology

### Hardware Setup
The system uses a cost-effective, dual-sensor architecture:
*   **Thermal Sensor:** i3system TE-Q2 (384×288 resolution, 8–14 µm LWIR, radiometric 16-bit output).
*   **RGB Sensor:** Logitech C270 HD (1280×720 resolution).
*   **Mounting:** The cameras are mounted on a rigid, parallel-axis platform with a 4 cm baseline to minimize stereoscopic parallax.

### Software Architecture
The software is built in **C++17** and relies heavily on **OpenCV** for image processing. A multi-threaded architecture allows for asynchronous image acquisition, decoupling the different frame rates of the two cameras (9 FPS for thermal vs. 30 FPS for RGB) to maintain a smooth output stream. To prevent the "flickering" effect caused by the dynamic scaling of radiometric thermal data, an Exponential Moving Average (EMA) is applied for temporal normalization.

### Image Registration
Because of the fundamental modality gap between reflected light (RGB) and emitted radiation (Thermal), automated feature-matching algorithms like SIFT and deep-learning approaches like LoFTR proved unreliable in natural scenes. Consequently, the system utilizes a robust **manual homography-based calibration** (via 4-point or bounding-box selection) to calculate the perspective transformation required to align the thermal image to the RGB coordinate system.

### Fusion Modes
The system implements four dynamic fusion strategies to cater to different application scenarios:
1.  **Normal Mode (Alpha-Blending):** A straightforward, weighted linear combination of both modalities.
2.  **Threshold Mode:** Selectively overlays thermal data only when pixels exceed a user-defined temperature threshold, ideal for anomaly detection without obscuring the background.
3.  **High-Definition Texture Mode:** Inspired by FLIR's MSX technology, this mode substitutes the Value (V) channel in the HSV color space of the thermal image with the RGB grayscale luminance. This injects sharp structural details (like text and edges) into the thermal representation.
4.  **Guided Filter Mode:** Uses the RGB image as a guidance map to apply edge-preserving smoothing to the thermal image, effectively suppressing inherent thermal sensor noise while maintaining sharp structural boundaries.

## 3. Key Findings and Limitations

*   **Performance:** The system is highly efficient, achieving 30 to 35 frames per second and low fusion latencies (approx. 6–13 ms depending on the mode) on standard desktop hardware (Intel Core i7, no dedicated GPU required).
*   **Registration Limitations:** Due to the physical baseline between the sensors, parallax errors occur for objects that fall outside the specific depth distance the system was calibrated for. The system is therefore best suited for scenes with moderate depth variation (e.g., building facades or fixed-distance inspections).
*   **AI-Enhancement:** An experimental ONNX-based neural network enhancement pipeline was integrated. However, applying super-resolution and denoising models trained purely on RGB data to thermal data resulted in visual artifacts, highlighting the need for modality-specific training datasets in future research. 

Ultimately, the thesis proves that high-quality, real-time RGB-Thermal sensor fusion can be achieved using accessible hardware and classical computer vision techniques, yielding a highly practical tool for research and industrial applications.
