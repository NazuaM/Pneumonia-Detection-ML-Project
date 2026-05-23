# Pneumonia Detection in Chest X-Rays: A Comparative Study of ANN and CNN Architectures

An academic machine learning project evaluating the diagnostic capabilities of **Artificial Neural Networks (ANN)** and **Convolutional Neural Networks (CNN)** to detect pneumonia from pediatric chest X-rays.

---

## 📌 Project Overview

Pneumonia is a critical global health issue, causing acute lung inflammation and fluid accumulation. This project implements an automated binary classification system (`Pneumonia` vs. `Normal`) utilizing deep learning frameworks.

Surprisingly, our findings present a performance paradox: **the simpler ANN baseline outperformed the deep sequential CNN in both overall accuracy and clinical sensitivity (Recall).** The project delves heavily into the architectural and data-driven reasons behind this outcome.

## 📊 Dataset Specifications

* **Source:** [Kaggle - Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) by Paul Mooney.
* **Data Origin:** Pediatric patients aged 1–5 years from Guangzhou Women and Children’s Medical Center.
* **Data Quality:** Triaged through a three-stage clinical validation screening process by expert physicians.
* **Class Imbalance Handling:** The dataset features a significant minority class (`Normal`). We counteracted this during model training by applying calculated **Class Weights** to penalize minority misclassifications more heavily.

## ⚙️ Preprocessing Pipeline

To maximize computational efficiency and expose target pathology, raw X-rays underwent the following pipeline:

1. **Grayscale Conversion:** Collapsed redundant 3-channel RGB image structures into a single intensity channel, shrinking input parameter requirements by 66.6%.
2. **Bilinear Downsampling:** Resized inputs uniformly to $150 \times 150$ pixels, creating a manageable $22,500$-feature vector while maintaining critical lung visibility markers.
3. **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Enhanced local image contrast in small tiles. This successfully highlighted fluid and ground-glass opacities against darker healthy lung regions.

---

## 🧠 Model Architectures

### 1. Baseline Artificial Neural Network (ANN)

* **Mechanics:** Flattens the $150 \times 150 \times 1$ image array directly into a 1D vector of 22,500 features.
* **Layers:** Sequential Dense layers driven by Rectified Linear Unit (ReLU) activations, concluding with a single Sigmoid neuron.
* **Behavior:** Acts as a **Global Intensity Detector**, assessing global shifts in lung brightness and tissue density.

### 2. Deep Sequential Convolutional Neural Network (CNN)

* **Parameters:** ~1.26 Million parameters.
* **Backbone:** Built with 5 progressive Convolutional blocks scaling from 32 to 256 filters ($3 \times 3$ kernels).
* **Regularization & Downsampling:** Integrated **Batch Normalization** for training stability, **MaxPooling2D** for shift-invariance, and selective **Dropout layers** (0.1–0.2) to mitigate overfitting.
* **Classification Head:** A Flattening layer feeds into a 128-unit Dense layer, leading to a final binary Sigmoid classifier.

---

## 📈 Experimental Results & Evaluation

The models yielded the following metrics when tested on completely unseen patient data:

| Evaluation Metric | ANN (Baseline Model) | CNN (Proposed Model) |
| --- | --- | --- |
| **Testing Accuracy** | **95.1%** | 89.2% |
| **Recall / Sensitivity (Pneumonia)** | **96.0%** | 85.0% |
| **Precision (Pneumonia)** | 94.0% | **99.0%** |
| **ROC-AUC Score** | **0.991** | 0.987 |

### 🔍 Key Discussion Takeaways

* **The Performance Paradox:** The ANN achieved **96% Recall**, missing only a small subset of infections. Conversely, the CNN yielded a lower **85% Recall**, generating 63 False Negatives.
* **Why the ANN Won:** Backed by CLAHE contrast adjustments, the presence of pneumonia created glaring global brightness shifts. The ANN successfully capitalized on this by counting pixel intensities globally across the image space.
* **Why the CNN Underperformed:** CNNs seek hierarchical local features (complex structures, local edges, specific shapes). Due to the sample size constraints and spatial complexity, the CNN became overly "conservative"—yielding near-perfect Precision (99%) but higher clinical risk due to missed cases.

---

## 🚀 Future Optimizations

To bridge the spatial learning gap of the CNN and lower the False Negative rate, future iterations will focus on **Transfer Learning**. Migrating to pre-trained architectures like **ResNet-50** or **VGG-16** will introduce pre-optimized feature-extraction filters, blending the robust precision of convolutional hierarchies with the high sensitivity shown by our baseline model.

## 🛠️ Tech Stack & Dependencies

* **Language:** Python 3
* **Deep Learning Framework:** TensorFlow / Keras
* **Image Processing:** OpenCV (cv2)
* **Data Science Stack:** NumPy, Scikit-Learn, Matplotlib
