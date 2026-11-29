# Cancer Classification Using Neural Networks

**Submitted by:** Mansi Sheoran  
**Domain:** Artificial Intelligence Internship (October 2026)  
**Organization:** Naviotech Solution Pvt. Ltd.

## Project Overview
This healthcare AI project develops a Deep Learning Neural Network to classify breast tumors as **Benign (Non-Cancerous)** or **Malignant (Cancerous)** using diagnostic cell nucleus measurements from the Breast Cancer Wisconsin Dataset.

## Dataset Information
* **Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset
* **Total Records:** 569 patient samples
* **Input Features:** 30 numerical tumor attributes (Radius, Texture, Perimeter, Area, Smoothness, Compactness, Concavity, Symmetry, Fractal Dimension)
* **Target Classes:** `0` (Malignant) and `1` (Benign)

## Neural Network Architecture
* **Preprocessing:** `StandardScaler` zero-mean, unit-variance normalization
* **Input Layer:** 30 standardized clinical features
* **Hidden Layer 1:** 32 neurons (`ReLU` activation) + `Dropout(0.2)`
* **Hidden Layer 2:** 16 neurons (`ReLU` activation) + `Dropout(0.2)`
* **Output Layer:** 1 neuron (`Sigmoid` activation)
* **Optimizer & Loss:** `Adam` optimizer with `binary_crossentropy`

## Setup & Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the training and evaluation script:
   ```bash
   python cancer_classification.py
   ```

## Repository Contents
* `cancer_classification.py` – Complete Python source code for preprocessing, model training, and metrics evaluation
* `requirements.txt` – Required Python packages
* `Cancer_Classification_Neural_Networks_Presentation-v2.pptx` – 10-slide project presentation
* `Cancer_Classification_Project_Report.docx` – Detailed project documentation
* `README.md` – Repository overview and usage instructions
