# AI-Based Rockfall Prediction & Alert System for Open-Pit Mines

> Presented at the **3rd International Conference on Advances in Engineering and Medical Sciences (ICAEMS 2026)**

## Overview

This project presents a **multimodal AI-based rockfall risk prediction system** designed for open-pit mining environments. It combines environmental sensor data and terrain image analysis to estimate potential rockfall risk levels.

The system integrates:

- A **Random Forest Classifier** for environmental risk prediction.
- A **Convolutional Neural Network (CNN)** for terrain image classification.
- A **Probability-Based Weighted Late Fusion** technique to combine the predictions from both models.

A **Streamlit dashboard** provides an interactive interface for entering environmental parameters, uploading slope images, viewing risk probabilities, and monitoring prediction history.

## Features

- Random Forest-based environmental risk prediction.
- CNN-based terrain image classification.
- 40:60 probability-based weighted late fusion.
- Interactive Streamlit dashboard.
- Environmental parameter inputs.
- Slope image upload and analysis.
- Risk probability visualization.
- Prediction history.
- Risk trend visualization.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Deep Learning:** TensorFlow, Keras
- **Web Application:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Model Persistence:** Joblib
- **Image Processing:** Pillow
- **Visualization:** Plotly

## System Architecture and Workflow

The system uses two prediction models whose outputs are combined through weighted late fusion.

```text
          Environmental Sensor Inputs
                     |
                     v
              Random Forest
                Classifier
                     |
                     v
             Sensor Probabilities
                     |
                     | 40%
                     |
                     +------------------+
                                        |
                                        v
                              Weighted Late Fusion
                                        |
                                        v
                               Final Risk Prediction
                                        ^
                                        |
                     +------------------+
                     |
                     | 60%
                     |
              CNN Probabilities
                     ^
                     |
                CNN Model
                     ^
                     |
              Uploaded Slope Image

                                        |
                                        v
                              Streamlit Dashboard
```

### 1. Environmental Risk Prediction

The Random Forest model analyzes environmental parameters to predict four risk categories:

- Low
- Moderate
- High
- Very High

Input parameters:

- Temperature (°C)
- Humidity (%)
- Precipitation (mm)
- Soil Moisture (%)
- Elevation (m)

The training pipeline uses feature scaling and SMOTE to address class imbalance.

### 2. Terrain Image Classification

A custom CNN model analyzes uploaded slope or terrain images.

The CNN consists of convolutional layers, max-pooling layers, a flattening layer, and fully connected layers.

It classifies images into three categories:

- High
- Low
- Moderate

### 3. Probability-Based Weighted Late Fusion

The predictions from the environmental model and image model are combined using weighted late fusion.

- Environmental sensor model weight: **0.4 (40%)**
- CNN image model weight: **0.6 (60%)**

The combined probabilities are used to determine the final risk category.

**Note:** The CNN currently supports three classes, whereas the Random Forest model supports four classes. The current implementation assigns zero CNN probability to the Very High category. The CNN class ordering also assumes alphabetical directory ordering from the original training dataset.

## Project Structure

```text
AI-Based-Rockfall-Prediction-and-Alert-System/
│
├── app.py
├── train_tabular.py
├── README.md
│
├── data/
│   └── landslide_tabular.csv
│
├── models/
│   ├── tabular_model.pkl
│   ├── scaler.pkl
│   └── cnn_image_model.h5
│
├── notebooks/
│   └── image_model.ipynb
│
├── docs/
│   └── AI-Based Rockfall Prediction & Alert System for Open-Pit Mines Journal.docx
│
└── screenshots/
    ├── Screenshot 2026-07-08 001733.png
    └── Screenshot 2026-07-08 001813.png
```

## Dataset

### Environmental Dataset

The tabular dataset contains environmental parameters used to train the Random Forest classifier.

Features include:

- Temperature
- Humidity
- Precipitation
- Soil Moisture
- Elevation

Target classes:

- Low
- Moderate
- High
- Very High

### Image Dataset

The CNN was trained using a publicly available terrain image dataset obtained from Kaggle.

The image dataset contains three classification categories:

- Low
- Moderate
- High

**Dataset availability:** The original image training dataset is not included in this repository. The trained CNN model is provided for inference, so users can upload images and obtain predictions without downloading the original training dataset.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the Project Directory

```bash
cd AI-Based-Rockfall-Prediction-and-Alert-System
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Results

The system provides risk predictions using environmental data alone or a combination of environmental data and an uploaded terrain image.

The final prediction identifies one of four environmental risk categories:

- Low
- Moderate
- High
- Very High

The dashboard also displays prediction probabilities, maintains prediction history during the application session, and visualizes risk trends.

## Research Publication

**Paper Title:**  
AI-Based Rockfall Prediction & Alert System for Open-Pit Mines

**Conference:**  
3rd International Conference on Advances in Engineering and Medical Sciences (ICAEMS 2026)

## Future Enhancements

- Unified multimodal training dataset.
- Real-time IoT sensor integration.
- Adaptive weighted fusion techniques.
- Explainable AI (XAI) for model interpretability.
- GIS-based risk visualization.
- Improved classification and early-warning mechanisms.

## Authors

- Abhishek Jadhav
- Vaibhav Datar
- Shreya Hakke
- Advait Mane

**Department of Computer Science**  
DKTE's Textile & Engineering Institute, Ichalkaranji.

---

If you find this project interesting, consider giving this repository a ⭐.
