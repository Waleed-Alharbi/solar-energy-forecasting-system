# ☀️ Solar Energy Forecasting System

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-LSTM%20%7C%20GRU%20%7C%20CNN--LSTM-orange)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-green)
![Status](https://img.shields.io/badge/Status-Portfolio%20Project-lightgrey)

An AI-based solar energy forecasting system that predicts **Global Horizontal Irradiance (GHI)** using deep learning models and time-series environmental data.

The project is designed to support renewable energy planning by forecasting solar irradiance across multiple time horizons and visualizing model performance through an interactive dashboard.

---

## 🚀 Project Highlights

- 🔮 Forecasts solar irradiance using time-series deep learning models.
- 🧠 Compares **LSTM**, **GRU**, and **CNN-LSTM** architectures.
- ⏱️ Supports multiple forecast horizons: **1 hour**, **3 hours**, and **24 hours**.
- 📊 Includes visual evaluation plots and dashboard screenshots.
- 🛡️ Keeps full datasets and trained models private for safety and data-sharing reasons.

---

## 🎯 What Are We Predicting?

This project predicts **Global Horizontal Irradiance (GHI)**, which represents the amount of solar energy reaching a flat surface.

Higher GHI values usually indicate stronger sunlight and better solar power generation potential.

---

## 🧠 Models Used

| Model | Purpose |
|---|---|
| **LSTM** | Captures long-term time-series patterns. |
| **GRU** | Provides efficient sequence learning with fewer parameters. |
| **CNN-LSTM** | Combines feature extraction with sequential forecasting. |
| **Naive Baseline** | Used as a simple comparison benchmark. |

---

## 🛠️ Technologies Used

- **Python**
- **TensorFlow / Keras**
- **Pandas / NumPy**
- **Scikit-learn**
- **Matplotlib**
- **Streamlit**
- **Time-Series Forecasting**

---

## 📸 Dashboard Preview

### 🏠 Main Dashboard
![Main Dashboard](screenshots/main-dashboard.png)

### 📌 Project Overview
![Project Overview](screenshots/project-overview.png)

### ⚡ Live Forecast
![Live Forecast](screenshots/live-forecast.png)

### ⚙️ Sidebar Controls
![Sidebar Architecture Selection](screenshots/sidebar-architecture.png)
![Sidebar Model Selection](screenshots/sidebar-model-selection.png)
![Sidebar Forecast Horizon Selection](screenshots/sidebar-forecast-horizon.png)

> Note: Dataset table screenshots were intentionally excluded to avoid exposing detailed raw or processed data rows.

---

## 📈 Key Results

| Forecast Horizon | Best Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| **1 hour** | GRU | 17.90 | 38.41 | 0.9891 |
| **3 hours** | GRU | 24.30 | 62.79 | 0.9709 |
| **24 hours** | CNN-LSTM | 33.09 | 76.22 | 0.9571 |

---

## 📂 Project Structure

```text
solar-energy-forecasting-system/
│
├── README.md
├── DATA_PRIVACY.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── preprocessing.py
│   ├── train_lstm.py
│   ├── train_gru.py
│   ├── train_cnn_lstm.py
│   └── evaluate.py
│
├── reports/
│   └── plots/
│       └── evaluation and comparison charts
│
├── screenshots/
│   └── dashboard screenshots without detailed dataset rows
│
├── data/
│   ├── README.md
│   └── sample/
│       ├── README.md
│       └── sample_schema.csv
│
└── models/
    └── README.md
```

---

## 🛡️ Data Privacy & Security

The full dataset is **not included** in this public repository due to size and data-sharing restrictions.

This repository includes only a small **synthetic sample schema** to show the expected data format.

The following are intentionally excluded:

- Full raw datasets
- Full processed datasets
- Trained model files
- Scaler files
- Large generated outputs
- Any private or restricted data

Ignored folders and files are managed through `.gitignore`.

---

## ▶️ How to Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Place your private datasets locally in:

```text
data/raw/
data/processed/
```

Run the pipeline:

```bash
python src/preprocessing.py
python src/train_lstm.py
python src/train_gru.py
python src/train_cnn_lstm.py
python src/evaluate.py
```

---

## 🌱 Future Improvements

- Add automated data updates.
- Deploy the dashboard online.
- Add more weather features.
- Improve model explainability.
- Compare additional forecasting architectures.

---

## 👤 Author

**Waleed Alharbi**  
Information Technology Graduate  
Interested in AI, Machine Learning, Data Analysis, and Software Development.

---

## 📌 Note

This repository is prepared for portfolio and academic demonstration. Full datasets and trained models are kept private unless sharing permission is confirmed.
