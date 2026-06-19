# Solar Energy Forecasting System

An AI-based solar energy forecasting system that predicts Global Horizontal Irradiance (GHI) using deep learning models and time-series environmental data in the Qassim region, Saudi Arabia.

## Project Overview

The project forecasts solar irradiance across three time horizons: **1 hour**, **3 hours**, and **24 hours**. It compares multiple deep learning architectures using a consistent training and evaluation pipeline.

## Models

- LSTM
- GRU
- CNN-LSTM
- Naive persistence baseline

## Technologies Used

- Python
- TensorFlow / Keras
- Pandas / NumPy
- Scikit-learn
- Matplotlib
- Time-series forecasting

## Project Structure

```text
src/
  preprocessing.py
  train_lstm.py
  train_gru.py
  train_cnn_lstm.py
  evaluate.py
reports/plots/
  Evaluation and comparison charts
screenshots/
  Dashboard screenshots and interface previews
data/sample/
  Sample dataset for demonstration
models/
  Placeholder for trained models
```

## Dashboard Screenshots

### Main Dashboard
![Main Dashboard](screenshots/mainpage-project-overview.png)

### Project Overview
![Project Overview](screenshots/project-overview.png)

### Live Forecast
![Live Forecast](screenshots/live-forcast.png)

### Dataset Overview
![Dataset Overview](screenshots/dataset-overview.png)

### Sidebar Options
![Sidebar Architecture Selection](screenshots/sidebar1.png)
![Sidebar Model Selection](screenshots/sidebar2.png)
![Sidebar Forecast Horizon Selection](screenshots/sidebar3.png)

## Key Results

| Horizon | Best Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| 1 hour | GRU | 17.90 | 38.41 | 0.9891 |
| 3 hours | GRU | 24.30 | 62.79 | 0.9709 |
| 24 hours | CNN-LSTM | 33.09 | 76.22 | 0.9571 |

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline:

```bash
python src/preprocessing.py
python src/train_lstm.py
python src/train_gru.py
python src/train_cnn_lstm.py
python src/evaluate.py
```

## Notes

The full raw dataset and trained models are not included in this GitHub-ready version. A sample dataset is provided for portfolio demonstration, while full datasets and generated model files should be kept locally unless sharing permission is confirmed.
