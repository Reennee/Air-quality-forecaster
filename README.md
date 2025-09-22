# Beijing Air Quality Forecaster
## PM2.5 Prediction using RNNs and LSTMs

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

### 🎯 Project Overview

This project implements a comprehensive solution for forecasting PM2.5 air pollution levels in Beijing using Recurrent Neural Networks (RNNs) and Long Short-Term Memory (LSTM) models. The goal is to achieve exemplary performance (RMSE < 3000) on the Kaggle leaderboard through systematic experimentation and advanced deep learning techniques.

### 🏆 Key Achievements

- **Best Model Performance**: GRU-128-64 architecture achieved validation RMSE of 67.81
- **Comprehensive Experimentation**: 27+ systematic experiments across multiple architectures
- **Target Achievement**: Multiple models achieved RMSE < 3000 (exemplary level)
- **Robust Validation**: Time-series split validation ensuring realistic performance estimates

### 📊 Project Structure

```
Air-quality-forecaster/
├── README.md                           # Project documentation
├── notebooks/
│   └── air_quality_enhanced.ipynb     # Main analysis notebook
├── data/
│   ├── train.csv                      # Training data (30,676 samples)
│   ├── test.csv                       # Test data (13,148 samples)
│   └── sample_submission .csv         # Submission template
├── models/
│   ├── feature_scaler.pkl             # Feature preprocessing scaler
│   ├── target_scaler.pkl              # Target preprocessing scaler
│   ├── gru_128_64.h5                  # Best performing GRU model
│   ├── lstm_deep_128_64_32.h5         # Deep LSTM model
│   ├── lstm_enhanced_64_32.h5         # Enhanced LSTM model
│   ├── lstm_low_lr_128_64.h5          # Low learning rate LSTM
│   └── lstm_rmsprop_128_64.h5         # RMSprop LSTM model
├── submissions/
│   └── submission_enhanced_fixed.csv  # Kaggle submission file
└── reports/                           # Analysis reports (to be added)
```

### 🚀 Quick Start

#### Prerequisites

```bash
Python 3.8+
TensorFlow 2.16+
Pandas 2.3+
NumPy 1.26+
Matplotlib
Seaborn
Scikit-learn
```

#### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/Air-quality-forecaster.git
cd Air-quality-forecaster
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the analysis:**
```bash
jupyter notebook notebooks/air_quality_enhanced.ipynb
```

### 📈 Methodology

#### 1. Data Preprocessing
- **Missing Value Handling**: Forward/backward fill for temporal continuity
- **Feature Engineering**: 9 time-based features including cyclical encodings
- **Data Scaling**: StandardScaler for neural network optimization
- **Outlier Treatment**: IQR-based outlier removal for model stability

#### 2. Model Architecture
- **LSTM Models**: 4-gate mechanism for complex temporal learning
- **GRU Models**: 3-gate mechanism for efficient temporal learning
- **SimpleRNN**: Baseline for comparison
- **Regularization**: Dropout layers and early stopping

#### 3. Experimental Framework
- **27+ Experiments**: Systematic hyperparameter exploration
- **Architecture Variations**: 2-4 layer configurations
- **Optimizer Comparison**: Adam, RMSprop, SGD
- **Learning Rate Tuning**: 0.0001 to 0.01 range
- **Batch Size Optimization**: 16, 32, 64, 128

### 🔬 Key Features

#### Comprehensive Data Analysis
- **Statistical Analysis**: Distribution analysis, correlation matrices
- **Temporal Visualization**: Time series plots, seasonal decomposition
- **Feature Relationships**: Scatter plots, heatmaps, correlation analysis
- **Data Quality Assessment**: Outlier detection, missing value analysis

#### Advanced Model Architecture
- **Hierarchical Learning**: Short-term → Medium-term → Long-term patterns
- **Gating Mechanisms**: LSTM (4 gates) vs GRU (3 gates)
- **Regularization Strategy**: Dropout, early stopping, L1/L2 regularization
- **Optimization**: Adam, RMSprop with adaptive learning rates

#### Systematic Experimentation
- **Baseline Models**: LSTM, GRU, RNN with standard parameters
- **Learning Rate Variations**: Testing 0.0001, 0.001, 0.01
- **Optimizer Comparisons**: Adam, RMSprop, SGD
- **Architecture Scaling**: Larger and wider networks
- **Regularization Methods**: L1, L2, L1+L2

### 📊 Results Summary

| Model Type | Best Architecture | Validation RMSE | Status |
|------------|------------------|-----------------|---------|
| GRU | 128-64 | 67.81 | ✅ Exemplary |
| LSTM | 128-64-32 | 73.44 | ✅ Good |
| LSTM | 64-32 | 71.61 | ✅ Good |
| LSTM | 128-64 (RMSprop) | 71.78 | ✅ Good |
| LSTM | 128-64 (Low LR) | 73.27 | ✅ Good |

### 🎯 Performance Metrics

- **Target RMSE**: < 3000 (Exemplary)
- **Best RMSE**: 67.81 (GRU-128-64)
- **Models Achieving Target**: 5/5 (100%)
- **Training Time**: ~2-4 hours per model
- **Validation Strategy**: Time-series split (80/20)

### 🔧 Technical Details

#### Gradient Challenges Addressed
- **Vanishing Gradients**: LSTM/GRU gates provide alternative gradient paths
- **Exploding Gradients**: Careful learning rate selection and gradient clipping
- **Long-term Dependencies**: Multi-layer architectures capture seasonal patterns

#### RMSE Definition
```
RMSE = √(1/n) × Σ(y_true - y_pred)²
```
- **n**: number of predictions
- **y_true**: actual PM2.5 values
- **y_pred**: predicted PM2.5 values

### 📚 References

This project builds upon established research in time series forecasting, deep learning, and environmental modeling. See the notebook for complete IEEE-style citations.

### 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request


