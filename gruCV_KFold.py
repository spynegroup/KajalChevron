
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

## Fix random seed for reproducibility
## Ref: https://keras.io/examples/keras_recipes/reproducibility_recipes/
keras.utils.set_random_seed(42)

print("Dependencies imported successfully")

###################################################

def load_and_preprocess_data(csv_file_path):
    """
    Load and preprocess Chevron closing price data
    """
    df = pd.read_csv("Dataset/dc dataset final.csv")
    df.columns = df.columns.str.strip()

    # Convert date and sort
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    df = df.sort_values('Date').reset_index(drop=True)

    # Extract and clean price data
    price_col = 'Adj Close Chevron stock'
    df[price_col] = df[price_col].astype(str).str.replace(',', '').str.replace('"', '')
    df[price_col] = pd.to_numeric(df[price_col], errors='coerce')
    df = df.dropna(subset=[price_col])

    # print(df.head())
    
    # print(df.tail())

    prices = df[price_col].values
    dates = df['Date'].values

    print(f"Dataset loaded: {len(prices)} data points")
    print(f"Price range: ${prices.min():.2f} - ${prices.max():.2f}")

    return prices, dates

# Load data
try:
    prices, dates = load_and_preprocess_data("dc dataset final.csv")
    print("Data loaded successfully")
except Exception as e:
    print(f"Error loading data: {e}")
    prices, dates = None, None

##################################################################3

def build_gru_model(input_shape, units=50):
    """
    Build a working GRU model without excessive regularization
    """
    model = Sequential([
        GRU(units, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        GRU(units, return_sequences=False),
        Dropout(0.2),
        Dense(25),
        Dense(1)
    ])

    model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
    return model
    
###########################################################

from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=False)

sequence_length = 8

epoch = 75


r2_scores = []
mse_scores = []
rmse_scores = []
mape_scores = []
mae_scores = []


# Reshape prices for scaling
prices = prices.reshape(-1, 1)

# Scale data to 0-1 range
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_prices = scaler.fit_transform(prices)

# Create sequences
X, y = [], []
for i in range(sequence_length, len(scaled_prices)):
    X.append(scaled_prices[i-sequence_length:i, 0])
    y.append(scaled_prices[i, 0])

X, y = np.array(X), np.array(y)


for fold, (train_index, test_index) in enumerate(kf.split(X)):
    print(f"\n--- Fold {fold + 1} ---")
    
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Reshape X for GRU (samples, time_steps, features)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    
    model = build_gru_model((X_train.shape[1], 1))
    print("Model built successfully")
    
    model.fit(X_train, y_train, epochs=epoch, batch_size=16, validation_data=(X_test, y_test), verbose=0)
    
    y_pred = model.predict(X_test, verbose=0)
    y_pred = scaler.inverse_transform(y_pred.reshape(-1, 1))
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

    r2 = r2_score(y_true, y_pred)
    print(f"R² Score for Fold {fold + 1}: {r2}")
    r2_scores.append(r2)
    
    mse = mean_squared_error(y_true, y_pred)
    mse_scores.append(mse)
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    rmse_scores.append(rmse)
    
    mape = np.mean(np.abs(np.divide(y_true - y_pred, y_true))) * 100
    mape_scores.append(mape)
    
    mae = mean_absolute_error(y_true, y_pred)
    mae_scores.append(mae)

print("\n Average R² Score across folds:", np.mean(r2_scores))
print("\n Average MSE Score across folds:", np.mean(mse_scores))
print("\n Average RMSE Score across folds:", np.mean(rmse_scores))
print("\n Average MAPE Score across folds:", np.mean(mape_scores))
print("\n Average MAE Score across folds:", np.mean(mae_scores))


import os
        
row = {
    "SeqLength": sequence_length,
    "Epoch": epoch,
    "R2_mean": np.mean(r2_scores),
    "MSE_mean": np.mean(mse_scores),
    "RMSE_mean": np.mean(rmse_scores),
    "MAPE_mean": np.mean(mape_scores),
    "MAE_mean": np.mean(mae_scores)
}

# File path

csv_file = "gru_CV_KFold_metrics.csv"


if not os.path.isfile(csv_file):
    pd.DataFrame([row]).to_csv(csv_file, index=False)
else:
    pd.DataFrame([row]).to_csv(csv_file, mode='a', header=False, index=False)
    