
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import tensorflow as tf
import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

## Fix random seed for reproducibility
## Ref: https://keras.io/examples/keras_recipes/reproducibility_recipes/
keras.utils.set_random_seed(42)

print("Dependencies imported successfully")

############################################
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

print(dates)
print(prices)

####################################################
# seq_len = 2
# seq_len = 4
# seq_len = 6
seq_len = 8
# seq_len = 10

def prepare_data(prices, sequence_length=seq_len, train_size=0.8):
    """
    Prepare data for GRU training with proper scaling
    """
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

    # Split into train and test
    train_size = int(len(X) * train_size)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    # Reshape X for GRU (samples, time_steps, features)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    print(f"Training data shape: X_train {X_train.shape}, y_train {y_train.shape}")
    print(f"Testing data shape: X_test {X_test.shape}, y_test {y_test.shape}")
    print(f"Scaled price range: {scaled_prices.min():.4f} to {scaled_prices.max():.4f}")

    return X_train, X_test, y_train, y_test, scaler

# Prepare data if prices are loaded
if prices is not None:
    X_train, X_test, y_train, y_test, scaler = prepare_data(prices)
    print("Data preparation completed")
else:
    print("Cannot prepare data - prices not loaded")

################################################################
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

# Build model if data is prepared
if 'X_train' in locals():
    model = build_gru_model((X_train.shape[1], 1))
    print("Model built successfully")
    model.summary()
else:
    print("Cannot build model - data not prepared")

#######################################################
# epoch = 1
# epoch = 2
# epoch = 3
# epoch = 4
# epoch = 5
# epoch = 6
# epoch = 7
# epoch = 8
# epoch = 9
# epoch = 10
# epoch = 15
# epoch = 25
# epoch = 50
# epoch = 100
# epoch = 250
# epoch = 500
epoch = 750
# epoch = 1000

# def train_model(model, X_train, y_train, epochs=100, batch_size=32):
def train_model(model, X_train, y_train, X_test, y_test, epochs=epoch, batch_size=16):
    """
    Train the GRU model without early stopping
    """
    # early_stopping = EarlyStopping(
    #     monitor='val_loss',
    #     patience=10,
    #     restore_best_weights=True
    # )

    # reduce_lr = ReduceLROnPlateau(
    #     monitor='val_loss',
    #     factor=0.2,
    #     patience=5,
    #     min_lr=0.0001
    # )

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        # validation_split=0.2,
        validation_data=(X_test, y_test),
        verbose=1,
        # callbacks=[early_stopping, reduce_lr],
        # shuffle=False
    )

    return history

# Train model if available
if 'model' in locals() and 'X_train' in locals():
    print("Training model...")
    # history = train_model(model, X_train, y_train)
    history = train_model(model, X_train, y_train, X_test, y_test)
    print("Training completed")
else:
    print("Cannot train model - model or data not available")


############################################################
## Make predictions on the test data
predictions = model.predict(X_test)

# Transform back to original scale
predictions = scaler.inverse_transform(predictions)
y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

# Flatten arrays
predictions = predictions.flatten()
y_test = y_test.flatten()

## Compute R-squared 
r2 = r2_score(y_test, predictions)
print(f'R^2 Score on Test Data: {r2}')

mse = mean_squared_error(y_test, predictions)
print(f'MSE Score on Test Data: {mse}')

rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f'RMSE Score on Test Data: {rmse}')

mape = np.mean(np.abs(np.divide(y_test - predictions, y_test))) * 100
print(f'MAPE Score on Test Data: {mape} %')

mae = mean_absolute_error(y_test, predictions)
print(f'MAE Score on Test Data: {mae}')

import os

row = {
    "SeqLength": seq_len,
    "Epoch": epoch,
    "R2": r2,
    "MSE": mse,
    "RMSE": rmse,
    "MAPE": mape,
    "MAE": mae
}

# File path
# csv_file = "gru_seqLenSelection.csv"
csv_file = "gru_metrics.csv"

if not os.path.isfile(csv_file):
    pd.DataFrame([row]).to_csv(csv_file, index=False)
else:
    pd.DataFrame([row]).to_csv(csv_file, mode='a', header=False, index=False)




