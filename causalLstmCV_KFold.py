
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense

## Fix random seed for reproducibility
## Ref: https://keras.io/examples/keras_recipes/reproducibility_recipes/
keras.utils.set_random_seed(42)



data = pd.read_csv("Dataset/dc dataset final.csv")

# Data Pre- processing

data = data.drop(data.tail(2).index)
data=data[["Date", "Adj Close Chevron stock","Price treasury"]]

data["Date"] = pd.to_datetime(data["Date"], format='%d-%m-%Y', errors='coerce')
data.set_index('Date', inplace=True)

#########################################33
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=False)

time_steps = 8

epoch = 75

features = data  # All inputs
target = data["Adj Close Chevron stock"]  # Output

# Normalize features and target separately
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

features_scaled = feature_scaler.fit_transform(features)
target_scaled = target_scaler.fit_transform(target.values.reshape(-1, 1))

X, y = [], []
for i in range(len(data) - time_steps):
    X.append(features_scaled[i:i+time_steps])
    y.append(target_scaled[i+time_steps])

X = np.array(X)  # shape: (samples, time_steps, features)
y = np.array(y)  # shape: (samples, 1)

r2_scores = []
mse_scores = []
rmse_scores = []
mape_scores = []
mae_scores = []

for fold, (train_index, test_index) in enumerate(kf.split(X)):
    print(f"\n--- Fold {fold + 1} ---")
    
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    model = Sequential()
    model.add(LSTM(units=50, input_shape=(time_steps, X.shape[2])))
    model.add(Dense(1))  # Since we are predicting only 1 output: Chevron price
    model.compile(optimizer='adam', loss='mean_squared_error')

    model.fit(X_train, y_train, epochs=epoch, batch_size=16, validation_data=(X_test, y_test), verbose=0)

    y_pred_scaled = model.predict(X_test)
    predictions = target_scaler.inverse_transform(y_pred_scaled)
    y_test = target_scaler.inverse_transform(y_test)

    r2 = r2_score(y_test, predictions)
    print(f"R² Score for Fold {fold + 1}: {r2}")
    r2_scores.append(r2)
    
    mse = mean_squared_error(y_test, predictions)
    mse_scores.append(mse)
    
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    rmse_scores.append(rmse)
    
    mape = np.mean(np.abs(np.divide(y_test - predictions, y_test))) * 100
    mape_scores.append(mape)
    
    mae = mean_absolute_error(y_test, predictions)
    mae_scores.append(mae)

print("\n Average R² Score across folds:", np.mean(r2_scores))
print("\n Average MSE Score across folds:", np.mean(mse_scores))
print("\n Average RMSE Score across folds:", np.mean(rmse_scores))
print("\n Average MAPE Score across folds:", np.mean(mape_scores))
print("\n Average MAE Score across folds:", np.mean(mae_scores))

import os
        
row = {
    "SeqLength": time_steps,
    "Epoch": epoch,
    "R2_mean": np.mean(r2_scores),
    "MSE_mean": np.mean(mse_scores),
    "RMSE_mean": np.mean(rmse_scores),
    "MAPE_mean": np.mean(mape_scores),
    "MAE_mean": np.mean(mae_scores)
}

# File path

csv_file = "lstm_causal_CV_KFold_metrics.csv"


if not os.path.isfile(csv_file):
    pd.DataFrame([row]).to_csv(csv_file, index=False)
else:
    pd.DataFrame([row]).to_csv(csv_file, mode='a', header=False, index=False)
