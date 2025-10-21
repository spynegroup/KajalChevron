
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense

data = pd.read_csv("Dataset/dc dataset final.csv")

# Data Pre- processing

data["Date"] = pd.to_datetime(data["Date"], format='%d-%m-%Y', errors='coerce')
data.set_index('Date', inplace=True)

data = data.drop(data.tail(2).index)
data = data.drop("Unnamed: 7",axis=1)
data = data.drop("Unnamed: 6",axis=1)

data["Price S&P Oil"] = data["Price S&P Oil"].replace(',', '', regex=True).astype(float)     # Clean comma from 'Price S&P Oil' column
data.tail()

####################################33
features = data  # All inputs
target = data["Adj Close Chevron stock"]  # Output

# Normalize features and target separately
feature_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

features_scaled = feature_scaler.fit_transform(features)
target_scaled = target_scaler.fit_transform(target.values.reshape(-1, 1))

########################################
keras.utils.set_random_seed(42)

# features = data  # All inputs
# target = data["Adj Close Chevron stock"]  # Output

# # Normalize features and target separately
# feature_scaler = MinMaxScaler()
# target_scaler = MinMaxScaler()

# features_scaled = feature_scaler.fit_transform(features)
# target_scaled = target_scaler.fit_transform(target.values.reshape(-1, 1))

time_steps = 8

X, y = [], []
for i in range(len(data) - time_steps):
    X.append(features_scaled[i:i+time_steps])
    y.append(target_scaled[i+time_steps])

X = np.array(X)  # shape: (samples, time_steps, features)
y = np.array(y)  # shape: (samples, 1)
print(X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

model = Sequential()
model.add(LSTM(units=50, input_shape=(time_steps, X.shape[2])))
model.add(Dense(1))  # Since we are predicting only 1 output: Chevron price
model.compile(optimizer='adam', loss='mean_squared_error')

epoch=1000

model.fit(X_train, y_train, epochs=epoch, batch_size=16, validation_data=(X_test, y_test))

y_pred_scaled = model.predict(X_test)
predictions = target_scaler.inverse_transform(y_pred_scaled)
y_test = target_scaler.inverse_transform(y_test)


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
    "Epoch": epoch,
    "R2_Mult": r2,
    "MSE_Mult": mse,
    "RMSE_Mult": rmse,
    "MAPE_Mult": mape,
    "MAE_Mult": mae
}

# File path
csv_file = "lstm_mult_metrics.csv"

if not os.path.isfile(csv_file):
    pd.DataFrame([row]).to_csv(csv_file, index=False)
else:
    pd.DataFrame([row]).to_csv(csv_file, mode='a', header=False, index=False)


# R^2 values over epochs:
# [-0.759817429851098, 0.55263207758861, 0.5017997737083038, 0.5415237758752376, 0.5881918241396827,
# 0.6277352395416325, 0.6605253266074929, 0.6861773804622271, 0.7043202435459546, 0.7149921970069355]
