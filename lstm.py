
import numpy as np
import pandas as pd
# from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense

data = pd.read_csv("Dataset/dc dataset final.csv")
data = data[["Date", "Adj Close Chevron stock"]]

data["Date"] = pd.to_datetime(data["Date"], format='%d-%m-%Y', errors='coerce')
data.set_index('Date', inplace=True)

data = data.drop(data.tail(2).index)
data.tail()


###########################################333
## A step-by-step tutorial on LSTM:
## https://machinelearningmastery.com/time-series-prediction-lstm-recurrent-neural-networks-python-keras/
##

## Fix random seed for reproducibility
## Ref: https://keras.io/examples/keras_recipes/reproducibility_recipes/
keras.utils.set_random_seed(42)

# time_steps = 2
# time_steps = 4
# time_steps = 6
# time_steps = 8
# time_steps = 10

# ts_range = [2, 4, 6, 8, 10]
ts_range = [8]

epoch_range = [1]


for time_steps in ts_range:
    for epoch in epoch_range: 
        # Create sequences of data for training
        sequences = []
        targets = []
        for i in range(len(data) - time_steps):
            seq = data['Adj Close Chevron stock'].values[i:i+time_steps]
            label = data['Adj Close Chevron stock'].values[i+time_steps]
            sequences.append(seq)
            targets.append(label)
        
        sequences = np.array(sequences)
        targets = np.array(targets)
        
        ## Scale the data in such a way that
        ## the values of each feature lies in [0, 1].
        ## Ref1: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html
        ## Ref2: https://machinelearningmastery.com/time-series-prediction-lstm-recurrent-neural-networks-python-keras/
        scaler = MinMaxScaler(feature_range=(0, 1))
        sequences = scaler.fit_transform(sequences.reshape(-1, 1)).reshape(-1, time_steps, 1)
        targets = targets.reshape(-1, 1)
        targets = scaler.fit_transform(targets)
        
        ## Split the data in such a way that
        ## the first 80% of the sequences and their corr. target labels make the training data while
        ## the remaining 20% of the sequences and their corr. target labels make the test data.
        split_index = int(0.8 * len(sequences))
        X_train, X_test = sequences[:split_index], sequences[split_index:]
        y_train, y_test = targets[:split_index], targets[split_index:]
        
        ## Initialize a sequential model with an input layer.
        ## A sequential model is comprised of a stack of layers and
        ## each layer has exactly one input tensor and one output tensor.
        ## Additionally, the model itself should have a single tensor as input and
        ## a single tensor as output.
        ## Ref: https://keras.io/guides/sequential_model/
        model = Sequential()
        
        ## Add a hidden LSTM layer with 50 LSTM cells/neurons.
        ## The shape of the input tensor to this layer should be (time_steps, 1).
        model.add(LSTM(units=50, input_shape=(time_steps, 1)))
        
        ## Add an output layer with a single neuron
        model.add(Dense(units=1))
        
        ## Configure the model before training begins.
        ## Use the 'mean squared error' as the loss function.
        ## A loss function is used to measure the difference between 
        ## the actual values and predicted values.
        ## Ref: 
        ## Use the 'Adam algorithm' to update the model weights based 
        ## on the value of the loss function. 
        ## Ref: https://keras.io/api/optimizers/adam/
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        ## Train the network for 10 epochs with a batch size of 16
        ## i.e. 16 (sequence, target) pairs.
        ## An epoch is an iteration over the entire training data.
        ## The batch size represents the number of samples to be utilised
        ## per gradient update.
        ## Also, point the model to the validation data on which 
        ## the model will be tested after training.
        ## Ref: https://keras.io/api/models/model_training_apis/
        ##
        ## epochs=1 (default), batch_size=16 => R^2=0.238259760360802
        ## epochs=2, batch_size=16 => R^2=0.6076768461890216
        ## epochs=3, batch_size=16 => R^2=0.6393870149147675
        ## epochs=4, batch_size=16 => R^2=0.6069410377589126
        ## epochs=5, batch_size=16 => R^2=0.615780247748259
        ## epochs=6, batch_size=16 => R^2=0.6310904955650742
        ## epochs=7, batch_size=16 => R^2=0.6442016644213661
        ## epochs=8, batch_size=16 => R^2=0.6554080630824834
        ## epochs=8, batch_size=16 => R^2=0.665585936092229
        ## epochs=10, batch_size=16 => R^2=0.6750613637560314
        ## epochs=15, batch_size=16 => R^2=0.713152760635588
        ## epochs=25, batch_size=16 => R^2=0.7813280394153167
        ## epochs=50, batch_size=16 => R^2=0.8517962950559802
        ## epochs=100, batch_size=16 => R^2=0.8947401749024944
        
        ## verbose=0 => silent
        # model.fit(X_train, y_train, epochs=epoch, batch_size=16, validation_data=(X_test, y_test))
        model.fit(X_train, y_train, epochs=epoch, batch_size=16, validation_data=(X_test, y_test), verbose=0)
        
        ## Make predictions on the test data
        predictions = model.predict(X_test)
        
        ## Compute R-squared 
        predictions = scaler.inverse_transform(predictions.reshape(-1, 1))
        y_test = scaler.inverse_transform(y_test)
        r2 = r2_score(y_test, predictions)
        # print(f'R^2 Score on Test Data: {r2}')
        
        mse = mean_squared_error(y_test, predictions)
        # print(f'MSE Score on Test Data: {mse}')
        
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        # print(f'RMSE Score on Test Data: {rmse}')
        
        mape = np.mean(np.abs(np.divide(y_test - predictions, y_test))) * 100
        # print(f'MAPE Score on Test Data: {mape} %')
        
        mae = mean_absolute_error(y_test, predictions)
        # print(f'MAE Score on Test Data: {mae}')
        
        import os
        
        row = {
            "SeqLength": time_steps,
            "Epoch": epoch,
            "R2_Univ": r2,
            "MSE_Univ": mse,
            "RMSE_Univ": rmse,
            "MAPE_Univ": mape,
            "MAE_Univ": mae
        }
        
        # File path
        
        # csv_file = "lstm_seqLenSelection.csv"
        # csv_file = "lstm_seqLenSelection_epoch0001.csv"
        csv_file = "lstm_univ_metrics.csv"

        
        if not os.path.isfile(csv_file):
            pd.DataFrame([row]).to_csv(csv_file, index=False)
        else:
            pd.DataFrame([row]).to_csv(csv_file, mode='a', header=False, index=False)

        print(f'Time step {time_steps}, Epoch {epoch} Completed.')
