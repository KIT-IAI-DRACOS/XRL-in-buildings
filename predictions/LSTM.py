from math import sqrt

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from keras.losses import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# Set random seed for reproducibility
np.random.seed(0)
output=4
error=2
class LSTMTrain:

    def __init__(self, config):
        self.data = None
        self.config = config

    def reading_file(self, path):
        mydata = pd.read_csv(path)
        return mydata

    def preprocessing_data(self, file):
        mydata = self.reading_file(file)
        mydata = mydata.dropna()
        return mydata

    def train(self, column):
        self.data = self.preprocessing_data(self.config['DATA_FILE'])
        series = self.data[column].values
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_series = scaler.fit_transform(series.reshape(-1, 1))

        time_step = 96
        X, y = self.create_dataset(scaled_series, time_step)
       
        X = X.reshape(X.shape[0], X.shape[1], 1)
        # y1 = self.create_test(y)
        # Build the LSTM model
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(time_step, 1)))
        model.add(LSTM(units=50))
        model.add(Dense(output))
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Train the model
        model.fit(X, y, epochs=20, batch_size=32)

        
        # Forecast future values
        # forecast = model.predict(X)

        # rmse_sent = sqrt(mean_squared_error(forecast[:len(y1)].flatten(), y1.flatten()))
        # print(f"RMSe {rmse_sent}")

        # Inverse transform to original scale
        # forecast = scaler.inverse_transform(forecast)


        return {'series' :X,
                'model': model,
                'scaler': scaler}



    def create_dataset(self, series, time_step=1):
        X, y = [], []

        for i in range(len(series) - time_step - 1):
            X.append(series[i:(i + time_step), 0])
            y.append(series[i + time_step: i+time_step+output, 0])
        return np.array(X[:len(y)-error]), np.array(y[:len(y)-error])

    def create_test(self, series, time_step=1):
        X = []

        for i in range(len(series) - output - 1):
            X.append(series[i: i+output, 0])
        return np.array(X)

