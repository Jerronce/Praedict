#!/usr/bin/env python3
"""
Praedict - Predictive Analytics Engine
Time series forecasting and anomaly detection.
Created with dedication by Jerronce | PraeTech
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings('ignore')

class TimeSeriesForecaster:
    """Forecast time series data"""
    
    def __init__(self, method='arima'):
        self.method = method
        self.model = None
        
    def fit(self, data, order=(1,1,1)):
        """Fit forecasting model"""
        if self.method == 'arima':
            self.model = ARIMA(data, order=order)
            self.model = self.model.fit()
        elif self.method == 'exp_smoothing':
            self.model = ExponentialSmoothing(data, seasonal_periods=12, trend='add', seasonal='add')
            self.model = self.model.fit()
        return self
    
    def forecast(self, steps=10):
        """Forecast future values"""
        if self.model:
            return self.model.forecast(steps=steps)
        return None

class AnomalyDetector:
    """Detect anomalies in data"""
    
    def __init__(self, contamination=0.1):
        self.detector = IsolationForest(contamination=contamination, random_state=42)
        
    def fit_predict(self, data):
        """Fit and predict anomalies"""
        predictions = self.detector.fit_predict(data.reshape(-1, 1))
        anomalies = np.where(predictions == -1)[0]
        return anomalies

class PredictiveEngine:
    """Complete predictive analytics engine"""
    
    def __init__(self):
        self.forecaster = None
        self.anomaly_detector = AnomalyDetector()
        
    def analyze(self, data, forecast_steps=10):
        """Run complete analysis"""
        # Detect anomalies
        anomalies = self.anomaly_detector.fit_predict(data)
        
        # Forecast
        self.forecaster = TimeSeriesForecaster()
        self.forecaster.fit(data)
        forecast = self.forecaster.forecast(steps=forecast_steps)
        
        return {
            'anomalies': anomalies,
            'forecast': forecast,
            'original_data': data
        }

if __name__ == "__main__":
    engine = PredictiveEngine()
    print("Praedict Analytics Engine Ready")
