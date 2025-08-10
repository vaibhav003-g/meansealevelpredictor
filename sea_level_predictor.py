import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

df=pd.read_csv("epa-sea-level.csv")
print(df)

x_axis=np.array(df["Year"])
y_axis=np.array(df["CSIRO Adjusted Sea Level"])
plt.scatter(x_axis,y_axis)
plt.title("EPA Sea Level Rise")
plt.xlabel("Year")
plt.ylabel("Sea Level (inches)")
plt.show()

# ---------- Regression on all data ----------
slope_all, intercept_all, *_ = linregress(df["Year"], df["CSIRO Adjusted Sea Level"])
years_extended = np.arange(df["Year"].min(), 2051)
predicted_all = slope_all * years_extended + intercept_all

# ---------- Regression on data from 2000 ----------
recent_data = df[df["Year"] >= 2000]
slope_recent, intercept_recent, *_ = linregress(recent_data["Year"], recent_data["CSIRO Adjusted Sea Level"])
predicted_recent = slope_recent * years_extended + intercept_recent

# ---------- Plotting ----------
plt.figure(figsize=(10, 6))

# Scatter plot of all data
plt.scatter(df["Year"], df["CSIRO Adjusted Sea Level"], color='gray', label='Observed Data')

# Line of best fit (all data)
plt.plot(years_extended, predicted_all, 'r', label='Best Fit: All Data')

# Line of best fit (2000+)
plt.plot(years_extended, predicted_recent, 'green', label='Best Fit: From 2000')

# Labels and formatting
plt.title("Sea Level Rise Prediction Through 2050")
plt.xlabel("Year")
plt.ylabel("Sea Level (inches)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------- Predictions for 2050 ----------
prediction_all_2050 = slope_all * 2050 + intercept_all
prediction_recent_2050 = slope_recent * 2050 + intercept_recent

print(f"Predicted sea level in 2050 (all data): {prediction_all_2050:.2f} inches")
print(f"Predicted sea level in 2050 (2000+ data): {prediction_recent_2050:.2f} inches")