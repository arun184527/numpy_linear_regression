import numpy as np

# Features: [size, bedrooms]
X = np.array([
    [800, 1],
    [1000, 2],
    [1200, 2],
    [1500, 3],
    [1800, 3]
])

# Prices (in lakhs)
y = np.array([40, 50, 60, 75, 90])

# Normalize features
X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X = (X - X_mean) / X_std

# Add bias term
X = np.c_[np.ones(X.shape[0]), X]