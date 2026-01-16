from data import X, y
from model import LinearRegression

model = LinearRegression(lr=0.1, epochs=2000)
model.fit(X, y)

predictions = model.predict(X)

print("Predicted Prices:", predictions)
print("Actual Prices:", y)