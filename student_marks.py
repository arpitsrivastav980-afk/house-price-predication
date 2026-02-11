import pandas as pd
from sklearn.linear_model import LinearRegression

# Create dataset
data = {
    "Hours": [1, 2, 3, 4, 5],
    "Marks": [35, 40, 50, 60, 65]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Input and Output
X = df[['Hours']]
y = df['Marks']

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Predict marks for 7 hours (DataFrame to avoid warning)
new_data = pd.DataFrame([[7]], columns=["Hours"])
prediction = model.predict(new_data)

print("Predicted Marks for 7 hours:", prediction[0])








