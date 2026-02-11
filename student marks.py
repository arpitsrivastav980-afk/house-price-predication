from sklearn.linear_model import LinearRegression

# X and y
X = df[['Hours']]   # Pandas DataFrame
y = df['Marks']     # Pandas Series

# Model
model = LinearRegression()
model.fit(X, y)

# Prediction
prediction = model.predict([[6]])
print("Predicted Marks for 6 hours:", prediction[0])
