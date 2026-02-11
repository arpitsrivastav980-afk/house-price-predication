print("FILE STARTED")
import pandas as pd       
                                                         
from sklearn.linear_model import LinearRegression

data = {
    "Area": [500, 800, 1000, 1200, 1500],
    "Price": [20, 30, 40, 50, 65]   # in lakhs
}

df = pd.DataFrame(data)

X = df[['Area']]
y = df['Price']

model = LinearRegression()
model.fit(X, y)

# Prediction
new_house = pd.DataFrame([[1100]], columns=["Area"])
predicted_price = model.predict(new_house)

print("Predicted House Price:", predicted_price[0], "Lakhs")
