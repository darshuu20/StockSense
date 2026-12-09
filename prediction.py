
import pandas as pd
import pickle


def predict_demand(product, price, year, month):

    with open("model.pkl", "rb") as file:
        model = pickle.load(file)

    month_index = year * 12 + month

    input_data = pd.DataFrame({
        "Product": [product],
        "Price": [price],
        "Month_Index": [month_index]
    })

    prediction = model.predict(input_data)

    return max(0, round(float(prediction[0])))
