
import pandas as pd
import pickle

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def train_model(data):

    data = data.copy()
    data["Date"] = pd.to_datetime(data["Date"])

    data["Month_Index"] = (
        data["Date"].dt.year * 12 + data["Date"].dt.month
    )

    X = data[["Product", "Price", "Month_Index"]]
    y = data["Units_Sold"]

    preprocessor = ColumnTransformer([
        ("product", OneHotEncoder(handle_unknown="ignore"), ["Product"]),
        ("numbers", "passthrough", ["Price", "Month_Index"])
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    model.fit(X, y)

    with open("model.pkl", "wb") as file:
        pickle.dump(model, file)

    print("Model trained and saved successfully!")

    return model


if __name__ == "__main__":

    data = pd.read_csv("dataset.csv")

    data["Units_Sold"] = pd.to_numeric(data["Units_Sold"])
    data["Price"] = pd.to_numeric(data["Price"])

    train_model(data)

    print("Total records:", len(data))
    print("Products:", data["Product"].unique())
