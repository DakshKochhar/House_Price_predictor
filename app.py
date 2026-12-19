from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

# Replace with a real raw CSV URL if hosting one, or keep local path "house_prices.csv"
CSV_PATH = Path(__file__).resolve().parent / "house_prices.csv"

if __name__ == "__main__":
    # 1. Load dataset from CSV
    df = pd.read_csv(CSV_PATH)
    areas = df[["area"]].to_numpy(dtype=float)  # 2D (n_samples, 1)
    prices = df["price"].to_numpy(dtype=float)

    # 2. Split into training and test sets
    x_train, x_test, y_train, y_test = train_test_split(
        areas, prices, test_size=0.2, random_state=42
    )

    # 3. Train the single-feature LinearRegression model
    model = LinearRegression()
    model.fit(x_train, y_train)

    # 4. Evaluate on the unseen test set
    y_pred = model.predict(x_test)

    print(f"Loaded from: {CSV_PATH}")
    print(f"Slope (coef_): {model.coef_[0]:.4f}")
    print(f"Intercept (intercept_): {model.intercept_:.4f}")
    print(f"MAE:  {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.4f}")
    print(f"R2:   {r2_score(y_test, y_pred):.4f}")

    # 5. Predict on a new area value
    new_area = np.array([[2000.0]])
    predicted_price = model.predict(new_area)[0]
    print(f"\nPredicted price for {new_area[0, 0]:.0f} sq ft: {predicted_price:,.2f}")
