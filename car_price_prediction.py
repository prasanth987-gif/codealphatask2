import os
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend so this runs without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110


# CONFIG

BASE_DIR = Path(__file__).resolve().parent


def find_data_path() -> Path:
    candidate_names = ["car_data.csv", "car data.csv"]
    candidate_dirs = [BASE_DIR, Path.cwd(), BASE_DIR.parent]
    for directory in candidate_dirs:
        for name in candidate_names:
            candidate = directory / name
            if candidate.exists():
                return candidate
    raise FileNotFoundError(
        f"Could not find the car dataset. Looked for: {candidate_names} in {candidate_dirs}"
    )


DATA_PATH = find_data_path()
OUTPUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
MODEL_PATH = OUTPUT_DIR / "car_price_model.joblib"
RANDOM_STATE = 42
CURRENT_YEAR = 2020  # dataset was scraped ~2020 (CarDekho); ages are computed off this

for d in (OUTPUT_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# 1. LOAD DATA

section("1. LOADING DATA")
df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(df.head())
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# Drop exact duplicate rows (common in this dataset) but keep everything else
df = df.drop_duplicates().reset_index(drop=True)
print(f"Shape after dropping duplicates: {df.shape}")


# 2. FEATURE ENGINEERING

section("2. FEATURE ENGINEERING")

# Age of the car at time of sale (more informative than raw registration year)
df["Car_Age"] = CURRENT_YEAR - df["Year"]

# Depreciation: how much value has been lost relative to the present-day
# (ex-showroom) price. This is a strong proxy for "brand goodwill" retention.
df["Price_Drop_Ratio"] = (df["Present_Price"] - df["Selling_Price"]) / df["Present_Price"]

# Average kms driven per year on the road  captures usage intensity
# better than raw odometer reading alone.
df["Kms_Per_Year"] = df["Driven_kms"] / df["Car_Age"].replace(0, 1)

# Brand = first token of the car name. Acts as a coarse "brand goodwill"
# signal since specific model names are too sparse to encode directly.
df["Brand"] = df["Car_Name"].str.strip().str.split().str[0].str.lower()

# Collapse rare brands (fewer than 3 listings) into "other" to avoid
# one-hot columns that are almost always zero.
brand_counts = df["Brand"].value_counts()
rare_brands = brand_counts[brand_counts < 3].index
df["Brand"] = df["Brand"].where(~df["Brand"].isin(rare_brands), "other")

print("Added features: Car_Age, Price_Drop_Ratio, Kms_Per_Year, Brand")
print(f"Unique brands after collapsing rare ones: {df['Brand'].nunique()}")

# We no longer need the raw Year or free-text Car_Name for modeling
model_df = df.drop(columns=["Car_Name", "Year"])


# 3. EXPLORATORY DATA ANALYSIS

section("3. EXPLORATORY DATA ANALYSIS")
print(model_df.describe())

# --- Target distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(df["Selling_Price"], kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Selling Price Distribution")
sns.histplot(np.log1p(df["Selling_Price"]), kde=True, ax=axes[1], color="indianred")
axes[1].set_title("log(1 + Selling Price) Distribution")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_target_distribution.png")
plt.close()

# --- Correlation heatmap (numeric features) ---
numeric_cols = ["Selling_Price", "Present_Price", "Driven_kms", "Owner",
                 "Car_Age", "Price_Drop_Ratio", "Kms_Per_Year"]
plt.figure(figsize=(8, 6))
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_correlation_heatmap.png")
plt.close()

# --- Selling price vs key drivers ---
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.scatterplot(data=df, x="Present_Price", y="Selling_Price", hue="Fuel_Type", ax=axes[0, 0])
axes[0, 0].set_title("Selling Price vs Present Price")
sns.scatterplot(data=df, x="Car_Age", y="Selling_Price", hue="Transmission", ax=axes[0, 1])
axes[0, 1].set_title("Selling Price vs Car Age")
sns.boxplot(data=df, x="Fuel_Type", y="Selling_Price", ax=axes[1, 0])
axes[1, 0].set_title("Selling Price by Fuel Type")
sns.boxplot(data=df, x="Selling_type", y="Selling_Price", ax=axes[1, 1])
axes[1, 1].set_title("Selling Price by Seller Type")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_price_drivers.png")
plt.close()

# --- Top brands by median selling price ---
top_brands = df.groupby("Brand")["Selling_Price"].median().sort_values(ascending=False).head(15)
plt.figure(figsize=(9, 6))
top_brands.plot(kind="barh", color="seagreen")
plt.xlabel("Median Selling Price (Lakhs)")
plt.title("Top 15 Brands by Median Selling Price (Brand Goodwill Proxy)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_brand_goodwill.png")
plt.close()

print(f"Saved 4 EDA plots to {PLOTS_DIR}")

section("4. PREPROCESSING")

categorical_cols = ["Fuel_Type", "Selling_type", "Transmission", "Brand"]
model_df = pd.get_dummies(model_df, columns=categorical_cols, drop_first=True)

X = model_df.drop(columns=["Selling_Price"])
y = model_df["Selling_Price"]

feature_names = X.columns.tolist()
print(f"Final feature count: {len(feature_names)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# Scale numeric columns only (tree models don't need it, but Linear
# Regression benefits and it doesn't hurt the ensembles).
numeric_features = ["Present_Price", "Driven_kms", "Owner", "Car_Age",
                     "Price_Drop_Ratio", "Kms_Per_Year"]
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")
#model training
section("5. MODEL TRAINING")

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=2, random_state=RANDOM_STATE
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
    ),
}

results = {}
for name, model in models.items():
    # Linear Regression uses the scaled features; tree models are scale-invariant
    # but we pass the same scaled frame for a clean, uniform comparison.
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="r2")

    results[name] = {
        "model": model,
        "R2": r2,
        "MAE": mae,
        "RMSE": rmse,
        "CV_R2_mean": cv_scores.mean(),
        "CV_R2_std": cv_scores.std(),
        "predictions": preds,
    }

    print(f"\n{name}")
    print(f"  Test R2   : {r2:.4f}")
    print(f"  Test MAE  : {mae:.4f} lakh")
    print(f"  Test RMSE : {rmse:.4f} lakh")
    print(f"  5-fold CV R2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
#hyperparameter tuning
section("6. HYPERPARAMETER TUNING (Random Forest)")

rf_param_grid = {
    "n_estimators": [200, 300, 400],
    "max_depth": [6, 8, 10, None],
    "min_samples_leaf": [1, 2, 4],
}
rf_grid = GridSearchCV(
    RandomForestRegressor(random_state=RANDOM_STATE),
    rf_param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
)
rf_grid.fit(X_train_scaled, y_train)
best_rf = rf_grid.best_estimator_
rf_tuned_preds = best_rf.predict(X_test_scaled)
rf_tuned_r2 = r2_score(y_test, rf_tuned_preds)
rf_tuned_mae = mean_absolute_error(y_test, rf_tuned_preds)
rf_tuned_rmse = np.sqrt(mean_squared_error(y_test, rf_tuned_preds))

print(f"Best params: {rf_grid.best_params_}")
print(f"Tuned Random Forest -> R2: {rf_tuned_r2:.4f} | MAE: {rf_tuned_mae:.4f} | RMSE: {rf_tuned_rmse:.4f}")

results["Random Forest (Tuned)"] = {
    "model": best_rf,
    "R2": rf_tuned_r2,
    "MAE": rf_tuned_mae,
    "RMSE": rf_tuned_rmse,
    "CV_R2_mean": rf_grid.best_score_,
    "CV_R2_std": np.nan,
    "predictions": rf_tuned_preds,
}
#model comparision
section("7. MODEL COMPARISON")

comparison = pd.DataFrame({
    name: {"R2": r["R2"], "MAE": r["MAE"], "RMSE": r["RMSE"], "CV_R2_mean": r["CV_R2_mean"]}
    for name, r in results.items()
}).T.sort_values("R2", ascending=False)
print(comparison)
comparison.to_csv(OUTPUT_DIR / "model_comparison.csv")

best_model_name = comparison.index[0]
best_model = results[best_model_name]["model"]
print(f"\nBest model: {best_model_name}  (R2 = {comparison.loc[best_model_name, 'R2']:.4f})")

# Bar chart of R2 across models
plt.figure(figsize=(8, 5))
comparison["R2"].sort_values().plot(kind="barh", color="darkorange")
plt.xlabel("Test R2 Score")
plt.title("Model Comparison — R2 Score")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_model_comparison.png")
plt.close()
#diagnostics
section("8. BEST MODEL DIAGNOSTICS")

best_preds = results[best_model_name]["predictions"]

# Actual vs predicted
plt.figure(figsize=(6.5, 6))
plt.scatter(y_test, best_preds, alpha=0.6, edgecolor="k", color="royalblue")
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual Selling Price (Lakhs)")
plt.ylabel("Predicted Selling Price (Lakhs)")
plt.title(f"Actual vs Predicted — {best_model_name}")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_actual_vs_predicted.png")
plt.close()

# Residuals
residuals = y_test - best_preds
plt.figure(figsize=(7, 5))
sns.histplot(residuals, kde=True, color="purple")
plt.axvline(0, color="black", linestyle="--")
plt.title(f"Residual Distribution — {best_model_name}")
plt.xlabel("Residual (Actual - Predicted)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "07_residuals.png")
plt.close()

# Feature importance (only meaningful for tree-based models)
if hasattr(best_model, "feature_importances_"):
    importance = pd.Series(best_model.feature_importances_, index=feature_names)
    importance = importance.sort_values(ascending=False).head(15)

    plt.figure(figsize=(9, 6))
    importance.sort_values().plot(kind="barh", color="teal")
    plt.title(f"Top 15 Feature Importances — {best_model_name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "08_feature_importance.png")
    plt.close()

    print("\nTop 10 most important features:")
    print(importance.head(10))

print(f"\nAll diagnostic plots saved to {PLOTS_DIR}")
#saving model artifacts
section("9. SAVING MODEL ARTIFACTS")

artifact = {
    "model": best_model,
    "scaler": scaler,
    "feature_names": feature_names,
    "numeric_features": numeric_features,
    "categorical_cols": categorical_cols,
    "current_year_reference": CURRENT_YEAR,
    "model_name": best_model_name,
}
joblib.dump(artifact, MODEL_PATH)
print(f"Saved trained model + preprocessing artifacts to: {MODEL_PATH}")
#prediction
def predict_price(
    present_price: float,
    year: int,
    driven_kms: int,
    fuel_type: str,
    selling_type: str,
    transmission: str,
    owner: int,
    brand: str,
    artifact_path: Path = MODEL_PATH,
) -> float:
    """
    Predict the resale (selling) price of a car in lakhs given its raw features.

    Example:
        predict_price(
            present_price=9.85, year=2018, driven_kms=15000,
            fuel_type="Petrol", selling_type="Dealer", transmission="Manual",
            owner=0, brand="ciaz",
        )
    """
    art = joblib.load(artifact_path)
    model = art["model"]
    scaler = art["scaler"]
    feature_names = art["feature_names"]
    numeric_features = art["numeric_features"]
    ref_year = art["current_year_reference"]

    car_age = ref_year - year
    price_drop_ratio = np.nan  # unknown for a car not yet sold; imputed with 0 below
    kms_per_year = driven_kms / max(car_age, 1)

    row = pd.DataFrame([{
        "Present_Price": present_price,
        "Driven_kms": driven_kms,
        "Owner": owner,
        "Car_Age": car_age,
        "Price_Drop_Ratio": 0.0,  # neutral assumption for a new prediction
        "Kms_Per_Year": kms_per_year,
        "Fuel_Type": fuel_type,
        "Selling_type": selling_type,
        "Transmission": transmission,
        "Brand": brand.lower(),
    }])

    row = pd.get_dummies(row, columns=["Fuel_Type", "Selling_type", "Transmission", "Brand"])
    # Align columns to the training feature set (missing dummy cols -> 0)
    row = row.reindex(columns=feature_names, fill_value=0)

    row[numeric_features] = scaler.transform(row[numeric_features])
    prediction = model.predict(row)[0]
    return round(float(prediction), 2)


if __name__ == "__main__":
    section("SAMPLE PREDICTION")
    sample_price = predict_price(
        present_price=9.85,
        year=2018,
        driven_kms=15000,
        fuel_type="Petrol",
        selling_type="Dealer",
        transmission="Manual",
        owner=0,
        brand="ciaz",
    )
    print(f"Predicted selling price for sample car: {sample_price} lakhs")

    section("DONE")
    print(f"Best model: {best_model_name}")
    print(f"Model + plots saved under: {OUTPUT_DIR}")
