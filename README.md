# House_Price_Prediction_Grid_Search_CV

An end-to-end machine learning project designed to clean, process, and analyze the **Bengaluru House Price Dataset** to build highly accurate regression pipelines that estimate real estate valuations based on physical characteristics and geographical metadata.

---

## 📊 Dataset Insights & Architecture
The underlying source data (`Bengaluru_House_Data.csv`) contains **13,320 operational observations** spanning 9 structural attributes:
* `area_type`: Structural breakdown of real estate categories (Super built-up, Plot, Built-up, Carpet Area).
* `availability`: Move-in readiness windows or explicit dates.
* `location`: Specific sub-localities in Bengaluru (1,305 unique values).
* `size`: Property dimensions (BHK/Bedroom counts ranging up to 43 rooms).
* `society`: Residential layout/housing complex names.
* `total_sqft`: Continuous floor area measurement (containing mixed string representations, ranges, and unit flags).
* `bath` / `balcony`: Numerical indicators for internal installations.
* `price`: **Target Vector** denominated in Lakhs (₹).

---

## 🛠️ Data Engineering & Pipeline Transformation
The pipeline executes systematic transformations to clean and prepare inputs for high-performance estimators:

1.  **Dimensional Restructuring & Pruning**:
    * Dropped `society` and `availability` due to high sparsity (~41% missing values) and low predictive weights.
    * Enforced row-wise drops for missing values localized inside critical fields (`location`, `size`).
2.  **Imputation Strategies**:
    * Leveraged statistical medians to handle null indicators gracefully within continuous domains (`bath`, `balcony`, `total_sqft`).
3.  **Complex Parser Implementation**:
    * Designed a functional text transformation system (`convert_sqft`) capable of parsing range boundaries (e.g., `'1000 - 1285'` mapped to average calculation `1142.5`) and dirty unit strings into computational `float64` elements.
4.  **Categorical & Structural Normalization**:
    * Standardized the multi-format string column `size` using a uniform categorical mapping dictionary to handle numeric room indexes uniformly (`'2 BHK'`, `'4 Bedroom'`, `'1 RK'` $\rightarrow$ explicit ordinal integer representations).
    * Applied Scikit-Learn's `LabelEncoder` to translate structural `area_type` states into vectorized configurations.

---

## 📈 Modeling & Performance Matrix
The workbook implements a comprehensive comparison across a suite of regression architectures (`train_test_split`). Below is the evaluation tracking matrix obtained from your codebase:

| Estimator / Baseline Model | $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | 0.5045 | 46.0840 | 110.4751 |
| **Support Vector Regressor (SVR)** | 0.2902 | 44.3075 | 132.2277 |
| **Decision Tree Regressor** | 0.4811 | 40.3654 | 113.0593 |
| **K-Neighbors Regressor** | 0.6013 | 39.2593 | 99.1017 |
| **Random Forest Regressor** | 0.6160 | 38.0717 | 97.2534 |
| **Gradient Boosting Regressor (Base)** | 0.6189 | 38.8787 | 96.8968 |
| **Optimized Gradient Boosting (Final)** | **0.6523** | **38.4168** | **92.5508** |

### 🔧 Hyperparameter Optimization
To maximize variance capture and minimize generalization error, a `RandomizedSearchCV` exploration was conducted over the `GradientBoostingRegressor` parameters space. 

The **Championship Configuration** deployed for the final pipeline is:
```python
model7 = GradientBoostingRegressor(
    learning_rate=0.01,
    max_depth=5,
    min_samples_leaf=4,
    min_samples_split=5,
    n_estimators=300,
    subsample=0.8,
    random_state=42
)
