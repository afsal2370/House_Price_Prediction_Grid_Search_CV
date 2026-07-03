# 🏠 Bengaluru House Price Prediction

A Machine Learning project that predicts house prices in Bengaluru using property features such as house size, total square feet, and number of bathrooms. The project includes data preprocessing, exploratory data analysis (EDA), feature engineering, model training, hyperparameter tuning, and model serialization.

---

## 📌 Project Overview

The objective of this project is to build a regression model that can accurately predict house prices based on selected property features.

The workflow includes:

- Data Understanding
- Data Cleaning
- Feature Engineering
- Categorical Encoding
- Exploratory Data Analysis (EDA)
- Model Training
- Model Evaluation
- Hyperparameter Tuning
- Model Saving

---

## 📂 Dataset

The dataset contains information about residential properties in Bengaluru, including:

- Area Type
- Location
- Size (BHK)
- Total Square Feet
- Number of Bathrooms
- Number of Balconies
- Price

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pickle

---

## 📊 Data Preprocessing

The following preprocessing steps were performed:

- Removed unnecessary columns
  - Society
  - Availability
- Handled missing values
- Converted `total_sqft` into numeric values
- Standardized the `size` column
- Encoded categorical variables
- Removed remaining null values

---

## 📈 Exploratory Data Analysis

EDA includes:

- Dataset information
- Missing value analysis
- Statistical summary
- Unique value inspection
- Correlation heatmap
- Feature correlation analysis

---

## 🤖 Machine Learning Models

The project experiments with several regression techniques including:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)
- K-Nearest Neighbors (KNN)
- Gradient Boosting Regressor

The final model is a **Gradient Boosting Regressor** optimized using **RandomizedSearchCV**.

---

## ⚙ Hyperparameter Tuning

Two optimization techniques were used:

- GridSearchCV
- RandomizedSearchCV

These methods were used to determine the best model parameters for improved prediction accuracy.

---

## 📏 Model Evaluation

The model is evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

---

## 💾 Model Saving

The trained model is saved using Pickle.

```python
import pickle

pickle.dump(model, open("model7.pkl", "wb"))
```

---

## 📁 Project Structure

```
Bengaluru-House-Price-Prediction/
│
├── Bangaluru_House_Price_Dataset.ipynb
├── model7.pkl
├── README.md
└── Bengaluru_House_Data.csv
```

---

## 🚀 How to Run

1. Clone the repository

```bash
git clone https://github.com/yourusername/Bengaluru-House-Price-Prediction.git
```

2. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Open the notebook

```bash
jupyter notebook
```

4. Run all notebook cells.

---

## 📌 Future Improvements

- Include Location as an encoded feature
- Build a Flask or Streamlit web application
- Deploy the model online
- Compare additional ensemble models such as XGBoost and LightGBM
- Perform advanced feature engineering

---

## 👨‍💻 Author

**Afsal**

Feel free to connect and contribute to this project.

---

## 📄 License

This project is for educational and learning purposes.
