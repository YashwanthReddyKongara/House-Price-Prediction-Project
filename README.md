# 🏠 House Price Prediction Using Machine Learning

An end-to-end Machine Learning project that predicts house prices based on property characteristics such as area, bedrooms, bathrooms, stories, parking, amenities, preferred location, and furnishing status.

The project covers the complete Machine Learning workflow — from data cleaning and exploratory data analysis to model training, evaluation, hyperparameter tuning, prediction, model saving, and deployment using Streamlit.

---

## 📌 Project Overview

House prices depend on several factors such as property size, number of bedrooms and bathrooms, location preferences, parking availability, furnishing status, and additional facilities.

The objective of this project is to develop a Machine Learning regression model that can learn patterns from historical housing data and predict the estimated price of a new house.

### Project Workflow

```text
Housing Dataset
      ↓
Data Understanding
      ↓
Data Cleaning
      ↓
Exploratory Data Analysis
      ↓
Feature Engineering & Encoding
      ↓
Train/Test Split
      ↓
Multiple Regression Models
      ↓
Model Evaluation
      ↓
Hyperparameter Tuning
      ↓
Final Model
      ↓
House Price Prediction
      ↓
Streamlit Web Application
```

---

## 🎯 Objectives

* Analyze and understand housing data.
* Clean and validate the dataset.
* Perform Exploratory Data Analysis (EDA).
* Identify important factors affecting house prices.
* Visualize relationships between property features and price.
* Encode categorical variables.
* Build multiple Machine Learning regression models.
* Compare model performance using appropriate evaluation metrics.
* Perform hyperparameter tuning.
* Select the best-performing model.
* Analyze feature importance.
* Predict prices for new houses.
* Save the trained Machine Learning model.
* Build an interactive Streamlit web application.

---

## 📊 Dataset

The project uses the `Housing(2).csv` dataset.

### Dataset Size

* **Rows:** 545
* **Columns:** 13
* **Target Variable:** `price`

### Features

| Feature            | Description                                        | Type        |
| ------------------ | -------------------------------------------------- | ----------- |
| `area`             | Area of the house                                  | Numerical   |
| `bedrooms`         | Number of bedrooms                                 | Numerical   |
| `bathrooms`        | Number of bathrooms                                | Numerical   |
| `stories`          | Number of stories                                  | Numerical   |
| `mainroad`         | Whether the property is connected to the main road | Categorical |
| `guestroom`        | Whether a guest room is available                  | Categorical |
| `basement`         | Whether a basement is available                    | Categorical |
| `hotwaterheating`  | Whether hot water heating is available             | Categorical |
| `airconditioning`  | Whether air conditioning is available              | Categorical |
| `parking`          | Number of parking spaces                           | Numerical   |
| `prefarea`         | Whether the property is in a preferred area        | Categorical |
| `furnishingstatus` | Furnishing condition of the property               | Categorical |
| `price`            | House price — target variable                      | Numerical   |

---

# 🛠️ Technologies Used

### Programming Language

* Python

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn

### Model Persistence

* Joblib

### Web Application

* Streamlit

### Development Environment

* Jupyter Notebook
* VS Code / PyCharm (optional)

---

# 📂 Project Structure

```text
House_Price_Prediction/
│
├── Housing(2).csv
│
├── House_Price_Prediction.ipynb
│
├── house_price_prediction_model.pkl
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

### File Description

| File                               | Purpose                               |
| ---------------------------------- | ------------------------------------- |
| `Housing(2).csv`                   | Original housing dataset              |
| `House_Price_Prediction.ipynb`     | Complete Data Science and ML workflow |
| `house_price_prediction_model.pkl` | Trained Machine Learning model        |
| `app.py`                           | Streamlit web application             |
| `requirements.txt`                 | Required Python libraries             |
| `README.md`                        | Project documentation                 |

---

# 🔍 Exploratory Data Analysis

The project performs several EDA operations to understand the housing market.

### 1. House Price Distribution

The distribution of house prices is analyzed using a histogram and KDE plot.

### 2. Area vs Price

A scatter plot is used to analyze the relationship between property area and house price.

### 3. Bedrooms vs Price

Box plots are used to compare prices across different numbers of bedrooms.

### 4. Bathrooms vs Price

The relationship between number of bathrooms and house prices is analyzed.

### 5. Stories vs Price

Prices are compared across different numbers of stories.

### 6. Parking vs Price

The impact of parking availability on house prices is analyzed.

### 7. Categorical Features

The following features are analyzed against house price:

* Main Road
* Guest Room
* Basement
* Hot Water Heating
* Air Conditioning
* Preferred Area
* Furnishing Status

### 8. Correlation Analysis

A correlation heatmap is used to identify relationships between numerical features and house price.

---

# 🧹 Data Preprocessing

The following preprocessing steps are performed:

### Missing Value Check

```python
df.isnull().sum()
```

### Duplicate Check

```python
df.duplicated().sum()
```

Duplicate records are removed when present.

### Categorical Encoding

Categorical features are converted into numerical representations using One-Hot Encoding.

For example:

```text
furnishingstatus
        ↓
One-Hot Encoding
        ↓
furnished / semi-furnished / unfurnished
```

### Feature Scaling

Numerical features are standardized using `StandardScaler` where required.

The preprocessing is implemented using a Scikit-learn `Pipeline` and `ColumnTransformer` to ensure consistent transformations during both training and prediction.

---

# 🤖 Machine Learning Models

Multiple regression algorithms are trained and compared.

## 1. Linear Regression

Used as a baseline model.

```text
Simple and interpretable
```

## 2. Decision Tree Regressor

Captures nonlinear relationships between property features and price.

## 3. Random Forest Regressor

Uses multiple decision trees to improve prediction performance and reduce overfitting.

## 4. Gradient Boosting Regressor

Builds models sequentially to reduce prediction errors and capture complex relationships.

---

# 📏 Model Evaluation

The models are evaluated using three primary metrics.

## Mean Absolute Error — MAE

Measures the average absolute difference between actual and predicted prices.

```text
Lower MAE = Better
```

## Root Mean Squared Error — RMSE

Penalizes larger prediction errors more strongly.

```text
Lower RMSE = Better
```

## R² Score

Measures the proportion of variance in house prices explained by the model.

```text
Higher R² = Better
```

### Model Comparison

The project compares:

```text
Linear Regression
        ↓
Decision Tree
        ↓
Random Forest
        ↓
Gradient Boosting
```

The final model is selected based on overall performance across MAE, RMSE, and R² rather than relying on a single metric.

---

# ⚙️ Hyperparameter Tuning

After comparing the initial models, Random Forest is tuned using `RandomizedSearchCV`.

Parameters considered include:

```text
n_estimators
max_depth
min_samples_split
min_samples_leaf
max_features
```

Cross-validation is used to obtain a more reliable estimate of model performance.

For faster execution on the relatively small dataset, the project can use:

```python
n_iter = 6
cv = 3
```

This reduces training time while still providing useful hyperparameter optimization.

---

# 📈 Model Analysis

The final model is further analyzed using:

### Actual vs Predicted Plot

Compares actual house prices against predicted prices.

Ideally, predictions should be close to the diagonal reference line.

### Residual Analysis

Residuals are calculated as:

```text
Residual = Actual Price - Predicted Price
```

The residual distribution is analyzed to understand prediction errors.

### Feature Importance

Tree-based models are used to identify which features contribute most strongly to price predictions.

This helps answer:

> Which property characteristics are most influential when estimating house prices?

---

# 🏡 New House Price Prediction

The project provides a prediction function where users can enter details such as:

```text
Area
Bedrooms
Bathrooms
Stories
Main Road
Guest Room
Basement
Hot Water Heating
Air Conditioning
Parking
Preferred Area
Furnishing Status
```

The trained model then generates an estimated house price.

Example:

```text
Input
-----
Area: 5000
Bedrooms: 3
Bathrooms: 2
Stories: 2
Parking: 2
Air Conditioning: Yes
Preferred Area: Yes
Furnishing: Semi-furnished

        ↓

Machine Learning Model

        ↓

Estimated House Price
```

---

# 🌐 Streamlit Web Application

The trained model is connected to a Streamlit interface.

The application allows users to enter house characteristics through an interactive web interface and receive a predicted price.

### Streamlit Flow

```text
User
 ↓
Enter House Details
 ↓
Streamlit
 ↓
Saved ML Model
 ↓
Prediction
 ↓
Estimated House Price
```

---

# 🚀 How to Run the Project

## 1. Clone the Repository

```bash
git clone <your-github-repository-url>
```

Navigate to the project:

```bash
cd House_Price_Prediction
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv venv
```

Activate:

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not available:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib streamlit
```

---

# 📓 Run the Jupyter Notebook

Start Jupyter:

```bash
jupyter notebook
```

Open:

```text
House_Price_Prediction.ipynb
```

Run all cells from top to bottom.

The notebook will:

1. Load the dataset.
2. Clean the data.
3. Perform EDA.
4. Train ML models.
5. Compare models.
6. Tune the Random Forest model.
7. Evaluate the final model.
8. Save:

```text
house_price_prediction_model.pkl
```

---

# 🌐 Run the Streamlit Application

After the model file has been generated:

```bash
streamlit run app.py
```

The application will normally be available at:

```text
http://localhost:8501
```

Open the address in your browser.

---

# 💡 Key Business Insights

The project can help answer questions such as:

* Does larger property area generally result in higher prices?
* How does the number of bedrooms affect price?
* Does having more bathrooms increase property value?
* Does air conditioning influence house prices?
* Does preferred-area status affect pricing?
* Does furnishing status influence the estimated price?
* Which features are most important for predicting house prices?

These insights make the project more than just a prediction model — it becomes a small **housing market analysis system**.

---

# ⚠️ Limitations

* The dataset contains only 545 records.
* The model is limited to the features available in the dataset.
* Real-world house prices can depend on many additional factors such as exact location, neighborhood quality, property age, nearby schools, transportation, market conditions, and economic factors.
* The predicted price should be treated as an estimate rather than a professional property valuation.
* Model performance may change when applied to a different housing market or dataset.

---

# 🔮 Future Improvements

The project can be extended by adding:

### 1. More Features

Include:

* Location
* Property age
* Land area
* Distance from city center
* Nearby schools
* Nearby hospitals
* Public transport availability

### 2. Advanced Models

Experiment with:

* XGBoost
* LightGBM
* CatBoost
* Gradient Boosting
* Stacking/ensemble models

### 3. Explainable AI

Add SHAP to explain individual house-price predictions.

### 4. Interactive Dashboard

Add:

* Model performance dashboard
* Feature importance visualization
* Price distribution
* Prediction history
* Interactive charts

### 5. Deployment

Deploy the Streamlit application using a cloud hosting platform.

---

# 📌 Skills Demonstrated

This project demonstrates practical experience with:

```text
Python
│
├── Pandas
├── NumPy
│
Data Science
│
├── Data Cleaning
├── Exploratory Data Analysis
├── Data Visualization
├── Correlation Analysis
│
Machine Learning
│
├── Regression
├── Train/Test Split
├── Cross Validation
├── Hyperparameter Tuning
├── Model Evaluation
└── Feature Importance
│
Deployment
│
├── Joblib
└── Streamlit
```

---

# 👨‍💻 Author

**Yashwanth Reddy Kongara**

Engineering Graduate | Python | Machine Learning | Data Science

---

# ⭐ Project Highlights

* End-to-end Machine Learning project
* Real-world housing dataset
* Exploratory Data Analysis
* Multiple regression algorithms
* Model comparison
* Hyperparameter tuning
* Feature importance analysis
* New-house prediction
* Streamlit deployment
* Reusable saved ML model

---

## 📜 License

This project is intended for educational and portfolio purposes.
