import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from scipy.stats import normaltest
# Set Streamlit page configuration
st.set_page_config(page_title="Diabetes Prediction App for Females", layout="wide")
# Title and description of the app
st.title("🩺 Diabetes Risk Prediction for Females")
st.write("This app predicts the risk of diabetes specifically for females using the Pima Diabetes Dataset.")
# Load the dataset
try:
    df = pd.read_csv("diabetes.csv")
    st.success("Dataset loaded successfully!")
except FileNotFoundError:
    st.error("The file 'diabetes.csv' is not found in this directory. Please upload the dataset.")
    st.stop()  # Stop execution if the dataset is not found
# Validate dataset columns
required_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
if not all(col in df.columns for col in required_columns):
    st.error(f"The dataset must contain the following columns: {', '.join(required_columns)}")
    st.stop()
# Handle missing or zero values
# Replace zero values in critical columns with the column mean
zero_value_columns = []
for col in ['Glucose', 'BloodPressure', 'BMI', 'Age']:
    if (df[col] == 0).any():
        zero_value_columns.append(col)
        df[col] = df[col].replace(0, df[col].mean())

# Display a summary of preprocessing
if zero_value_columns:
    st.info(f"The following columns contained zero values and were replaced with the column mean: {', '.join(zero_value_columns)}")
    st.success("Preprocessing completed successfully!")
# Section 1: Dataset Preview
st.subheader("1️⃣ Dataset Preview")
st.dataframe(df.head())
# Section 2: Descriptive Statistics
st.subheader("2️⃣ Descriptive Statistics")
st.write(df.describe())
st.write("Skewness of features:")
st.write(df.skew())
st.write("Kurtosis of features:")
st.write(df.kurt())
# Section 3: Correlation Heatmap
st.subheader("3️⃣ Correlation Heatmap")
fig, ax = plt.subplots()
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

# Section 4: Boxplots for Key Features
st.subheader("4️⃣ Boxplots of Key Features")
for col in ['Glucose', 'BloodPressure', 'BMI', 'Age']:
    fig = px.box(df, y=col, title=f"Boxplot of {col}")
    st.plotly_chart(fig)

# Section 5: Scatterplots for Relationships
st.subheader("5️⃣ Scatterplots of Relationships")
fig = px.scatter(df, x="Glucose", y="BMI", color="Outcome", title="Glucose vs BMI")
st.plotly_chart(fig)

# Section 6: Confidence Intervals for Mean
st.subheader("6️⃣ Confidence Intervals for Mean")
for col in ['Glucose', 'BloodPressure', 'BMI', 'Age']:
    mean = df[col].mean()
    std = df[col].std()
    n = len(df[col])
    ci_lower = mean - 1.96 * (std / np.sqrt(n))
    ci_upper = mean + 1.96 * (std / np.sqrt(n))
    st.write(f"{col}: Mean = {mean:.2f}, 95% CI = [{ci_lower:.2f}, {ci_upper:.2f}]")

# Section 7: Probability Distribution and Hypothesis Testing
st.subheader("7️⃣ Probability Distribution and Hypothesis Testing")
for col in ['Glucose', 'BloodPressure', 'BMI', 'Age']:
    st.write(f"Normality test for {col}:")
    stat, p = normaltest(df[col])
    st.write(f"Statistic = {stat:.2f}, p-value = {p:.2f}")
    if p < 0.05:
        st.write(f"{col} is not normally distributed (reject null hypothesis).")
    else:
        st.write(f"{col} is normally distributed (fail to reject null hypothesis).")

# Section 8: Logistic Regression Model
st.subheader("8️⃣ Logistic Regression Model")

# Prepare features and target variable
X = df[['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age']]
y = df['Outcome']
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
# Train the logistic regression model
log_model = LogisticRegression(max_iter=200)
log_model.fit(X_train, y_train)
# Make predictions on the test set
y_pred = log_model.predict(X_test)
y_prob = log_model.predict_proba(X_test)[:, 1]
# Display confusion matrix and classification report
st.text("Confusion Matrix:")
st.write(confusion_matrix(y_test, y_pred))
st.text("Classification Report:")
st.text(classification_report(y_test, y_pred, zero_division=0))
# Section 9: ROC Curve
st.subheader("9️⃣ ROC Curve")
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
fig, ax = plt.subplots()
ax.plot(fpr, tpr, label=f"Logistic Regression (AUC = {roc_auc:.2f})")
ax.plot([0, 1], [0, 1], 'k--')
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve")
ax.legend()
st.pyplot(fig)
# Section 10: Make Prediction Based on User Input
st.subheader("🔢 Make Prediction")
# Input fields for user input
pregnancies = st.number_input("Pregnancies (required, 0 if none)", min_value=0)  # Required
glucose = st.number_input("Glucose (required)", min_value=1)
systolic_bp = st.number_input("Systolic Blood Pressure (e.g., 120, required)", min_value=1)
diastolic_bp = st.number_input("Diastolic Blood Pressure (e.g., 80, required)", min_value=1)
bmi = st.number_input("BMI (required)", min_value=0.1)
age = st.number_input("Age (required)", min_value=1)
# Calculate average blood pressure
bp = (systolic_bp + diastolic_bp) / 2
# Validate required inputs and make predictions
if st.button("Predict Diabetes"):
    if pregnancies < 0 or glucose <= 0 or systolic_bp <= 0 or diastolic_bp <= 0 or bmi <= 0 or age <= 0:
        st.error("All required fields (Pregnancies, Glucose, Systolic BP, Diastolic BP, BMI, and Age) must be filled with valid positive values!")
    else:
        # Prepare input data for prediction
        input_data = pd.DataFrame([[pregnancies, glucose, bp, bmi, age]], 
                                  columns=['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age'])

        # Make prediction
        prediction = log_model.predict(input_data)
        probability = log_model.predict_proba(input_data)[0][1]
        if prediction[0] == 1:
            st.error(f"⚠️ High Risk of Diabetes (Probability: {probability:.2f})")
        else:
            st.success(f"✅ Low Risk of Diabetes (Probability: {probability:.2f})")
