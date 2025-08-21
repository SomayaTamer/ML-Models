# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# 2. Load Dataset
data = pd.read_csv("ML/Student_Score_Prediction/StudentPerformanceFactors.csv")



# 3. Handle Missing Values
data['Teacher_Quality'].fillna(data['Teacher_Quality'].mode()[0], inplace=True)
data['Parental_Education_Level'].fillna(data['Parental_Education_Level'].mode()[0], inplace=True)
data['Distance_from_Home'].fillna(data['Distance_from_Home'].mode()[0], inplace=True)

# 4. Encode Categorical Features
le = LabelEncoder()
categorical_cols = ['Parental_Involvement', 'Access_to_Resources', 'Extracurricular_Activities',
                    'Motivation_Level', 'Internet_Access', 'Family_Income', 'Teacher_Quality',
                    'Peer_Influence', 'Learning_Disabilities', 'Parental_Education_Level', 'Distance_from_Home']
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

# One-Hot Encode non-ordinal categories
data = pd.get_dummies(data, columns=['Gender', 'School_Type'], drop_first=True)

# 5. Visualize Data 
# Scatter plot: Hours Studied vs Exam Score
plt.scatter(data['Hours_Studied'], data['Exam_Score'], color='blue')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.title('Hours Studied vs Exam Score')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()

# 6. Feature Selection
features = ['Hours_Studied', 'Attendance', 'Sleep_Hours', 'Previous_Scores',
            'Tutoring_Sessions', 'Physical_Activity', 'Parental_Involvement',
            'Access_to_Resources', 'Motivation_Level']
X = data[features]
y = data['Exam_Score']

# 7. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 8. Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 9. Make Predictions
y_pred = model.predict(X_test)

# 10. Evaluate Model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("Linear Regression Performance:")
print("Mean Squared Error:", round(mse, 2))
print("R^2 Score:", round(r2, 2))

# 11. Visualize Predictions
plt.scatter(y_test, y_pred, color='red')
plt.xlabel('Actual Scores')
plt.ylabel('Predicted Scores')
plt.title('Actual vs Predicted Exam Scores')
plt.show()

#Plot predictions against Hours Studied
plt.scatter(X_test['Hours_Studied'], y_test, color='blue', label='Actual')
plt.scatter(X_test['Hours_Studied'], y_pred, color='red', label='Predicted')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.title('Predicted vs Actual Scores by Hours Studied')
plt.show()

# ===========================
# Bonus: Polynomial Regression
# ===========================

# 12. Polynomial Regression (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)  # transform all features

# Split polynomial features
X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(
    X_poly, y, test_size=0.2, random_state=42
)

# Train the polynomial regression model
poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train_poly)

# Make predictions
y_poly_pred = poly_model.predict(X_test_poly)

# Evaluate Polynomial Regression
mse_poly = mean_squared_error(y_test_poly, y_poly_pred)
r2_poly = r2_score(y_test_poly, y_poly_pred)

print("Polynomial Regression Performance:")
print("Mean Squared Error:", round(mse_poly, 2))
print("R^2 Score:", round(r2_poly, 2))

# Visualize Polynomial Regression Predictions vs Actual
plt.scatter(y_test_poly, y_poly_pred, color='green')
plt.xlabel('Actual Scores')
plt.ylabel('Predicted Scores')
plt.title('Polynomial Regression: Actual vs Predicted Exam Scores')
plt.show()

# Optional: Plot predictions vs Hours Studied
# Note: We need to use the original Hours_Studied column
plt.scatter(X_test['Hours_Studied'], y_test_poly, color='blue', label='Actual')
plt.scatter(X_test['Hours_Studied'], y_poly_pred, color='green', label='Predicted')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.title('Polynomial Regression: Predicted vs Actual Scores by Hours Studied')
plt.show()
