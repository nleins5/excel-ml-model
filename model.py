import pandas as pd

df = pd.read_excel('student_scores.xlsx')# Read Excel file
print(df.head()) # View first 5 rows
print(df.describe())# View statistics

#Split features (X) và target(y)
X = df[['StudyHours', 'AttendanceRate', 'PreviousScore', 'SleepHours', 'Assignments']]
y = df['FinalScore']
print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

#Train/Test
from sklearn.model_selection import train_test_split

#80 for train, 20 for test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                                                    
print(f"\nTrain: {len(X_train)} rows")
print(f"Test: {len(X_test)} rows")

from sklearn.linear_model import LinearRegression

#Build model
model = LinearRegression()
model.fit(X_train, y_train)
print('\nTrained!')

#Evaluate model
from sklearn.metrics import mean_absolute_error, r2_score

#Predict on test set
y_pred = model.predict(X_test)
#Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Absolute Error: {mae}")
print(f"R² Score: {r2:.2f}")

print("\n Model Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef:.3f}")

#Try to predict a new student
import pandas as pd

new_student = pd.DataFrame({
    'StudyHours': [5],
    'AttendanceRate': [90],
    'PreviousScore': [80],
    'SleepHours': [7],
    'Assignments': [8]
})

predicted_score = model.predict(new_student)
print(f"\nPredicted Final Score for new student: {predicted_score[0]:.2f}") 
