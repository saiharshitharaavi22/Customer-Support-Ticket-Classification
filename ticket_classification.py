import pandas as pd

# Read the dataset
data = pd.read_csv("Customer_support_tickets_200k.csv")

# Display first 5 rows
print("First 5 rows of the dataset:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Display column names
print("\nColumn Names:")
print(data.columns)

# Display missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Select features and target

X = data[["issue_complexity_score"]]
y = data["customer_satisfaction_score"]
print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)