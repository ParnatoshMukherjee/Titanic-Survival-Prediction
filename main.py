from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# Loading dataset
df = pd.read_csv("dataset/train.csv")

# Display first 5 rows
print(df.head())

# Display number of rows and columns
print(df.shape)

# Display column information
print(df.info())

# Check missing values
print(df.isnull().sum())

# Statistical summary
print(df.describe())

# Selecting features (input)
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]

# Selecting target (output)
y = df['Survived']

print(X.head())
print(y.head())# Selecting features (input)
X = df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]

# Selecting target (output)
y = df['Survived']

print(X.head())
print(y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.impute import SimpleImputer

# Create an imputer
imputer = SimpleImputer(strategy='median')

# Fill missing Age values
df[['Age']] = imputer.fit_transform(df[['Age']])

# Check missing values again
print(df.isnull().sum())

from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False)

encoded_sex = encoder.fit_transform(df[['Sex']])

print(encoded_sex[:5])
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
numeric_features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare']

categorical_features = ['Sex']

numeric_transformer = SimpleImputer(strategy='median')

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42
    ))
])

model.fit(X_train, y_train)
print("Model training completed!")

# Make predictions using testing data
y_pred = model.predict(X_test)

print(y_pred[:10])

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

# Check training accuracy
train_predictions = model.predict(X_train)

train_accuracy = accuracy_score(y_train, train_predictions)

print("Training Accuracy:", train_accuracy * 100, "%")
print("Testing Accuracy:", accuracy * 100, "%")


# Load Kaggle test dataset
test_df = pd.read_csv("dataset/test.csv")

print(test_df.head())
print(test_df.shape)

# Select features for prediction
X_new = test_df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]

# Predict survival
new_predictions = model.predict(X_new)

print(new_predictions[:418])  # Display first 418 predictions


# Train on the complete training dataset
model.fit(X, y)

print("Final model trained on all 891 passengers!")
