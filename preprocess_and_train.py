# preprocess_and_train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# 1. Load the dataset
df = pd.read_csv("Crop_recommendation.csv")

# 2. Drop rows with missing values (optional)
df.dropna(inplace=True)

# 3. Features and label
features = ['N', 'P', 'K', 'temperature', 'humidity','rainfall','ph']
X = df[features]
y = df['label']  # change this to the actual column name like 'crop' or 'label'

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train the model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 6. Save the trained model
joblib.dump(model, 'crop_predictor1.pkl')

print("✅ Model trained and saved as crop_predictor.pkl")
