import pandas as pd
import joblib

# Load model
model = joblib.load("models/disease_model.pkl")

# Load dataset
df = pd.read_csv("dataset/Training.csv")
df = df.drop(columns=["Unnamed: 133"])

# Get symptoms
symptoms = list(df.drop(columns=["prognosis"]).columns)

print("\n===== Disease Prediction System =====")

# Ask for symptom numbers
print("\nEnter symptom numbers separated by commas.")
print("Example: 1,2,3")

user_input = input("\nYour symptoms: ")

# Convert input to numbers
numbers = user_input.split(",")

# Create all-zero input
data = [0] * len(symptoms)

# Mark selected symptoms
for value in numbers:
    value = value.strip()

    if value.isdigit():
        number = int(value)

        if 1 <= number <= len(symptoms):
            data[number - 1] = 1

# Create DataFrame
input_data = pd.DataFrame([data], columns=symptoms)

# Predict
result = model.predict(input_data)

print("\n================================")
print("Predicted disease:", result[0])
print("================================")
