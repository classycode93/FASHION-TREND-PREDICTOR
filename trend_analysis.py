import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import pickle

# -----------------------------
# STEP 1: Load Dataset
# -----------------------------

print("Loading dataset...")

df = pd.read_csv("data/styles.csv", on_bad_lines='skip')

print("Original Dataset Shape:", df.shape)

# -----------------------------
# STEP 2: Select Important Columns
# -----------------------------

df = df[["gender","articleType","baseColour","season","year"]]

# -----------------------------
# STEP 3: Remove Missing Values
# -----------------------------

df = df.dropna()

print("Clean Dataset Shape:", df.shape)

# -----------------------------
# STEP 4: Trend Analysis
# -----------------------------

print("\nTop 10 Trending Clothing Types:")

clothing_trend = df["articleType"].value_counts()

print(clothing_trend.head(10))


print("\nTop 10 Trending Colors:")

color_trend = df["baseColour"].value_counts()

print(color_trend.head(10))


print("\nTop 10 Trending Seasons:")

season_trend = df["season"].value_counts()

print(season_trend.head(10))


# -----------------------------
# STEP 5: Visualization
# -----------------------------

plt.figure()

clothing_trend.head(10).plot(kind="bar")

plt.title("Top Trending Clothing Types")
plt.xlabel("Clothing Type")
plt.ylabel("Count")

plt.tight_layout()

plt.show()


plt.figure()

color_trend.head(10).plot(kind="bar")

plt.title("Top Trending Colors")
plt.xlabel("Color")
plt.ylabel("Count")

plt.tight_layout()

plt.show()


# -----------------------------
# STEP 6: Prepare Data for ML
# -----------------------------

print("\nPreparing data for machine learning...")

le_gender = LabelEncoder()
le_article = LabelEncoder()
le_color = LabelEncoder()
le_season = LabelEncoder()

df["gender"] = le_gender.fit_transform(df["gender"])
df["articleType"] = le_article.fit_transform(df["articleType"])
df["baseColour"] = le_color.fit_transform(df["baseColour"])
df["season"] = le_season.fit_transform(df["season"])

# Features
X = df[["gender","articleType","baseColour","season"]]

# Target
y = df["year"]

# -----------------------------
# STEP 7: Train ML Model
# -----------------------------

print("Training machine learning model...")

model = LinearRegression()

model.fit(X,y)

print("Model training complete")


# -----------------------------
# STEP 8: Save Model
# -----------------------------

pickle.dump(model, open("fashion_trend_model.pkl","wb"))

print("Model saved as fashion_trend_model.pkl")


# -----------------------------
# STEP 9: Test Prediction
# -----------------------------

print("\nTesting Prediction...")

sample_input = [[0,0,0,0]]

prediction = model.predict(sample_input)

print("Predicted Trend Year:", prediction[0])


# -----------------------------
# STEP 10: Save Clean Dataset
# -----------------------------

df.to_csv("data/clean_fashion_data.csv", index=False)

print("\nClean dataset saved to data/clean_fashion_data.csv")

print("\nProject execution complete!")