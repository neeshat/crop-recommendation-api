import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

# ডেটাসেট লোড করুন
data = pd.read_csv('crop_data.csv')

# ফিচার ও লেবেল আলাদা করুন
X = data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = data['label']

# ট্রেইন-টেস্ট স্প্লিট
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# CatBoost মডেল তৈরি ও ট্রেইন
model = CatBoostClassifier(iterations=100, depth=5, learning_rate=0.1, loss_function='MultiClass', verbose=0)
model.fit(X_train, y_train)

# মডেল সংরক্ষণ
model.save_model("crop_recommendation.cbm")

# Accuracy দেখতে চাইলে
accuracy = model.score(X_test, y_test)
print(f"Test Accuracy: {accuracy}")