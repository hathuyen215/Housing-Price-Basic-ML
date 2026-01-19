#Import & config

import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# Load data
datapath = "input/train.csv"
testpath = "input/test.csv"
train = pd.read_csv(datapath)
test = pd.read_csv(testpath)
print("\nDataset shape:", train.shape)

# Feature Selection

num_feature = ["OverallQual", "GrLivArea", "TotalBsmtSF", "GarageCars", "1stFlrSF", "FullBath", "YearBuilt", "YearRemodAdd"]
cat_feature = ["Neighborhood", "KitchenQual"]
target = "SalePrice"
X = train[num_feature + cat_feature]
y = train[target]
X_test = test[num_feature + cat_feature]
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=0)

# Data visualization
print("\nVisualizing data...")

plt.figure()
plt.scatter(train["GrLivArea"], train["SalePrice"], alpha=0.5)
plt.xlabel("GrLivArea")
plt.ylabel("SalePrice")
plt.title("Living Area vs Sale Price")
plt.tight_layout()
plt.savefig("figure/scatter_area_vs_price.png")
plt.close()

# Preprocessing
# 1. Missing values
# -- Numeric Features --

my_num_imputer = SimpleImputer(strategy='mean')
X_train_num = pd.DataFrame(my_num_imputer.fit_transform(X_train[num_feature]))
X_valid_num = pd.DataFrame(my_num_imputer.transform(X_valid[num_feature]))

# -- Categorical Features --

my_cat_imputer = SimpleImputer(strategy='most_frequent')
X_train_cat = my_cat_imputer.fit_transform(X_train[cat_feature])
X_valid_cat = my_cat_imputer.transform(X_valid[cat_feature])
# 2. Categorical 
# -- One Hot Encoding --

my_onehot_encoding = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_train_cat_encode = pd.DataFrame(my_onehot_encoding.fit_transform(X_train_cat))
X_valid_cat_encode = pd.DataFrame(my_onehot_encoding.transform(X_valid_cat))

# 3. Combine numberic + categorical

X_train_final = pd.concat([X_train_num, X_train_cat_encode], axis = 1)
X_valid_final = pd.concat([X_valid_num, X_valid_cat_encode], axis = 1)
# Build Models

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=0),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=0)
}

# Train & Evaluate

result = []

for name, model in models.items():
    model.fit(X_train_final, y_train)
    prediction = model.predict(X_valid_final)
    mae = mean_absolute_error(y_valid, prediction)
    print("\n")
    print(name, "Validation Mean", mae)
    result.append({"Model": name, "MAE":mae})

# Compare Models

result_df = pd.DataFrame(result)
print("\n-----Model Comparision (MAE)--------")
print(result_df)

# Visualization

plt.figure()
sns.barplot(x="Model", y="MAE", data=result_df)
plt.title("Model Comparison (Validation MAE)")
plt.ylabel("MAE")
plt.xlabel("Model")
plt.tight_layout()
plt.savefig("figure/model_comparison_mae.png")
plt.close()

# Choose best model

best_model_name = result_df.loc[result_df["MAE"].idxmin(), "Model"]
print("\nBest model based on validation:", best_model_name)
best_model = models[best_model_name]

# Train with full data

X_full_num = pd.DataFrame(my_num_imputer.fit_transform(X[num_feature]))
X_full_cat = my_cat_imputer.fit_transform(X[cat_feature])
X_full_cat_encode = pd.DataFrame(my_onehot_encoding.fit_transform(X_full_cat))
X_full_final = pd.concat([X_full_num, X_full_cat_encode], axis = 1)
best_model.fit(X_full_final, y)

# Prepare test data

X_test_num = pd.DataFrame(my_num_imputer.transform(test[num_feature]))
X_test_cat = my_cat_imputer.transform(test[cat_feature])
X_test_cat_encode = pd.DataFrame(my_onehot_encoding.transform(X_test_cat))
X_test_final = pd.concat([X_test_num, X_test_cat_encode], axis = 1)
# Predict with test

final_prediction = best_model.predict(X_test_final)

print("\nFinal prediction with test data:", final_prediction)

