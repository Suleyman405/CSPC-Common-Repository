import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/concrete.csv")

print(df.head())

print("\nDuplicates:")
print(df.duplicated().sum())

print("\nMissing values:")
print(df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)

X = df.drop(columns=["strength"])
y = df["strength"]

print("\nStatistics:")
print(df.describe())

plt.figure(figsize=(7, 5))
plt.scatter(df["cement"], df["strength"])
plt.xlabel("Cement")
plt.ylabel("Strength")
plt.title("Concrete Strength vs Cement")
plt.savefig("strength_vs_cement.png")
plt.show()

plt.figure(figsize=(7, 5))
plt.scatter(df["age"], df["strength"])
plt.xlabel("Age")
plt.ylabel("Strength")
plt.title("Concrete Strength vs Age")
plt.savefig("strength_vs_age.png")
plt.show()
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Linear Regression Results:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

poly_model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

poly_model.fit(X_train, y_train)

y_pred_poly = poly_model.predict(X_test)

print("\nPolynomial Regression Results:")
print("MAE:", mean_absolute_error(y_test, y_pred_poly))
print("MSE:", mean_squared_error(y_test, y_pred_poly))
print("R2:", r2_score(y_test, y_pred_poly))
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

y_class = (df["strength"] >= 40).astype(int)

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class,
    test_size=0.2,
    random_state=42,
    stratify=y_class
)

print("\nClass proportions:")
print(y_class.value_counts(normalize=True))

K_values = [1, 3, 5, 7, 15, 25, 51, 101]

train_scores = []
test_scores = []

for k in K_values:
    knn = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    knn.fit(Xc_train, c_train)

    train_scores.append(knn.score(Xc_train, c_train))
    test_scores.append(knn.score(Xc_test, c_test))

    print(
        "K =", k,
        "| Train accuracy:", knn.score(Xc_train, c_train),
        "| Test accuracy:", knn.score(Xc_test, c_test)
    )

plt.figure(figsize=(8, 5))
plt.plot(K_values, train_scores, marker="o", label="Train")
plt.plot(K_values, test_scores, marker="o", label="Test")
plt.xscale("log")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy vs K")
plt.legend()
plt.savefig("knn_accuracy.png")
plt.show()
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

best_k = K_values[test_scores.index(max(test_scores))]

best_knn = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=best_k)
)

best_knn.fit(Xc_train, c_train)

best_depth = 5

best_tree = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=best_depth,
    min_samples_leaf=1,
    random_state=0
)

best_tree.fit(Xc_train, c_train)

knn_predictions = best_knn.predict(Xc_test)
tree_predictions = best_tree.predict(Xc_test)

def evaluate_model(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    print("\n", name)
    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)
    print("TN:", tn)
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall:", recall_score(y_true, y_pred, zero_division=0))
    print("F1:", f1_score(y_true, y_pred, zero_division=0))

evaluate_model("KNN", c_test, knn_predictions)
evaluate_model("Decision Tree", c_test, tree_predictions)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression

print("\nRaw Linear Regression Coefficients:")

raw_coefficients = pd.Series(
    model.coef_,
    index=X.columns
).sort_values(key=abs, ascending=False)

print(raw_coefficients)

scaled_model = make_pipeline(
    StandardScaler(),
    LinearRegression()
)

scaled_model.fit(X_train, y_train)

standardized_coefficients = pd.Series(
    scaled_model.named_steps["linearregression"].coef_,
    index=X.columns
).sort_values(key=abs, ascending=False)

print("\nStandardized Coefficients:")
print(standardized_coefficients)

print("\nDecision Tree Feature Importance:")

tree_importance = pd.Series(
    best_tree.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(tree_importance)

knn_permutation = permutation_importance(
    best_knn,
    Xc_test,
    c_test,
    n_repeats=10,
    random_state=42,
    scoring="accuracy"
)

knn_importance = pd.Series(
    knn_permutation.importances_mean,
    index=X.columns
).sort_values(ascending=False)

print("\nKNN Permutation Importance:")
print(knn_importance)

tree_permutation = permutation_importance(
    best_tree,
    Xc_test,
    c_test,
    n_repeats=10,
    random_state=42,
    scoring="accuracy"
)

tree_permutation_importance = pd.Series(
    tree_permutation.importances_mean,
    index=X.columns
).sort_values(ascending=False)

print("\nDecision Tree Permutation Importance:")
print(tree_permutation_importance)

importance_data = {
    "Linear Regression": standardized_coefficients.abs(),
    "Decision Tree": tree_importance,
    "KNN Permutation": knn_importance,
    "Tree Permutation": tree_permutation_importance
}

for name, values in importance_data.items():
    plt.figure(figsize=(9, 5))
    values.sort_values().plot(kind="barh")
    plt.title(name)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(name.lower().replace(" ", "_") + ".png")
    plt.show()