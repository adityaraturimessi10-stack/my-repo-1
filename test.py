import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("placement.csv")

plt.scatter(df['cgpa'], df['package'])
plt.xlabel("CGPA")
plt.ylabel("Placement (LPA)")
plt.show()

X = df[['cgpa']]      
y = df['package']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2
)

from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

single_pred = lr.predict(X_test.iloc[[1]])
print("Single prediction:", single_pred)

plt.scatter(df['cgpa'], df['package'])
plt.plot(X_train, lr.predict(X_train), color="red")
plt.xlabel("CGPA")
plt.ylabel("Placement (LPA)")
plt.show()

m = lr.coef_[0]
b = lr.intercept_

cgpa = 6.89
predicted_package = lr.predict(pd.DataFrame([[cgpa]], columns=['cgpa']))
print("Predicted package for CGPA 6.89:", predicted_package)
