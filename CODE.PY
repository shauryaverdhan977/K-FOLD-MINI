from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
import numpy as np

# Sample dataset
X = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y = np.array([10,20,30,40,50,60,70,80,90,100])

# Model
model = LinearRegression()

# K-Fold
kf = KFold(n_splits=5)

# Cross validation
scores = cross_val_score(model, X, y, cv=kf)

print("Scores:", scores)
print("Average Score:", scores.mean())