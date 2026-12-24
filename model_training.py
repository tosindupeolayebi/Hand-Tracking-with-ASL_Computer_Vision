import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = pd.read_csv("hand_data.csv")
pd.set_option("display.width", 200)


def normalise(points):
    """Make landmarks independent of where the hand is and how big it looks."""
    points = points.reshape(21, 3)
    points = points - points[0]                          # wrist becomes (0, 0, 0)
    points = points / np.linalg.norm(points, axis=1).max()  # same scale
    return points.flatten()


columns = data.drop(columns=["label", "session"]).to_numpy()
X = np.array([normalise(row) for row in columns])
y = data["label"].to_numpy()
sessions = data["session"].to_numpy()
labels = sorted(set(y))

for test_session in np.unique(sessions):
    test = sessions == test_session
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X[~test], y[~test])
    predicted = model.predict(X[test])
    print(f"\nTested on session {test_session}: "
          f"accuracy {accuracy_score(y[test], predicted):.1%}")
    print("Rows = true letter, columns = predicted letter")
    print(pd.DataFrame(confusion_matrix(y[test], predicted, labels=labels),
                       index=labels, columns=labels))

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
joblib.dump(model, "asl_model.joblib")
print("\nSaved asl_model.joblib")
