import os
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             ConfusionMatrixDisplay, RocCurveDisplay)
from genomic_benchmarks.dataset_getters.pytorch_datasets import HumanNontataPromoters

os.makedirs("figures", exist_ok=True)

train = HumanNontataPromoters(split="train", version=0)
test = HumanNontataPromoters(split="test", version=0)

X_train = [train[i][0] for i in range(len(train))]
y_train = [train[i][1] for i in range(len(train))]
X_test = [test[i][0] for i in range(len(test))]
y_test = [test[i][1] for i in range(len(test))]

vec = CountVectorizer(analyzer="char", ngram_range=(4, 4))
Xtr = vec.fit_transform(X_train)
Xte = vec.transform(X_test)

models = {
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Random forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
}

fig, ax = plt.subplots(figsize=(6, 5))
for name, model in models.items():
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    print(f"{name}: accuracy={accuracy_score(y_test, pred):.3f}  AUC={roc_auc_score(y_test, proba):.3f}")

    RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)

    cm = ConfusionMatrixDisplay.from_predictions(y_test, pred)
    cm.ax_.set_title(f"Confusion matrix: {name}")
    cm.figure_.savefig(f"figures/confusion_{name.replace(' ', '_').lower()}.png", dpi=200)

ax.set_title("ROC curves")
fig.savefig("figures/roc_curves.png", dpi=200)
print("Figures saved in figures/")