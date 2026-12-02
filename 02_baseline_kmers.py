from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from genomic_benchmarks.dataset_getters.pytorch_datasets import HumanNontataPromoters

train = HumanNontataPromoters(split="train", version=0)
test = HumanNontataPromoters(split="test", version=0)

X_train = [train[i][0] for i in range(len(train))]
y_train = [train[i][1] for i in range(len(train))]
X_test = [test[i][0] for i in range(len(test))]
y_test = [test[i][1] for i in range(len(test))]

vec = CountVectorizer(analyzer="char", ngram_range=(4, 4))  # k-mers de taille 4
Xtr = vec.fit_transform(X_train)
Xte = vec.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(Xtr, y_train)

pred = model.predict(Xte)
proba = model.predict_proba(Xte)[:, 1]
print("Accuracy :", accuracy_score(y_test, pred))
print("AUC-ROC  :", roc_auc_score(y_test, proba))
