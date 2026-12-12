"""LDA as a pair problem: works when the within-class scatter is singular.

Needs: pip install scikit-learn
"""
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import qpsvt

X, y = load_wine(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
sc = StandardScaler().fit(Xtr)
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

for method in ("exact", "qsvt"):
    print(f"PairLDA ({method}) accuracy:", qpsvt.PairLDA(method=method).fit(Xtr, ytr).score(Xte, yte))
print("scikit-learn LDA accuracy:   ", LinearDiscriminantAnalysis().fit(Xtr, ytr).score(Xte, yte))
