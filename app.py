import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, average_precision_score

def main():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(5000,4))
    y=(x[:,0]+x[:,1]+rng.normal(size=5000)>3).astype(int)
    a,b,c,d=train_test_split(x,y,test_size=.25,stratify=y,random_state=42)
    model=RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42).fit(a,c)
    print(classification_report(d,model.predict(b),zero_division=0))
    print("Average precision:",average_precision_score(d,model.predict_proba(b)[:,1]))

if __name__=="__main__":
    main()
