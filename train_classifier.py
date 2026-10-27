import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
from faces_db import load_faces

MODEL_PATH = "classifier.pkl"
MIN_EXAMPLES_PER_CLASS = 2

def main():
    encodings, names = load_faces()
    
    if len(encodings) == 0:
        print("No faces in the databases")
        return
    
    x = np.array(encodings)
    y = np.array(names)
    
    unique, counts = np.unique(y, return_counts=True)
    print("Examples per person")
    for name,count in zip(unique, counts):
        print(f"    {name}: {count}")
    
    too_few = unique[counts < MIN_EXAMPLES_PER_CLASS]
    if len(too_few) > 0:
        print(f"\nWarning: these people have fewer than {MIN_EXAMPLES_PER_CLASS} examples. This will hurt the accuracy\n")
        print(f"Enroll a few more captures\n")
    
    split_can = len(unique) > 1 and all(counts >= 2)
    if split_can:
        x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.25, random_state= 42, stratify= y)
    else:
        print("Not enough data per class to hold out a test set")
        x_train, y_train = x, y
        x_test, y_test = x, y
    
    clf = SVC(kernel="rbf", probability=True, C=1.0, gamma="scale")
    clf.fit(x_train,y_train)
    y_pred = clf.predict(x_test)
    print(f"\nTest accuracy: {accuracy_score(y_test,y_pred):.2%}")
    print(f"\nClassification report: {classification_report(y_test,y_pred, zero_division=0)}")
    
    clf.fit(x,y)
    joblib.dump(clf,MODEL_PATH)
    print(f"Saved to {MODEL_PATH}")
    
if __name__ == "__main__":
    main()