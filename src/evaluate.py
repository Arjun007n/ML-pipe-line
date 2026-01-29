from sklearn.metrics import roc_auc_score, f1_score

def evaluate(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    return {
        "roc_auc": roc_auc_score(y_test, probs),
        "f1": f1_score(y_test, preds)
    }
