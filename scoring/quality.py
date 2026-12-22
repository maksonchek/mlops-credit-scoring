from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_score, recall_score, roc_auc_score


def evaluate(labels, probabilities, threshold):
    classes = probabilities >= threshold
    auc = roc_auc_score(labels, probabilities)
    return {
        "roc_auc": float(auc), "gini": float(2 * auc - 1),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities)), "brier": float(brier_score_loss(labels, probabilities)),
        "precision": float(precision_score(labels, classes, zero_division=0)),
        "recall": float(recall_score(labels, classes, zero_division=0))
    }
