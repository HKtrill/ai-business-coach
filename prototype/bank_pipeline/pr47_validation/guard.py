"""The fit-free replay guard. The accepted Step 4B guard (corrected_stage4.recovery4b.no_fits, unchanged) rejects
every Python call named fit, which also rejects the class indexing scikit-learn metrics perform with LabelEncoder or
LabelBinarizer (for example fbeta_score -> multilabel_confusion_matrix -> LabelEncoder.fit). Those encoders learn no
model. This guard allows exactly them when a scikit-learn metric calls them; every other fit stays forbidden."""
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

FITS = ("fit", "fit_transform", "fit_predict", "partial_fit")


def _sklearn(frame):
    parts = Path(frame.f_code.co_filename).parts
    return parts[parts.index("sklearn") + 1:] if "sklearn" in parts else None


def metric_labels(frame) -> bool:
    """A fit of sklearn/preprocessing/_label.py reached from sklearn.metrics through scikit-learn frames only."""
    if _sklearn(frame) != ("preprocessing", "_label.py"):
        return False
    caller = frame.f_back
    while caller is not None and (inner := _sklearn(caller)) is not None:
        if inner[0] == "metrics":
            return True
        caller = caller.f_back
    return False


@contextmanager
def no_fits():
    """Fail before any estimator fit in this process or newly spawned threads, metric label indexing excepted."""
    def reject(frame, event, arg):
        if event == "call" and frame.f_code.co_name in FITS and not metric_labels(frame):
            raise RuntimeError("fit forbidden: " + frame.f_code.co_filename)
    old, workers = sys.getprofile(), threading.getprofile()
    try:
        sys.setprofile(reject)
        threading.setprofile(reject)
        yield
    finally:
        sys.setprofile(old)
        threading.setprofile(workers)
