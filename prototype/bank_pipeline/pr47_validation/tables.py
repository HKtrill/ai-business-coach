"""Display only fields already published by Step 5B."""
import pandas as pd
from IPython.display import Image, display


def pictures(images, *names):
    for name in names:
        display(Image(data=images[name + ".png"], width=990))


def systems(e):
    rows = {}
    for arm, data in e["arms"].items():
        stats = e["systems"]["corrected." + arm]
        d = data["policies"]["native"]["pooled"]
        rows[arm] = {**stats["ranking"]["pooled"], **{k: d[k] for k in (
            "tp", "fp", "fn", "tn", "precision", "npv", "effective_recall", "f2", "automatic_loss")}}
    display(pd.DataFrame.from_dict(rows, orient="index"))
    display(pd.DataFrame.from_dict({
        name: dict(benefit=x["benefit"], interval=x["family"]["interval"], verdict=x["family"]["verdict"])
        for name, x in e["family"]["members"].items()}, orient="index"))


def stages(e):
    routes, changes = {}, []
    for arm, data in e["arms"].items():
        stage = data["stagewise"]
        routes[arm] = {**{name: d["rows"] for name, d in stage["routes"].items()},
                       **stage["complementarity"]["stage1_stage3_disagree"]}
        for transition, classes in stage["transitions"].items():
            for label, d in classes.items():
                changes.append([arm, transition, label, d["recoveries"], d["regressions"]])
    display(pd.DataFrame.from_dict(routes, orient="index").rename(columns={"rows": "disagreements"}))
    display(pd.DataFrame(changes, columns=["arm", "transition", "class", "recoveries", "regressions"]))


def operating_points(e):
    rows = []
    for arm, data in e["arms"].items():
        for name in ("native", "F.shared.reliability@0.60", "F.shared.reliability@0.80",
                     "F.shared.margin@0.80", "F.split.reliability.errors@0.80", "F.grid.reliability@0.80x0.90"):
            point = data["policies"][name]
            d = point.get("pooled", {})
            rows.append(dict(arm=arm, policy=name, status=point["status"],
                             **{key: d.get(key) for key in ("coverage", "precision", "npv", "effective_recall",
                                                           "selective_risk", "issued_positive", "issued_negative",
                                                           "abstained")}))
    with pd.option_context("display.max_columns", None):
        display(pd.DataFrame(rows))


def landscape(images):
    pictures(images, "coverage_metrics", "risk_coverage", "precision_recall", "independent_glass", "independent_opaque")
