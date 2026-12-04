import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))

from app.predictor import DISCLAIMER, InputError, Predictor  # noqa: E402

st.set_page_config(
    page_title="Breast Cancer Diagnosis Support",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1240px;}
.hero {background: linear-gradient(135deg, #0f3d5e 0%, #1b6ca8 100%); color: #fff;
       padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.3rem;
       box-shadow: 0 6px 18px rgba(15, 61, 94, .18);}
.hero h1 {color: #fff !important; margin: 0; padding: 0; font-size: 1.85rem; font-weight: 700;}
.hero p {margin: .35rem 0 0; opacity: .88; font-size: .98rem;}
.card {background: #fff; border: 1px solid #e3e8ef; border-radius: 16px;
       padding: 1.3rem 1.5rem 1.2rem; box-shadow: 0 1px 4px rgba(16, 24, 40, .07);}
.eyebrow {font-size: .74rem; letter-spacing: .09em; text-transform: uppercase; color: #667085; font-weight: 600;}
.verdict {font-size: 2.3rem; font-weight: 800; line-height: 1.15; margin: .15rem 0 .45rem;}
.badge {display: inline-block; padding: .28rem .8rem; border-radius: 999px;
        font-size: .76rem; font-weight: 700; letter-spacing: .05em;}
.prob {font-size: 1.55rem; font-weight: 700; margin: .9rem 0 .7rem; color: #14213d;}
.prob span {font-size: .88rem; font-weight: 500; color: #667085; margin-left: .5rem;}
.bar {position: relative; height: 12px; border-radius: 999px; margin: 1.1rem 0 .4rem;
      background: linear-gradient(90deg, #2e9e6b 0%, #f2b134 55%, #d64545 100%);}
.marker {position: absolute; top: -6px; width: 5px; height: 24px; background: #101828;
         border-radius: 3px; transform: translateX(-50%); box-shadow: 0 0 0 2px #fff;}
.thr {position: absolute; top: -3px; width: 0; height: 18px; border-left: 2px dashed #101828;
      transform: translateX(-50%); opacity: .55;}
.scale {display: flex; justify-content: space-between; font-size: .75rem; color: #667085;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #e3e8ef; border-radius: 12px;
                          padding: .7rem 1rem; box-shadow: 0 1px 3px rgba(16, 24, 40, .05);}
[data-testid="stMetricLabel"] {color: #667085;}
.stTabs [data-baseweb="tab"] {font-weight: 600;}
.footer {text-align: center; color: #98a2b3; font-size: .8rem; margin-top: 2.2rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

BAND = {
    "low": ("#1f8a5b", "#e6f6ef", "Low risk"),
    "review": ("#a8650b", "#fdf3dc", "Needs review"),
    "high": ("#c0392b", "#fdecea", "High risk"),
}


@st.cache_resource(show_spinner="Loading model...")
def load_predictor() -> Predictor:
    return Predictor(ROOT / "backend" / "models")


def pretty(name: str) -> str:
    fix = {"auc": "AUC", "roc": "ROC", "pr": "PR", "se": "SE", "cv": "CV", "f1": "F1"}
    words = str(name).replace("_", " ").split()
    return " ".join(fix.get(w.lower(), w.capitalize()) for w in words)


def group_of(name: str) -> str:
    n = name.lower()
    if n.startswith("worst") or n.endswith("_worst"):
        return "Worst (largest) values"
    if n.endswith("_se") or n.endswith("_error") or n.endswith(" error"):
        return "Standard error"
    if n.startswith("mean") or n.endswith("_mean"):
        return "Mean values"
    return "Measurements"


def fmt(v) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return f"{v:.3f}"
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
        return f"{v[0]:.3f} to {v[1]:.3f}"
    if isinstance(v, dict):
        if "mean" in v and "std" in v:
            return f"{v['mean']:.3f} ± {v['std']:.3f}"
        if "mean" in v:
            return f"{v['mean']:.3f}"
        return ", ".join(f"{k}={fmt(x)}" for k, x in v.items())
    return str(v)


def result_card(res: dict) -> str:
    prob, thr = res["probability_malignant"], res["threshold"]
    color, bg, band_label = BAND.get(res["risk_band"], BAND["review"])
    return (
        '<div class="card">'
        '<div class="eyebrow">Model assessment</div>'
        f'<div class="verdict" style="color:{color}">{res["prediction"].capitalize()}</div>'
        f'<span class="badge" style="color:{color};background:{bg}">{band_label.upper()}</span>'
        f'<div class="prob">{prob:.1%}<span>probability of malignancy</span></div>'
        '<div class="bar">'
        f'<div class="thr" style="left:{thr * 100:.1f}%"></div>'
        f'<div class="marker" style="left:{prob * 100:.1f}%"></div>'
        "</div>"
        f'<div class="scale"><span>0</span><span>decision threshold {thr:.2f}</span><span>1</span></div>'
        "</div>"
    )


p = load_predictor()

st.markdown(
    '<div class="hero"><h1>Breast Cancer Diagnosis Support</h1>'
    f'<p>Machine-learning decision support from cell-nucleus measurements &nbsp;·&nbsp; '
    f'{p.meta.get("model_name", "model")} &nbsp;·&nbsp; v{p.version}</p></div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ sidebar
st.session_state.setdefault("reset", 0)
with st.sidebar:
    st.markdown("### Case input")
    sample_names = list(p.samples.keys()) or ["custom"]
    pick = st.selectbox(
        "Start from a sample case",
        sample_names,
        format_func=lambda s: s.replace("_", " ").title(),
    )
    if st.button("Reset values"):
        st.session_state["reset"] += 1
    st.markdown("---")
    st.caption("⚠️ " + DISCLAIMER)

defaults = p.samples.get(pick, {})
tab_predict, tab_perf, tab_about = st.tabs(["Prediction", "Model performance", "About"])

# ------------------------------------------------------------------ prediction
with tab_predict:
    result_area = st.container()

    st.markdown("#### Measurements")
    st.caption("Edit any value; the assessment above updates instantly. Hover a field to see the training range.")

    groups: dict[str, list[str]] = {}
    for fname in p.feature_names:
        groups.setdefault(group_of(fname), []).append(fname)
    order = ["Mean values", "Standard error", "Worst (largest) values", "Measurements"]
    groups = {k: groups[k] for k in order if k in groups}

    features: dict[str, float] = {}
    for gtab, (gname, names) in zip(st.tabs(list(groups.keys())), groups.items()):
        with gtab:
            cols = st.columns(3)
            for i, name in enumerate(names):
                r = p.ref[name]
                span = (r["max"] - r["min"]) or 1.0
                step = float(f"{span / 100:.1g}") or 0.01
                default = float(defaults.get(name, (r["min"] + r["max"]) / 2))
                features[name] = cols[i % 3].number_input(
                    pretty(name),
                    min_value=0.0,
                    value=default,
                    step=step,
                    format="%.5f",
                    help=f"Training range: {r['min']:g} to {r['max']:g}",
                    key=f"{pick}-{name}-{st.session_state['reset']}",
                )

    try:
        res = p.predict(features)
    except InputError as e:
        res = None
        with result_area:
            st.error(str(e))

    if res is not None:
        thr = res["threshold"]
        lo = float(p.meta["risk_bands"]["review"][0])
        with result_area:
            left, right = st.columns([5, 4], gap="large")
            left.markdown(result_card(res), unsafe_allow_html=True)
            with right:
                m1, m2, m3 = st.columns(3)
                m1.metric("Probability", f"{res['probability_malignant']:.1%}")
                m2.metric("Threshold", f"{thr:.2f}")
                m3.metric("Model", f"v{res['model_version']}")
                for w in res["warnings"]:
                    st.warning(w)
                st.caption(
                    f"Risk bands: low below {lo:.2f}, review from {lo:.2f} to {thr:.2f}, "
                    f"high at or above {thr:.2f}."
                )
                st.download_button(
                    "Download result (JSON)",
                    data=json.dumps({"inputs": features, "result": res}, indent=2),
                    file_name="prediction.json",
                    mime="application/json",
                )
            with st.expander("How this case compares with the training data"):
                pos = {}
                for name in p.feature_names:
                    r = p.ref[name]
                    pos[pretty(name)] = (features[name] - r["min"]) / ((r["max"] - r["min"]) or 1.0)
                st.bar_chart(pd.Series(pos, name="Position in training range"))
                st.caption(
                    "0 = smallest value seen in training, 1 = largest. "
                    "Bars outside 0 to 1 lie beyond anything the model was trained on."
                )

# ------------------------------------------------------------------ performance
with tab_perf:
    info = p.info()
    test = info.get("test_metrics") or {}
    ci = info.get("test_metrics_ci95") or {}
    cv = info.get("cv_metrics") or {}

    numeric = {k: v for k, v in test.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    preferred = ["recall", "sensitivity", "precision", "roc_auc", "auc", "accuracy", "f1", "specificity"]
    top = [k for k in preferred if k in numeric] or list(numeric)
    top = top[:4]
    if top:
        for col, k in zip(st.columns(len(top)), top):
            col.metric(pretty(k), f"{numeric[k]:.3f}")

    st.markdown("#### Detailed metrics")
    keys = list(dict.fromkeys([*test, *ci, *cv])) if all(isinstance(x, dict) for x in (test, ci, cv)) else []
    if keys:
        table = pd.DataFrame(
            {
                "Held-out test set": [fmt(test.get(k, "")) for k in keys],
                "95% confidence interval": [fmt(ci.get(k, "")) for k in keys],
                "Cross-validation": [fmt(cv.get(k, "")) for k in keys],
            },
            index=[pretty(k) for k in keys],
        )
        st.table(table)
    else:
        st.json({"test_metrics": test, "test_metrics_ci95": ci, "cv_metrics": cv})
    st.caption(f"Trained on {info['n_train_rows']} rows. Metrics were measured on data the model did not train on.")

# ------------------------------------------------------------------ about
with tab_about:
    a, b = st.columns(2)
    with a:
        st.markdown("#### Model")
        st.markdown(
            f"- **Algorithm:** {info['model_name']}\n"
            f"- **Version:** {info['model_version']}\n"
            f"- **Trained (UTC):** {info['trained_at_utc']}\n"
            f"- **Training rows:** {info['n_train_rows']}\n"
            f"- **Decision threshold:** {info['threshold']:.2f}\n"
            f"- **Data fingerprint:** `{info['data_fingerprint']}`"
        )
    with b:
        st.markdown("#### How it works")
        st.markdown(
            "The model takes 30 numeric measurements describing cell nuclei from a fine-needle aspirate "
            "and returns the probability that the sample is malignant. The probability is mapped to "
            "a risk band (low, review, high) using thresholds chosen during validation."
        )
    with st.expander(f"All {len(p.feature_names)} input features"):
        st.write(", ".join(pretty(n) for n in p.feature_names))
    st.warning(DISCLAIMER)

st.markdown(
    '<div class="footer">Demonstration only · Not a medical device · Built with scikit-learn and Streamlit</div>',
    unsafe_allow_html=True,
)