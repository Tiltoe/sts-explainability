"""Streamlit demo: explainable Semantic Textual Similarity (runs on CPU).

streamlit run app.py
"""

from __future__ import annotations

import html
import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explain import align_pair, symmetric_integrated_gradients
from src.inference import MAX_CHARS, Predictor, find_checkpoint, find_ridge, validate_pair

MAX_ROWS = 500
EXAMPLES = {
    "Paraphrase": ("A man is playing a guitar on stage.", "Someone performs on stage with a guitar."),
    "Negation": ("The children are playing in the park.", "The children are not playing in the park."),
    "Numbers": ("Three people were injured in the accident.", "Thirty people were injured in the accident."),
    "PAWS (role swap)": ("The dog chased the cat across the garden.", "The cat chased the dog across the garden."),
}
COLORS = {"aligned": "#b7e4c7", "partial": "#f4a6a6", "unaligned": "#dcdcdc"}
LABEL_FR = {"aligned": "concorde", "partial": "diffère", "unaligned": "non aligné"}

st.set_page_config(page_title="Explainable STS", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_predictor(name: str) -> Predictor:
    """Load and cache a model."""
    return Predictor(name, device="cpu")


@st.cache_resource(show_spinner="Loading aligner...")
def get_aligner() -> tuple[Predictor, str]:
    """Bi-encoder used for token alignment (fine-tuned if available)."""
    if find_checkpoint("bi") is not None:
        return Predictor("MiniLM fine-tuned (bi-encoder)"), "fine-tuned MiniLM"
    return Predictor("MiniLM zero-shot"), "zero-shot MiniLM"


def available_models() -> list[str]:
    """Models whose artefacts are present."""
    names = []
    for n in Predictor.NAMES:
        if n == "TF-IDF + Ridge" and find_ridge() is None:
            continue
        if "fine-tuned" in n and find_checkpoint("bi") is None:
            continue
        if "cross" in n and find_checkpoint("cross") is None:
            continue
        names.append(n)
    return names


def gauge(score: float) -> go.Figure:
    """0-5 gauge."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".2f"},
            gauge={
                "axis": {"range": [0, 5]},
                "bar": {"color": "#2d6a4f"},
                "steps": [
                    {"range": [0, 1], "color": "#f8d7da"},
                    {"range": [1, 3], "color": "#fff3cd"},
                    {"range": [3, 5], "color": "#d1e7dd"},
                ],
            },
        )
    )
    fig.update_layout(height=230, margin={"l": 20, "r": 20, "t": 10, "b": 10})
    return fig


def highlight(words: list[str], labels: list[str], sims: list[float]) -> str:
    """HTML with each word coloured by its alignment label."""
    spans = []
    for w, lab, s in zip(words, labels, sims):
        spans.append(
            f'<span title="{LABEL_FR[lab]} (cos={s:.2f})" style="background:{COLORS[lab]};'
            f'padding:2px 4px;margin:1px;border-radius:4px">{html.escape(w)}</span>'
        )
    return "<div style='line-height:2.2;font-size:1.1em'>" + " ".join(spans) + "</div>"


def attribution_html(words: list[str], attr: np.ndarray) -> str:
    """HTML with word background intensity proportional to IG attribution."""
    m = max(float(np.abs(attr).max()), 1e-9)
    out = []
    for w, a in zip(words, attr):
        alpha = min(abs(a) / m, 1.0)
        rgb = "45,106,79" if a >= 0 else "200,50,50"
        out.append(
            f'<span title="{a:+.3f}" style="background:rgba({rgb},{alpha:.2f});padding:2px 4px;'
            f'margin:1px;border-radius:4px">{html.escape(w)}</span>'
        )
    return "<div style='line-height:2.2;font-size:1.1em'>" + " ".join(out) + "</div>"


def heatmap(exp) -> go.Figure:  # noqa: ANN001
    """Word-by-word cosine heatmap."""
    fig = go.Figure(
        go.Heatmap(
            z=exp.sim,
            x=[f"{i}:{w}" for i, w in enumerate(exp.words2)],
            y=[f"{i}:{w}" for i, w in enumerate(exp.words1)],
            colorscale="RdYlGn",
            zmin=0,
            zmax=1,
            colorbar={"title": "cos"},
        )
    )
    pairs = [(i, m) for i, m in enumerate(exp.match1) if m >= 0]
    fig.add_trace(
        go.Scatter(
            x=[f"{m}:{exp.words2[m]}" for _, m in pairs],
            y=[f"{i}:{exp.words1[i]}" for i, _ in pairs],
            mode="markers",
            marker={"symbol": "square-open", "size": 14, "color": "black"},
            name="alignment",
        )
    )
    fig.update_layout(
        height=120 + 28 * len(exp.words1),
        yaxis={"autorange": "reversed"},
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
st.title("Explainable Semantic Textual Similarity")
st.caption("Score 0-5 + why: which concepts agree and which differ. CPU-only demo.")

with st.sidebar:
    model_name = st.selectbox("Model", available_models(), index=len(available_models()) - 1)
    if "fine-tuned" in model_name or "cross" in model_name:
        checkpoint = find_checkpoint("cross" if "cross" in model_name else "bi")
        if checkpoint is not None:
            st.caption(f"Checkpoint: {checkpoint.parent.name}/{checkpoint.name}")
    method = st.radio("Alignment", ["hungarian", "greedy"], horizontal=True)
    hi = st.slider("'aligned' threshold", 0.3, 0.95, 0.70, 0.05)
    lo = st.slider("'partial' threshold", 0.1, 0.9, 0.45, 0.05)
    show_ig = st.checkbox("Integrated Gradients (cross-encoder)", value=False)
    st.markdown("**Examples**")
    for name, (a, b) in EXAMPLES.items():
        if st.button(name, use_container_width=True):
            st.session_state["s1"], st.session_state["s2"] = a, b

tab_pair, tab_batch = st.tabs(["Sentence pair", "Batch (CSV)"])

with tab_pair:
    c1, c2 = st.columns(2)
    s1 = c1.text_area("Sentence 1", key="s1", height=90, max_chars=MAX_CHARS * 2)
    s2 = c2.text_area("Sentence 2", key="s2", height=90, max_chars=MAX_CHARS * 2)
    if s1 or s2:
        v = validate_pair(s1, s2)
        if not v.ok:
            st.warning(v.message)
        else:
            try:
                pred = get_predictor(model_name)
            except FileNotFoundError as err:
                st.error(str(err))
                st.stop()
            score, ms = pred.timed_predict(v.s1, v.s2)
            g, info = st.columns([2, 1])
            g.plotly_chart(gauge(score), use_container_width=True)
            info.metric("Score (0-5)", f"{score:.2f}")
            if "cross" in model_name:
                info.caption("Mean of both sentence orders.")
            info.metric("Inference time", f"{ms:.0f} ms")
            size = f"{pred.size_mb:.0f} MB" if pred.size_mb else "< 1 MB"
            info.metric(
                "Model size", size, f"{pred.n_params / 1e6:.0f} M params" if pred.n_params else None, delta_color="off"
            )

            aligner, aligner_name = get_aligner()
            t0 = time.perf_counter()
            exp = align_pair(aligner.bi, v.s1, v.s2, method=method, hi=hi, lo=lo)
            st.subheader("Word-level alignment")
            st.caption(
                f"Computed with the {aligner_name} bi-encoder in {1000 * (time.perf_counter() - t0):.0f} ms. "
                "Green = high similarity, red = moderate similarity, grey = unaligned. "
                "These are alignment scores, not causal contributions to the selected predictor."
            )
            st.markdown(highlight(exp.words1, exp.labels1, exp.sims1), unsafe_allow_html=True)
            st.markdown(highlight(exp.words2, exp.labels2, exp.sims2), unsafe_allow_html=True)
            a, b = st.columns([3, 2])
            a.plotly_chart(heatmap(exp), use_container_width=True)
            with b:
                st.markdown("**Phrase level (spaCy chunks)**")
                rows = [
                    {
                        "chunk 1": exp.chunks1[i][2],
                        "chunk 2": exp.chunks2[j][2],
                        "cos": round(s, 2),
                        "status": LABEL_FR[lab],
                    }
                    for i, j, s, lab in exp.chunk_pairs
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.markdown("**Sentence level**")
                st.write(
                    f"word-match F1 = {exp.word_score():.2f} · chunk score = {exp.chunk_score():.2f} · "
                    f"sentence cosine = {exp.sentence_cosine:.2f}"
                )
            if show_ig and "cross" in model_name:
                with st.spinner("Integrated Gradients..."):
                    a1, a2, delta = symmetric_integrated_gradients(pred.model, exp.words1, exp.words2, steps=32)
                st.subheader("Cross-encoder attributions (Integrated Gradients)")
                st.caption(f"Score-scale attributions averaged over both orders (word-tokenized input). Mean absolute directional completeness error = {delta:.3f}. Green increases the score; red decreases it.")
                st.markdown(attribution_html(exp.words1, a1), unsafe_allow_html=True)
                st.markdown(attribution_html(exp.words2, a2), unsafe_allow_html=True)
            elif show_ig:
                st.info("Select the cross-encoder to see Integrated Gradients.")

with tab_batch:
    st.write(f"Upload a CSV with columns `s1,s2` (or `sentence1,sentence2`); at most {MAX_ROWS} rows.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as err:  # noqa: BLE001 - show any parsing error to the user
            st.error(f"Could not read CSV: {err}")
            st.stop()
        df = df.rename(columns={"sentence1": "s1", "sentence2": "s2"})
        if not {"s1", "s2"} <= set(df.columns):
            st.error("Missing columns s1 and s2.")
        else:
            df = df.head(MAX_ROWS)
            checks = [validate_pair(a, b) for a, b in zip(df["s1"], df["s2"])]
            df["valid"] = [c.ok for c in checks]
            df["message"] = [c.message for c in checks]
            ok = df["valid"]
            pred = get_predictor(model_name)
            t0 = time.perf_counter()
            df["score"] = np.nan
            if ok.any():
                df.loc[ok, "score"] = pred.predict([c.s1 for c in checks if c.ok], [c.s2 for c in checks if c.ok])
            st.success(
                f"{int(ok.sum())} pairs scored in {time.perf_counter() - t0:.2f} s ({int((~ok).sum())} invalid)."
            )
            st.dataframe(df, use_container_width=True)
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            st.download_button("Download scores", buf.getvalue(), "sts_scores.csv", "text/csv")
