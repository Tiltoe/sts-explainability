"""Manual error review. Run with: python -m streamlit run review_errors.py."""
from pathlib import Path
import pandas as pd
import streamlit as st

SOURCE = Path(__file__).resolve().parent / "results" / "error_annotations.csv"
CATEGORIES = ["negation", "numbers", "named_entities", "antonyms", "role_inversion",
              "short_sentence", "distant_paraphrase", "annotation_noise", "other"]

st.title("Manual error review")
st.caption("Review the sentence pair before choosing categories. Automatic suggestions are not human judgements.")
uploaded = st.file_uploader("Resume a previously downloaded review CSV", type="csv")
source_key = (uploaded.name, uploaded.getvalue()) if uploaded else None
if "review" not in st.session_state or st.session_state.get("review_source") != source_key:
    original = pd.read_csv(SOURCE, keep_default_na=False, dtype=str)
    if uploaded:
        resumed = pd.read_csv(uploaded, keep_default_na=False, dtype=str)
        if list(resumed.columns) != list(original.columns) or set(resumed.id) != set(original.id) or resumed.id.duplicated().any():
            st.error("This file does not match the original error sheet.")
            st.stop()
        human = ["validated_by_human", "human_categories", "human_comment"]
        original = original.set_index("id")
        original[human] = resumed.set_index("id")[human].reindex(original.index)
        original = original.reset_index()
    st.session_state.review = original
    st.session_state.review_source = source_key
df = st.session_state.review
done = df.validated_by_human.eq("yes")
st.progress(float(done.mean()), text=f"{done.sum()} / {len(df)} reviewed")
row_id = st.selectbox("Pair", df.id.tolist(), format_func=lambda i: i + (" ✓" if done[df.id.eq(i)].iloc[0] else ""))
idx = df.index[df.id.eq(row_id)][0]
r = df.loc[idx]
st.write("Sentence 1:", r.s1)
st.write("Sentence 2:", r.s2)
st.write(f"Gold: {r.gold} | Prediction: {r.pred} | Source: {r.source}")
with st.expander("Show automatic suggestions (optional)"):
    st.write(r.auto_categories, r.auto_note)
with st.form("review_" + row_id):
    cats = st.multiselect("Your categories", CATEGORIES, default=[c for c in r.human_categories.split("|") if c in CATEGORIES])
    comment = st.text_area("Your reasoning", value=r.human_comment)
    if st.form_submit_button("Confirm my review"):
        if not cats or not comment.strip():
            st.warning("Choose at least one category and explain your judgement.")
        else:
            df.loc[idx, ["validated_by_human", "human_categories", "human_comment"]] = ["yes", "|".join(cats), comment]
            st.rerun()
st.download_button("Download review CSV", df.to_csv(index=False).encode("utf-8"), "error_annotations_reviewed.csv", "text/csv")
