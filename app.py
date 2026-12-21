import html

import streamlit as st

from model.predict import inference, MODEL_NAMES, MODEL_INFO, HF_MODELS

st.set_page_config(page_title="Article Summarizer", page_icon="📰", layout="wide")

EXAMPLE_ARTICLE = (
    "The city council voted on Tuesday night to approve a new plan to expand the downtown bus network, "
    "ending months of debate over how to pay for it. Under the plan, five new routes will connect the "
    "outer neighbourhoods to the central station, and buses on the busiest lines will run every ten "
    "minutes instead of every twenty. The project is expected to cost about 40 million dollars over four "
    "years, funded by a mix of federal grants and a small increase in the local sales tax. Supporters say "
    "the expansion will cut traffic and give residents without a car a reliable way to reach work and "
    "school. Critics argued that the money would be better spent on repairing roads, and several "
    "business owners worried about construction disruption near the station. The mayor said the first new "
    "route would open next spring, with the remaining four added in stages. Council members agreed to "
    "review ridership numbers after the first year and adjust the schedule if the new routes are not "
    "being used."
)


def safe_html(text):
    """Escape HTML and dollar signs so Streamlit does not turn them into formatting or math."""
    return html.escape(text).replace("$", "&#36;")


def highlight(sentences, selected):
    chosen = set(selected)
    parts = [f"<mark>{safe_html(s)}</mark>" if i in chosen else safe_html(s)
             for i, s in enumerate(sentences)]
    return " ".join(parts)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index("BART-base fine-tuned"))
    st.caption(MODEL_INFO[model_name])

    max_len = 128
    n_sentences = 3
    if model_name in HF_MODELS:
        max_len = st.slider("Maximum summary length (tokens)", 60, 200, 128, step=10)
        st.caption("The first run with this model downloads it, which can take a minute or more.")
    elif model_name == "TextRank":
        n_sentences = st.slider("Number of sentences", 1, 6, 3)

# ------------------------------------------------------------------ main page
st.title("📰 Article Summarization Tool")
st.write("Paste a news article or blog post and get a short summary. "
         "Compare extractive models (they copy sentences) with abstractive models (they write new text).")

if "article" not in st.session_state:
    st.session_state.article = ""

if st.button("Load an example article"):
    st.session_state.article = EXAMPLE_ARTICLE

text = st.text_area("Article text", key="article", height=300,
                    placeholder="Paste the article here...")

if st.button("Summarize", type="primary"):
    try:
        with st.spinner(f"Summarizing with {model_name}..."):
            result = inference(text, model_name=model_name, max_len=max_len, n_sentences=n_sentences)
    except ValueError as err:
        st.warning(str(err))
    except Exception as err:   # model download or loading problems
        st.error("Something went wrong while running the model. "
                 "Check your internet connection and try again, or pick another model.")
        st.exception(err)
    else:
        st.subheader("Summary")
        st.markdown(
            f"<div style='padding:1rem;border-radius:0.5rem;background:rgba(128,128,128,0.15);"
            f"line-height:1.6'>{safe_html(result['summary'])}</div>",
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Article length", f"{result['article_words']} words")
        c2.metric("Summary length", f"{result['summary_words']} words")
        c3.metric("Compression", f"{result['compression'] * 100:.0f}% of the original")

        st.subheader("How was this produced?")
        if result["sentences"] is not None:
            st.write(f"**{result['model']}** picked {len(result['selected'])} of "
                     f"{len(result['sentences'])} sentences. They are highlighted below.")
            st.markdown(highlight(result["sentences"], result["selected"]), unsafe_allow_html=True)
        else:
            st.write(f"**{result['model']}** read the article and wrote a new summary.")
            if result.get("lstm"):
                st.write("The LSTM read the first 400 tokens of the article.")
            elif result.get("truncated"):
                st.warning(f"The article has {result['input_tokens']} tokens, but this model reads at most "
                           f"{result['token_limit']}. The end of the article was not used.")
            else:
                st.write(f"The whole article was read ({result['input_tokens']} of "
                         f"{result['token_limit']} tokens).")
            st.caption("Abstractive models can sometimes repeat phrases or state details that are not in "
                       "the article. Compare with the original before relying on the summary.")
