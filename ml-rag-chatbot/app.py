import streamlit as st
import ollama
import arxiv
import re

st.set_page_config(
    page_title="ArXiv AI Research Chatbot",
    page_icon="🤖",
    layout="wide"
)

MODEL = "llama3.2"

st.title("🤖 ArXiv ML Research Chatbot (RAG + Ollama)")
st.caption("Ask anything in Bengali or English")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_papers" not in st.session_state:
    st.session_state.last_papers = []

with st.sidebar:
    st.header("⚙️ Chatbot Settings")

    mode = st.selectbox(
        "Select Chat Mode",
        ["Auto Mode", "General Chat", "Research RAG"]
    )

    top_k = st.slider(
        "Top-K Papers to Retrieve",
        min_value=1,
        max_value=8,
        value=4
    )

    category = st.selectbox(
        "Filter by ArXiv Category",
        [
            "All",
            "cs.AI",
            "cs.LG",
            "cs.CL",
            "cs.CV",
            "stat.ML"
        ]
    )

    st.write("AI Model:", MODEL)

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.last_papers = []
        st.rerun()


def is_research_question(question):
    keywords = [
        "research paper",
        "arxiv",
        "recent research",
        "latest paper",
        "find papers",
        "published paper",
        "literature review",
        "গবেষণাপত্র",
        "রিসার্চ পেপার",
        "পেপার খুঁজে",
        "গবেষণা খুঁজে"
    ]

    question = question.lower()

    return any(word in question for word in keywords)


def create_search_query(question):
    text = question.lower()

    remove_phrases = [
        "find research papers about",
        "find papers about",
        "research papers on",
        "research paper about",
        "latest papers on",
        "recent research on",
        "papers about",
        "papers on",
        "arxiv papers about",
        "arxiv papers on",
        "গবেষণাপত্র",
        "রিসার্চ পেপার",
        "পেপার খুঁজে",
        "গবেষণা খুঁজে"
    ]

    for phrase in remove_phrases:
        text = text.replace(phrase, " ")

    words = re.findall(r"[a-zA-Z0-9]+", text)

    stopwords = {
        "please", "find", "show", "me", "the",
        "some", "about", "on", "of", "for",
        "what", "are", "is", "give", "latest",
        "recent", "research", "paper", "papers",
        "explain", "tell", "using", "with"
    }

    words = [
        word for word in words
        if word not in stopwords
    ]

    words = words[:8]

    if not words:
        return ""

    return " AND ".join(
        f"all:{word}" for word in words
    )


@st.cache_data(ttl=3600, show_spinner=False)
def search_arxiv(search_query, top_k, category):

    if not search_query and category == "All":
        return []

    query = search_query

    if category != "All":
        if query:
            query = f"({query}) AND cat:{category}"
        else:
            query = f"cat:{category}"

    client = arxiv.Client(
        page_size=top_k,
        delay_seconds=3,
        num_retries=2
    )

    search = arxiv.Search(
        query=query,
        max_results=top_k,
        sort_by=arxiv.SortCriterion.Relevance
    )

    papers = []

    for result in client.results(search):

        papers.append({
            "title": result.title,
            "authors": ", ".join(
                author.name for author in result.authors[:5]
            ),
            "summary": result.summary,
            "url": result.entry_id,
            "published": result.published.strftime(
                "%Y-%m-%d"
            )
        })

    return papers


def generate_answer(question, history, papers=None):

    system_prompt = """
    You are a helpful AI assistant.

    Answer naturally like ChatGPT.

    You can answer:
    - General knowledge questions
    - Programming questions
    - Machine Learning questions
    - Artificial Intelligence questions
    - Academic questions
    - Research-related questions

    Support Bengali and English.

    If the user asks in Bengali, answer in Bengali.

    Explain complicated topics simply.

    Give code examples when necessary.

    If you do not know something, say so.

    Do not invent facts or research citations.
    """

    if papers is not None:

        context = ""

        for i, paper in enumerate(papers, 1):
            context += f"""
            Paper {i}
            Title: {paper['title']}
            Authors: {paper['authors']}
            Published: {paper['published']}
            Abstract: {paper['summary']}
            URL: {paper['url']}
            """

        system_prompt += f"""

        You are now answering a research question.

        Use the following retrieved ArXiv paper
        abstracts as your research context.

        {context}

        Rules:
        1. Base research claims on the supplied abstracts.
        2. Mention relevant paper titles.
        3. Include paper URLs when citing papers.
        4. Do not invent paper details.
        5. If the abstracts do not answer the question,
           clearly explain the limitation.
        6. Do not claim to have read full papers.
        """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    messages.extend(history[-12:])

    response = ollama.chat(
        model=MODEL,
        messages=messages
    )

    return response["message"]["content"]


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Ask anything...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            selected_mode = mode

            if mode == "Auto Mode":

                if is_research_question(question):
                    selected_mode = "Research RAG"
                else:
                    selected_mode = "General Chat"

            if selected_mode == "Research RAG":

                with st.spinner("Searching ArXiv papers..."):

                    search_query = create_search_query(question)

                    papers = search_arxiv(
                        search_query,
                        top_k,
                        category
                    )

                    st.session_state.last_papers = papers

                if papers:

                    with st.spinner("Generating research answer..."):

                        answer = generate_answer(
                            question,
                            st.session_state.messages,
                            papers
                        )

                else:

                    answer = (
                        "No matching ArXiv papers were found. "
                        "Try a more specific English research "
                        "topic or change the category filter."
                    )

            else:

                st.session_state.last_papers = []

                with st.spinner("Generating answer..."):

                    answer = generate_answer(
                        question,
                        st.session_state.messages
                    )

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except ollama.ResponseError as e:

            st.error(f"Ollama Model Error: {e}")

            st.info(
                "Check whether the model is downloaded. "
                "Run: ollama pull llama3.2"
            )

        except ollama.ConnectionError:

            st.error(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            )

        except Exception as e:

            st.error(f"Error: {e}")


if st.session_state.last_papers:

    with st.expander("📚 Retrieved Research Papers"):

        for i, paper in enumerate(
            st.session_state.last_papers, 1
        ):

            st.markdown(
                f"### {i}. {paper['title']}"
            )

            st.write("Authors:", paper["authors"])

            st.write("Published:", paper["published"])

            st.write("Abstract:", paper["summary"])

            st.markdown(
                f"[Read Paper]({paper['url']})"
            )

            st.divider()