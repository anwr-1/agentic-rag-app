import os
import re
import glob
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.tools import Tool
from langchain.agents import initialize_agent, AgentType

load_dotenv()
st.set_page_config(page_title="Agentic RAG", layout="centered")

DATA_DIR = "documents"
LOADERS = {".pdf": PyPDFLoader, ".csv": CSVLoader, ".docx": Docx2txtLoader, ".txt": TextLoader}


@st.cache_resource
def load_agent():
    # 1. Build the knowledge base
    docs = []
    for filepath in glob.glob(os.path.join(DATA_DIR, "*")):
        loader_cls = LOADERS.get(os.path.splitext(filepath)[1].lower())
        if not loader_cls:
            continue
        loaded = loader_cls(filepath).load()
        for d in loaded:
            d.metadata["source"] = os.path.basename(filepath)
        docs.extend(loaded)

    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(chunks, embeddings)
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=0)

    # 2. Define the tools the agent can choose to use
    def retrieve_documents(query: str) -> str:
        results = retriever.invoke(query)
        if not results:
            return "No relevant documents found."
        return "\n\n".join(f"[{d.metadata.get('source', '?')}] {d.page_content}" for d in results)

    def summarize(text: str) -> str:
        return llm.invoke(f"Summarize the following text in 2-3 sentences:\n\n{text}").content

    def calculate(expression: str) -> str:
        # Only allow digits, operators, parentheses, and decimals -- no arbitrary eval.
        if not re.fullmatch(r"[\d\.\s\+\-\*/\(\)]+", expression):
            return "Invalid expression: only numbers and + - * / ( ) are allowed."
        try:
            return str(eval(expression, {"__builtins__": {}}, {}))
        except Exception as e:
            return f"Could not calculate: {e}"

    def analyze_numbers(numbers: str) -> str:
        """Expects a comma-separated list of numbers, e.g. '699, 999, 1799'."""
        try:
            values = [float(n.strip()) for n in numbers.split(",") if n.strip()]
            if not values:
                return "No numbers found."
            return (
                f"count={len(values)}, sum={sum(values):.2f}, "
                f"mean={sum(values)/len(values):.2f}, min={min(values):.2f}, max={max(values):.2f}"
            )
        except Exception as e:
            return f"Could not analyze: {e}"

    tools = [
        Tool(name="retrieve_documents", func=retrieve_documents,
             description="Search the knowledge base (product specs, pricing, support and shipping "
                          "policies) for information relevant to a query. Use this whenever you need "
                          "facts from the documents. Always cite the [source] shown in results."),
        Tool(name="summarize", func=summarize,
             description="Summarize a long piece of text into 2-3 sentences."),
        Tool(name="calculate", func=calculate,
             description="Evaluate a math expression, e.g. '699 * 0.92' for a price with a discount."),
        Tool(name="analyze_numbers", func=analyze_numbers,
             description="Compute count/sum/mean/min/max over a comma-separated list of numbers."),
    ]

    # 3. Build the agent -- it decides on its own which tool(s) to call and in what order
    return initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.OPENAI_FUNCTIONS,
        verbose=False,
        handle_parsing_errors=True,
    )


st.title("🤖 Agentic RAG Assistant")
st.write(
    "Unlike standard RAG, this agent decides for itself whether to search the knowledge base, "
    "do a calculation, summarize something, or combine several steps — try asking something that "
    "needs comparison or math, not just a lookup."
)
with st.expander("💡 Example questions"):
    st.markdown(
        "- What's the battery life difference between the ProBook X1 and X2?\n"
        "- If I buy 12 ProBook X2 laptops, what's the total cost after the bulk discount?\n"
        "- Compare the warranty terms of all three ProBook models and summarize it.\n"
        "- What's the average base price across all products in the price list?"
    )

if not os.getenv("OPENAI_API_KEY"):
    st.error("Set OPENAI_API_KEY in a .env file (see .env.example) before running.")
    st.stop()

agent = load_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask a question...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = agent.invoke({"input": question})
        answer = result["output"]
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
