# 🤖 Agentic RAG System

Unlike standard RAG (always: retrieve → generate), this is an agent that
*decides for itself* what to do — search the knowledge base, do a
calculation, summarize something, or chain several of those together for
multi-step questions. Ships with a sample knowledge base (product specs,
pricing, support & shipping policies) designed for comparison/math questions.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your OpenAI API key
streamlit run app.py
```

## How it works

The agent (`AgentType.OPENAI_FUNCTIONS`) has 4 tools and picks which ones to
call, and in what order, based on the question:

- **retrieve_documents** — semantic search over the knowledge base
- **calculate** — safe arithmetic (e.g. price × quantity × discount)
- **analyze_numbers** — count/sum/mean/min/max over a list of numbers
- **summarize** — condense retrieved text

Try a question that needs more than one step, e.g. *"If I buy 12 ProBook X2
laptops, what's the total cost after the bulk discount?"* — the agent will
retrieve the price and discount, then calculate the total itself.

## Adding your own documents

Drop PDF/CSV/DOCX/TXT files into `documents/` and restart the app.

## Project structure

```
agentic-rag-app/
├── app.py
├── requirements.txt
├── .env.example
├── documents/
└── README.md
```

## License

MIT
