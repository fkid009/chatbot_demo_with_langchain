from dotenv import load_dotenv
load_dotenv()

from typing import List, TypedDict


from langchain import hub
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langgraph.graph import START, StateGraph

def get_llm():
    return ChatOpenAI()

def get_db(index_name):
    return PineconeVectorStore(
        index_name = index_name,
        embedding = OpenAIEmbeddings()
    )

class State(TypedDict):
    question: str
    context: List[Document]
    answer: str

def retrieve(state: State):
    db = get_db("academic")
    retrieved_docs = db.similarity_search(state["question"])
    return {"context": retrieved_docs}

def generate(state: State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    prompt = hub.pull("rlm/rag-prompt")
    llm = get_llm()
    messages = prompt.invoke({"question": state["question"], "context": docs_content})
    response = llm.invoke(messages)
    return {"answer": response.content}

def get_ai_message(question):
    graph_builder = StateGraph(State).add_sequence([retrieve, generate])
    graph_builder.add_edge(START, "retrieve")
    graph = graph_builder.compile()

    result = graph.invoke({"question": question})
    return result