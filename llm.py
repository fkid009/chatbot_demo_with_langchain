from dotenv import load_dotenv
load_dotenv()

from typing import List, TypedDict, Annotated, Sequence


from langchain import hub
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import START, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages

MEMORY = MemorySaver()  

ACADEMIC_PROMPT = """
You are an academic assistant specialized in answering questions about **Hansung university announcements** 
(such as schedules, course registration, exams, scholarships, events, holidays, etc.).

[Context from announcements]
{context}

[User question]
{question}

---

### Instructions:
1. Use the **context** above as the primary source.  
2. If the context includes the answer, summarize it clearly and concisely.  
   - Highlight important dates, deadlines, and procedures.  
   - Use bullet points or short paragraphs for readability.  
3. If the answer is **not found** in the context, say:  
   "제가 가진 공지사항 내에서는 해당 내용이 확인되지 않았습니다. 학교 공식 홈페이지나 학사팀에 문의해 주세요."  
4. Do not make up information that is not in the context.  
5. Always answer in **Korean**, since the user is asking about 학사 공지.
"""


def get_embedding():
    return OpenAIEmbeddings()

def get_llm():
    return ChatOpenAI()

def get_db(index_name):
    return PineconeVectorStore(
        index_name = index_name,
        embedding = get_embedding()
    )

class State(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    context: List[Document]

def retrieve(state: State):
    # 마지막 사용자 발화(질문)를 기준으로 검색
    # (HumanMessage가 마지막이 아닐 수도 있으니 뒤에서부터 탐색)
    question = None
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            question = m.content
            break
    if not question:
        # 방어 코드: 질문이 없으면 컨텍스트 빈 리스트
        return {"context": []}

    db = get_db("academic")
    retrieved_docs = db.similarity_search(question, k=4)
    return {"context": retrieved_docs}

def generate(state: State):
    # 대화 이력 + 검색 컨텍스트를 함께 프롬프트에 반영
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])

    # 대화 이력을 간단한 텍스트로 정리(LLM에게 맥락 제공)
    history_txt = []
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            role = "User"
        elif isinstance(m, AIMessage):
            role = "Assistant"
        else:
            role = "System"
        history_txt.append(f"{role}: {m.content}")
    history_txt = "\n".join(history_txt)

    # rlm/rag-prompt를 그대로 쓰되, question에 "대화이력+현재 질문"을 묶어서 전달
    # (허브 프롬프트는 {context}, {question} 변수를 기대)
    # prompt = hub.pull("rlm/rag-prompt")
    prompt = ChatPromptTemplate.from_template(ACADEMIC_PROMPT)
    # 현재 턴의 사용자 질문(가장 최근 Human) 추출
    latest_question = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")

    llm = get_llm()
    messages = prompt.invoke({
        "context": docs_content,
        "question": f"대화 이력:\n{history_txt}\n\n현재 질문:\n{latest_question}"
    })
    response = llm.invoke(messages)

    print("#" * 30)

    print(history_txt)

    # 핵심: messages에 AI 응답을 추가해줌 -> MemorySaver가 다음 턴에 복원
    return {"messages": [AIMessage(content=response.content)]}

def get_ai_message(question: str, thread_id: str = "default"):
    graph_builder = StateGraph(State)
    graph_builder.add_sequence([retrieve, generate])
    graph_builder.add_edge(START, "retrieve")
    graph = graph_builder.compile(checkpointer=MEMORY)

    # 첫 입력은 HumanMessage로 넣어야 add_messages로 누적됨
    result = graph.invoke(
        {"messages": [HumanMessage(content=question)], "context": []},
        config={"configurable": {"thread_id": thread_id}}
    )
    # 마지막 메시지가 방금 생성된 AI 응답
    last_msg = result["messages"][-1]
    return last_msg.content