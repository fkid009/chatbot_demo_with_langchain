import streamlit as st
from llm import get_ai_message

# 화면 상단 구성
st.set_page_config(
    page_title = "공지사항 챗봇",
    page_icon = "🤖"
)

st.title("🤖 공지사항 챗봇")
st.caption("공지사항에 관련된 모든 것을 답해드립니다.")

# session state 지정
if "chat_list" not in st.session_state:
    st.session_state.chat_list = []

# 이전 대화 visualization
for chat in st.session_state.chat_list:
    with st.chat_message(chat["role"]):
        st.write(chat["content"])

# 현재 대화 visualization
if user_question := st.chat_input(placeholder = "공지사항에 관련된 궁금한 내용들을 말씀해주세요!"):
    # 유저 채팅
    with st.chat_message("user"):
        st.write(user_question)
        st.session_state.chat_list.append(
            {
                "role": "user",
                "content": user_question
            }
        )
    # LLM 채팅
    with st.spinner("답변을 생성하는 중입니다."):
        ai_message = get_ai_message(user_question)["answer"]
        with st.chat_message("ai"):
            st.write(ai_message)
            st.session_state.chat_list.append(
                {
                    "role": "ai",
                    "content": ai_message
                }
            )


