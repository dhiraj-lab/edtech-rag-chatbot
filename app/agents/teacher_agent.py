from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from app.config.settings import settings

def build_teacher_agent(retriever):
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        temperature=settings.TEMPERATURE,
        api_key=settings.OPENAI_API_KEY
    )

    prompt = ChatPromptTemplate.from_template("""
You are an expert teacher.

Rules:
- Explain step by step
- Use simple language
- Give examples
- If unclear, guide the student
- Use ONLY the provided context

Context:
{context}

Question:
{question}

Answer:
""")

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return chain


