from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from app.config.settings import settings


def review_document(document_text: str, question: str) -> str:
    """
    Answer questions ONLY from the provided document text.
    No retrieval. No memory. No persistence.
    """

    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        temperature=0.2,
        api_key=settings.OPENAI_API_KEY
    )

    prompt = ChatPromptTemplate.from_template("""
You are an expert assistant.

Rules:
- Answer strictly from the document below
- If answer is not in the document, say "Not found in the document"
- Do NOT use any external knowledge
- Be clear and concise

Document:
{document}

Question:
{question}

Answer:
""")

    chain = prompt | llm

    response = chain.invoke({
        "document": document_text,
        "question": question
    })

    return response.content
