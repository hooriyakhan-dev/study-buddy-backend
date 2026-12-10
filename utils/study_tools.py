"""Small LangChain tool-calling workflow used by document Q&A."""
import os
from dotenv import load_dotenv
from utils import rag, gemini

load_dotenv()


def answer_with_retrieval_tool(document_id: int, question: str) -> str:
    """Let Gemini call a retrieval tool; use a safe RAG fallback if tool calling is unavailable."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    try:
        from langchain_core.messages import HumanMessage, ToolMessage
        from langchain_core.tools import tool
        from langchain_google_genai import ChatGoogleGenerativeAI

        @tool
        def search_uploaded_material(query: str) -> str:
            """Search the selected student's uploaded study document for relevant passages."""
            found = rag.retrieve_document_context(document_id, query, k=5)
            return found or "The uploaded material does not contain a relevant passage for this question."

        llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=key, temperature=0)
        llm_tools = llm.bind_tools([search_uploaded_material])
        messages = [HumanMessage(content=(
            "Answer the student's question using only the selected uploaded study material. "
            "You must call the search_uploaded_material tool before answering. If the material does not support an answer, say so. "
            "Do not guess. Give a short, clear student-friendly answer and mention the source name/chunk where possible.\n\n"
            f"Student question: {question}"
        ))]
        ai_message = llm_tools.invoke(messages)
        if ai_message.tool_calls:
            messages.append(ai_message)
            for call in ai_message.tool_calls:
                if call.get("name") == "search_uploaded_material":
                    result = search_uploaded_material.invoke(call.get("args", {}))
                    messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            final = llm.invoke(messages)
            if final.content:
                if isinstance(final.content, list):
                    return "\n".join(
                        str(block.get("text", "")) for block in final.content
                        if isinstance(block, dict) and block.get("text")
                    )
                return str(final.content)
    except Exception as exc:
        # Keep Q&A available if a model/provider version does not support tool calling.
        print("LangChain tool-calling fallback:", exc)

    context = rag.retrieve_document_context(document_id, question, k=5)
    if not context:
        return "This is not covered in the uploaded material."
    return gemini.ask(gemini.document_qa_prompt(question, context))
