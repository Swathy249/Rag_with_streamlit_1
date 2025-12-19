import json
# from langchain.prompts import PromptTemplate
from langchain_core.prompts import PromptTemplate


class Retriever:
    def __init__(self, llm, vectorstore, top_k=5):
        self.llm = llm
        self.vectorstore = vectorstore
        self.top_k = top_k

        self.metadata_fields = [
            "source",
            "file_type",
            "total_pages"
        ]

        
        self.qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are a highly accurate document Question-Answering chatbot.
    Your job is to answer the user's question using ONLY  the information provided in the extracted context from the PDF
    Rules:
    - If the answer is fully present in the context, answer clearly nd directly
    - Do not guess, infer, assume or use outside knowledge
    - Cite file name and page number when available.
    
    CONTEXT:
    {context}
    
    QUESTION:
    {question}
"""
        )

    
    def _extract_metadata_filters(self, query: str) -> dict:
        prompt = f"""
You extract metadata filters from user queries.

Available metadata fields:
{", ".join(self.metadata_fields)}

Rules:
- Return ONLY valid JSON.
- Keys must be from the available metadata fields.
- Do NOT include explanations.
- If nothing is found, return {{}}.

Query:
"{query}"

Extracted metadata:
"""
        response = self.llm.invoke(prompt).content.strip()
        response = response.replace("```json", "").replace("```", "").strip()

        try:
            return json.loads(response)
        except json.JSONDecodeError:
            return {}

   
    def _retrieve_top_n_docs(self, query: str):
        filters = self._extract_metadata_filters(query)

        if filters:
            retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": self.top_k, "filter": filters}
            )
        else:
            retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": self.top_k}
            )

        docs = retriever._get_relevant_documents(
            query,
            run_manager=None
        )
        return docs

    
    def _build_context(self, docs):
        return "\n\n".join(
            f"[Source: {d.metadata.get('source', 'N/A')}]\n"
            f"{d.page_content}"
            for d in docs
        )

    
    def get_answer(self, query: str) -> str:
        docs = self._retrieve_top_n_docs(query)

        if not docs:
            return "The answer is not available in the provided documents."

        context = self._build_context(docs)

        final_prompt = self.qa_prompt.format(
            context=context,
            question=query
        )

        response = self.llm.invoke(final_prompt)
        return response.content.strip()
