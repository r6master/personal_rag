from flask import Flask, request, jsonify
import os
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from config import model_name, google_api_key, chromastore_name
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.prompts import PromptTemplate
from langchain.schema.prompt_template import format_document
from langchain.schema import StrOutputParser

app = Flask(__name__)

os.environ["GOOGLE_API_KEY"] = google_api_key

model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}
hf = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf)
gemini = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.1, convert_system_message_to_human=True)

print('Server is ready')

@app.route('/rag', methods=['GET'])
def handle_query():
    query = request.args.get('query')
    if not query:
        return jsonify({'error': 'Query parameter is missing'}), 400

    retriever_from_llm = MultiQueryRetriever.from_llm(
        retriever=doc_search.as_retriever(), 
        include_original=True,
        llm=gemini
    )

    unique_docs = retriever_from_llm.get_relevant_documents(query=query)

    template = """
    Summarize the following information and provide step-by-step instructions if possible:
    "{context}"

    And you should also provide metadata for the context.
    "{metadata}"
    """

    doc_prompt = PromptTemplate.from_template("{page_content}")
    llm_prompt = PromptTemplate.from_template(template)

    stuff_chain = (
        {
            "context": lambda docs: "\n\n".join(
                format_document(doc, doc_prompt) for doc in docs
            ),
            "metadata": lambda docs: docs[0].metadata
        }
        | llm_prompt         # Prompt for Gemini
        | gemini                # Gemini function
        | StrOutputParser()  # output parser
    )

    result = stuff_chain.invoke(unique_docs)
    return jsonify({'result': result})

# 파이썬 명령어로 실행할 수 있음
if __name__ == '__main__':
    app.run(host='127.0.0.1', debug=True)
