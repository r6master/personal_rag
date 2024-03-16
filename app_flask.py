from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from langchain.chat_models import ChatOpenAI
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from config import model_name, chromastore_name, openai_api_key
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.prompts import PromptTemplate
from langchain.schema.prompt_template import format_document
from langchain.schema import StrOutputParser

app = Flask(__name__)
CORS(app)

os.environ["OPENAI_API_KEY"] = openai_api_key

model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}
hf = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf)
llm = ChatOpenAI(model_name="gpt-3.5-turbo", 
                    temperature=0)

print('Server is ready')

@app.route('/rag', methods=['GET'])
def handle_query():
    query = request.args.get('query')
    print("Query received: " + query)
    if not query:
        return jsonify({'error': 'Query parameter is missing'}), 400

    retriever_from_llm = MultiQueryRetriever.from_llm(
        retriever=doc_search.as_retriever(search_type="similarity_score_threshold", search_kwargs={'score_threshold': 0.3}),
        include_original=True,
        llm=llm
    )

    unique_docs = retriever_from_llm.get_relevant_documents(query=query)

    if len(unique_docs) == 0:
        result = "No similar documents found."
        print("--------------No similar documents found--------------")
        return jsonify({"answer": result}), 200
    else:
        template="""
        Provide answer as JSON format:
        "answer": "Summarize the following information, provide step-by-step instructions as an array if possible. and new line symbol is [[n]] e.g)summary test[[n]] step 1. text[[n]] step 2. text[[n]]: {context}",
        "metadata": "Provide metadata: {metadata}"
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
            | llm_prompt
            | llm
            | StrOutputParser()
        )

        result = stuff_chain.invoke(unique_docs)
        print("--------------" + result + "--------------")
        return jsonify(result), 200

# 파이썬 명령어로 실행할 수 있음
if __name__ == '__main__':
    app.run(host='127.0.0.1', debug=True)
