import os
import tiktoken
import fitz  # PyMuPDF
import re
from config import model_name, chromastore_name, openai_api_key, gcp_credentials, bucket_name, collection_name
from io import BytesIO
from flask import Flask, request, jsonify
from flask_cors import CORS
from google.cloud import storage
from langchain.chat_models import ChatOpenAI
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.chains import TransformChain
from langchain.chains import SequentialChain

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

llm = ChatOpenAI(model_name="gpt-3.5-turbo", 
                    temperature=0)

print('Server is ready')

@app.route('/rag', methods=['GET'])
def handle_query():
    try:
        query = request.args.get('query')
        company_id = request.args.get('company_id', collection_name)

        print("Query received: " + query + company_id)
        if not query:
            return jsonify({'error': 'Query parameter is missing'}), 400

        doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf, collection_name=company_id)

        retriever = MultiQueryRetriever.from_llm(
        retriever=doc_search.as_retriever(search_kwargs={'k': 3}),
        include_original=True,
        llm=llm
    )

        def retrieval_transform(inputs: dict) -> dict:
            docs = retriever.get_relevant_documents(query=inputs["question"])
            metadata = []
            context=[]
            for doc in docs:
                metadata.append(doc.metadata)
                context.append(doc.page_content)
            
            stringContext = "\n---\n".join(context)
            docs_dict = {
                "query": inputs["question"],
                "contexts": re.sub(r'\s+', ' ', stringContext).strip(),
                "metadata": metadata  # Include metadata in the output
            }
            return docs_dict

        retrieval_chain = TransformChain(
            input_variables=["question"],
            output_variables=["contexts", "metadata"],
            transform=retrieval_transform
        )

        llm_prompt = PromptTemplate(
            input_variables=["query", "contexts"],
            template="""
                You are an engineering expert. If there exists an answer in the contexts to a question, you should provide a summarized response. 
                There are 4 types of questions: specification inquiries, problem-solving questions and simple inquiry.
                type 1) If the question asks about a specific number or detailed specifications, please use the numbers from the context to answer it.
                type 2) If the question is asking for a problem-solving method and the answer can be expressed in a step-by-step manner using contexts.
                type 3) If the question does not fit into the above two categories, please provide a summarized answer or make answer with bullet point.
                If the question cannot be answered based on 4 types above then provided say "I can't find proper document to answer"
                If you can write an answer, please delete any metadata that is not relevant to the context used in the response.

                Contexts: {contexts}
                Question: {question}
                metadata: {metadata}
            """
        )

        qa_chain = LLMChain(llm=llm, prompt=llm_prompt)

        rag_chain = SequentialChain(
            chains=[retrieval_chain, qa_chain],
            input_variables=["question"],  # we need to name differently to output "query"
            output_variables=["contexts", "text", "metadata"]
        )

        result = rag_chain({"question": query})

        print("--------------\n" + result["text"] + "--------------\n")
        if result["text"] == "I can't find proper document to answer" or len(result["metadata"]) == 0:
            return jsonify({"answer" : "I can't find proper document to answer", "source": []}), 200
        else:
            # 중복 제거
            unique_source = []
            seen = set()
            for item in result["metadata"]:
                key = (item['page'], item['source'])
                if key not in seen:
                    unique_source.append(item)
                    seen.add(key)
            return jsonify({"answer" : result["text"], "source": unique_source}), 200
    except Exception as e:
        app.logger.error(f"Error handling query: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/rag', methods=['PUT'])
def add_document():
    try:
        path = request.args.get('path')
        #if request.args.get('company_id') is None then use default collection_name
        company_id = request.args.get('company_id', collection_name)

        if not path:
            return jsonify({'error': 'Path parameter is missing'}), 400
        
        print("document add requested: " + path + company_id)
        
        bucket_paths = [path]

        # 환경 변수를 통해 인증 정보 설정
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = gcp_credentials
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        #tokenizer definition
        tokenizer = tiktoken.get_encoding("cl100k_base")

        # Google Cloud Storage 클라이언트 생성
        client = storage.Client()

        # 버킷 참조 생성
        bucket = client.get_bucket(bucket_name)

        def tiktoken_len(text):
            tokens = tokenizer.encode(text)
            return len(tokens)

        class Document:
            def __init__(self, content, metadata):
                self.content = content
                self.metadata = metadata

        # PDF 파일을 벡터화하는 함수
        def vectorize_pdf(blob, filename):
            # 내용을 바이트 배열로 읽어오기
            file_bytes = blob.download_as_bytes()

            # PDF 파일을 메모리에 로드
            pdf_stream = fitz.open(stream=BytesIO(file_bytes), filetype="pdf")

            # 모든 페이지의 텍스트 추출
            text_list = []
            meta_list = []

            for page_number, page in enumerate(pdf_stream, start=1):
                page_text = page.get_text()
                text_list.append(page_text)
                meta_list.append({"source": filename, "page": page_number})

            # 텍스트 분할 및 메타데이터 유지
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20, length_function=tiktoken_len, is_separator_regex=False)

            split_docs = []
            for text, meta in zip(text_list, meta_list):
                # text split
                split_text = text_splitter.split_text(text)

                # 각 텍스트 조각에 대응하는 메타데이터 생성
                meta_list = [meta for _ in split_text]

                # create_documents 메서드를 사용하여 Document 객체 생성
                documents = text_splitter.create_documents(split_text, meta_list)

                for doc in documents:
                    split_docs.append(doc)

            return split_docs

        # 기존 ChromaDB 인스턴스 로드
        db = Chroma(persist_directory=chromastore_name, embedding_function=hf, collection_name=company_id)

        # 주어진 경로에 있는 모든 PDF 파일에 대해 벡터화 수행 및 기존 컬렉션에 추가
        def process_bucket_paths(bucket_paths):
            for path in bucket_paths:
                blobs = bucket.list_blobs(prefix=path)
                for blob in blobs:
                    if blob.name.endswith(".pdf"):
                        print(f"Processing {blob.name}")
                        new_docs = vectorize_pdf(blob, blob.name)
                        # 문서 임베딩 계산 및 추가
                        db.add_documents(new_docs)

        process_bucket_paths(bucket_paths)

        return jsonify({'message': 'Document added successfully'}), 200
    except Exception as e:
        app.logger.error(f"Error adding document: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/rag', methods=['DELETE'])
def delete_document():
    try:
        data = request.json
        content_id = data['content_id']
        #if request.args.get('company_id') is None then use default collection_name
        if(data['company_id']):
            company_id = data['company_id']
        else:
            company_id = collection_name

        print(content_id + "delete requested")

        doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf, collection_name=company_id)
        collection = doc_search.get()

        for index in range(len(collection['ids'])):
            id = collection['ids'][index]
            metadata = collection['metadatas'][index]

            if metadata['source'].endswith(content_id + '.pdf'):
                doc_search.delete(id)
                break

        # delete all docs in chroma db
        print(content_id + " deleted")

        return jsonify({'message': 'Document deleted successfully'}), 200
    except Exception as e:
        app.logger.error(f"Error deleting document: {str(e)}")
        return jsonify({'error': str(e)}), 500

# 파이썬 명령어로 실행할 수 있음
if __name__ == '__main__':
    app.run(host='127.0.0.1', debug=True)
