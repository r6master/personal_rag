import os
import tiktoken
import fitz  # PyMuPDF
from io import BytesIO
from flask import Flask, request, jsonify
from flask_cors import CORS
from google.cloud import storage
from langchain.chat_models import ChatOpenAI
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from config import model_name, chromastore_name, openai_api_key, gcp_credentials, bucket_name
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.text_splitter import RecursiveCharacterTextSplitter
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
        retriever=doc_search.as_retriever(search_kwargs={'k': 1}),
        include_original=True,
        llm=llm
    )

    unique_docs = retriever_from_llm.get_relevant_documents(query=query)

    if len(unique_docs) == 0:
        result = "No similar documents found."
        print("--------------No similar documents found--------------")
        return jsonify("{\"answer\":\"" + result +"\"}"), 200
    else:
        template = """
            You are an expert for equipment, I want you to provide answer for the quesetion.
            Provive summary of the context and step by step instructions if possible. each summary and steps must include new line char (\n) {context},
            
            Example:
            "To align the laser, you will need to follow these steps based on the provided information:\n
                1. Adjust Laser Rotational Position\n
                2. If the lasers are not focused on the photodiodes, you will need to align them.\n
            "
        """

        # Adjusting the context and metadata formatting
        context = "\n\n".join([doc.page_content for doc in unique_docs])
        metadata = ", ".join([f"[[{i+1}]](source={doc.metadata['source']}&page={doc.metadata['page']})" for i, doc in enumerate(unique_docs)])

        llm_prompt = PromptTemplate.from_template(template)

        stuff_chain = (
            {
                "context": lambda docs: context,
                "metadata": lambda docs: metadata
            }
            | llm_prompt
            | llm
            | StrOutputParser()
        )

        llm_prompt = llm_prompt.format(context=context, metadata=metadata)

        result = stuff_chain.invoke(unique_docs)

        source2 = []
        for doc in unique_docs:
            source2.append(doc.metadata)
        print("--------------" + result + "--------------")
        return jsonify({"answer" : result, "source": source2}), 200

@app.route('/rag', methods=['PUT'])
def add_document():
    path = request.args.get('path')
    if not path:
        return jsonify({'error': 'Path parameter is missing'}), 400
    
    print("document add requested: " + path)
    
    bucket_paths = [path]

    # tokenizer definition
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")

    # 환경 변수를 통해 인증 정보 설정
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = gcp_credentials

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
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, length_function=tiktoken_len, is_separator_regex=False)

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

    # HuggingFaceEmbeddings 구성
    model_kwargs = {'device': 'cpu'}
    encode_kwargs = {'normalize_embeddings': True}
    hf = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )

    # 기존 ChromaDB 인스턴스 로드
    db = Chroma(persist_directory=chromastore_name, embedding_function=hf)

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


# 파이썬 명령어로 실행할 수 있음
if __name__ == '__main__':
    app.run(host='127.0.0.1', debug=True)
