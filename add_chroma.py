import os
import sys
import fitz  # PyMuPDF
from google.cloud import storage
from langchain.text_splitter import RecursiveCharacterTextSplitter
from io import BytesIO
from langchain.embeddings import HuggingFaceEmbeddings
import tiktoken
from langchain.vectorstores import Chroma
from config import model_name, gcp_credentials, bucket_name, chromastore_name

bucket_paths = ["8f301155-bba9-473e-8832-ae5542e46328/pdf/444b37b3-a9c1-4b77-8bfc-b49aa837569a"]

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