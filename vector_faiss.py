import os
import fitz  # PyMuPDF
from google.cloud import storage
from langchain.text_splitter import RecursiveCharacterTextSplitter
from io import BytesIO
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from config import model_name, gcp_credentials, bucket_name_dev, vectorstore_name, bucket_path

# 환경 변수를 통해 인증 정보 설정
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = gcp_credentials

# Google Cloud Storage 클라이언트 생성
client = storage.Client()

# 버킷 참조 생성
bucket = client.get_bucket(bucket_name_dev)

# 특정 경로 안의 모든 객체 나열
blobs = bucket.list_blobs(prefix=bucket_path)

# PDF 파일을 벡터화하는 함수
def vectorize_pdf(blob):
    # 내용을 바이트 배열로 읽어오기
    file_bytes = blob.download_as_bytes()

    # PDF 파일을 메모리에 로드
    pdf_stream = fitz.open(stream=BytesIO(file_bytes), filetype="pdf")

    # 모든 페이지의 텍스트 추출
    doc_content = ''
    for page in pdf_stream:
        doc_content += page.get_text()

    # 텍스트 분할
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_doc = text_splitter.create_documents(text_splitter.split_text(doc_content))

    print(split_doc[:1])

    return split_doc

# 모든 PDF 파일에 대해 벡터화 수행
all_docs = []
for blob in blobs:
    if blob.name.endswith(".pdf"):
        print(f"Processing {blob.name}")
        split_docs = vectorize_pdf(blob)
        all_docs.extend(split_docs)

# HuggingFaceEmbeddings 구성
hf = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 모든 문서를 벡터화하고 FAISS 벡터 스토어에 저장
# vectorstore = FAISS.from_documents(all_docs, hf)
# vectorstore.save_local(vectorstore_name)
# 모든 문서를 FAISSDocument 객체로 변환
all_docs = [FAISS.from_documents(doc["text"], doc["metadata"]) for doc in all_docs]

# 모든 문서를 벡터화하고 FAISS 벡터 스토어에 저장
vectorstore = FAISS.from_documents(all_docs, hf)
vectorstore.save_local(vectorstore_name)

# results_with_scores = vectorstore.similarity_search_with_score("APS voltage drops")
# for doc, score in results_with_scores:
#     print(doc)