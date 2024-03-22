import os
import sys
import fitz  # PyMuPDF
from google.cloud import storage
from langchain.text_splitter import RecursiveCharacterTextSplitter
from io import BytesIO
from langchain.embeddings import HuggingFaceEmbeddings
import tiktoken
from langchain.vectorstores import Chroma
from config import model_name, gcp_credentials_dev, bucket_name, chromastore_name

split_text=['test',
            'split']
meta = {'source': '8f301155-bba9-473e-8832-ae5542e46328/pdf/444b37b3-a9c1-4b77-8bfc-b49aa837569a/444b37b3-a9c1-4b77-8bfc-b49aa837569a.pdf', 'page': 2}

# tokenizer definition
tokenizer = tiktoken.get_encoding("cl100k_base")
tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")

def tiktoken_len(text):
    tokens = tokenizer.encode(text)
    return len(tokens)

# 텍스트 분할 및 메타데이터 유지
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0, length_function=tiktoken_len, is_separator_regex=False)

# 각 텍스트 조각에 대응하는 메타데이터 생성
meta_list = [meta for _ in split_text]

# create_documents 메서드를 사용하여 Document 객체 생성
documents = text_splitter.create_documents(split_text, meta_list)

print(documents)