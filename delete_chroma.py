from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from config import model_name, chromastore_name, collection_name_zinnotech

target_id = '3927b92f-bbcd-40d7-8810-2d6e4e0ab3d9.pdf'

# HuggingFaceEmbeddings 구성
hf = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf, collection_name=collection_name_zinnotech)
collection = doc_search.get()

#create a function to delete all docs
def delete_all_docs():
    for index in range(len(collection['ids'])):
        id = collection['ids'][index]
        doc_search.delete(id)

    print("All documents deleted.")
        
def delete_doc(target):
    for index in range(len(collection['ids'])):
        id = collection['ids'][index]
        metadata = collection['metadatas'][index]

        if metadata['source'].endswith(target):
            doc_search.delete(id)

    print("document deleted.")

delete_all_docs()