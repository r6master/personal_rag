import os
import sys
import logging
import re
from langchain.chat_models import ChatOpenAI
from config import model_name, google_api_key, chromastore_name, openai_api_key, collection_name_zinnotech
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.chains import TransformChain
from langchain.chains import SequentialChain

if len(sys.argv) > 1:
    query = sys.argv[1]
else:
    query = "what cause the Signal horn alarm?"

os.environ["GOOGLE_API_KEY"] = google_api_key
os.environ["OPENAI_API_KEY"] = openai_api_key

logging.basicConfig()
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}
hf = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf, collection_name=collection_name_zinnotech)

llm = ChatOpenAI(model_name="gpt-3.5-turbo", 
                 temperature=0)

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
        There are 3 types of questions: specification inquiries, problem-solving questions and simple inquiry.
        type 1) If the question asks about a specific number or detailed specifications, please use the numbers from the context to answer it.
        type 2) If the question is asking for a problem-solving method and the answer can be expressed in a step-by-step manner using contexts.
        type 3) If the question does not fit into the above two categories, please provide a summarized answer.
        If the question cannot be answered based on 3 types above then provided say "I can't find proper document to answer"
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

# 중복 제거
unique_source = []
seen = set()
for item in result["metadata"]:
    key = (item['page'], item['source'])
    if key not in seen:
        unique_source.append(item)
        seen.add(key)

print(result["text"] + "\n\nReferences:\n" + str(unique_source))
