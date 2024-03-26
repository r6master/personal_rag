import os
import sys
import logging
from langchain.chat_models import ChatOpenAI
from config import model_name, google_api_key, chromastore_name, openai_api_key, collection_name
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
    query = "how to i fix front turn signal bulb?"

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

doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf, collection_name=collection_name)

llm = ChatOpenAI(model_name="gpt-3.5-turbo", 
                 temperature=0)

retriever = MultiQueryRetriever.from_llm(
    retriever=doc_search.as_retriever(search_kwargs={'k': 3}),
    include_original=True,
    llm=llm
)

llm_prompt = PromptTemplate(
    input_variables=["query", "contexts"],
    template="""
        You are an engineering expert. If there exists an answer in the contexts to a question, you should provide a summarized response. 
        There are 3 types of questions: specification inquiries, problem-solving questions and simple inquiry.
        If the question is specification inquiries then provide a direct answer using contexts, in this case the specific number and units are the most important usally.
        If the question is asking for a problem-solving method and the answer can be expressed in a step-by-step manner using contexts.
        If the question is simple inquiry then just provide summrized answer.
        If the question cannot be answered using the information provided say "I can't find proper document to answer"

        Contexts: {contexts}

        Question: {query}
    """
)

qa_chain = LLMChain(llm=llm, prompt=llm_prompt)

def retrieval_transform(inputs: dict) -> dict:
    docs = retriever.get_relevant_documents(query=inputs["question"])
    metadata = []
    for doc in docs:
            metadata.append(doc.metadata)
    # metadata = ", ".join([f"[[{i+1}]](source={doc.metadata['source']}&page={doc.metadata['page']})" for i, doc in enumerate(docs)])
    docs = [d.page_content for d in docs]
    docs_dict = {
        "query": inputs["question"],
        "contexts": "\n---\n".join(docs),
        "metadata": metadata  # Include metadata in the output
    }
    return docs_dict

retrieval_chain = TransformChain(
    input_variables=["question"],
    output_variables=["query", "contexts", "metadata"],
    transform=retrieval_transform
)

rag_chain = SequentialChain(
    chains=[retrieval_chain, qa_chain],
    input_variables=["question"],  # we need to name differently to output "query"
    output_variables=["query", "contexts", "text", "metadata"]
)

out = rag_chain({"question": query})
print(out["text"] + "\n\nReferences:\n" + out["metadata"])