import os
import sys
import logging
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from config import model_name, google_api_key, chromastore_name, openai_api_key
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAI
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.prompts import PromptTemplate
from langchain.schema.prompt_template import format_document
from langchain.schema import StrOutputParser

if len(sys.argv) > 1:
    query = sys.argv[1]
else:
    query = "how do i prevent crack weld?"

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

doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf)

llm = ChatOpenAI(model_name="gpt-3.5-turbo", 
                 temperature=0)

retriever_from_llm = MultiQueryRetriever.from_llm(
    retriever=doc_search.as_retriever(search_kwargs={'k': 1}),
    include_original=True,
    llm=llm
)

unique_docs = retriever_from_llm.get_relevant_documents(query=query)

if len(unique_docs) == 0:
    print("No similar documents found.")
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

    print(result)
    print(source2)