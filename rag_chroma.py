import os
import sys
import openai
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
    query = "how do i fix Condenser Fan blockage?"

os.environ["GOOGLE_API_KEY"] = google_api_key
os.environ["OPENAI_API_KEY"] = openai_api_key

model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}
hf = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

doc_search = Chroma(persist_directory=chromastore_name, embedding_function=hf)

# llm = GoogleGenerativeAI(model="gemini-pro", 
#                             temperature = 0.1, 
#                             convert_system_message_to_human=True)
llm = ChatOpenAI(model_name="gpt-3.5-turbo", 
                    temperature=0.1)

retriever_from_llm = MultiQueryRetriever.from_llm(
    retriever=doc_search.as_retriever(), 
    include_original=True,
    llm=llm
)

unique_docs = retriever_from_llm.get_relevant_documents(query=query)

template="""
Provide answer as JSON format:
{{
    summary: "Summarize the following information: {context}",
    steps: "provide step-by-step instructions as an array if possible: {context}",
    metadata: {metadata}
}}
"""

doc_prompt = PromptTemplate.from_template("{page_content}")
llm_prompt = PromptTemplate.from_template(template)

# The chain implements the following pipeline:
# 1. Extract data from documents and save to variable `text`.
# 2. This `text` is then passed to the prompt and input variable
#    in prompt is populated.
# 3. The prompt is then passed to the LLM (Gemini).
# 4. Output from the LLM is passed through an output parser
#    to structure the model response.

stuff_chain = (
    # Extract data from the documents and add to the key `text`.
    {
        "context": lambda docs: "\n\n".join(
            format_document(doc, doc_prompt) for doc in docs
        ),
        "metadata": lambda docs: docs[0].metadata
    }
    | llm_prompt         # Prompt for Gemini
    | llm                # Gemini function
    | StrOutputParser()  # output parser
)

result = stuff_chain.invoke(unique_docs)

# Output the result as Markdown
print(result)