import os
from IPython.display import Markdown
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnableMap
from config import model_name, google_api_key, vectorstore_name
from langchain.chains import RetrievalQA

os.environ["GOOGLE_API_KEY"] = google_api_key

model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}
hf = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs
)

query = "how do i fix Condenser Fan blockage?"
doc_search = FAISS.load_local(vectorstore_name, hf)

# Define the prompt templates
template_1 = """
Given the question:
{question}

Please generate 4 slightly different variations of this question.
"""

template_2 = """
Given the context:
{context}

Please answer the question:
{question}

Your answer should be based solely on the provided context.
"""

template_3 = """
Given the answers:
{answers}

Please organize the information into a step-by-step guide, if possible. otherwise, provide a summary.
"""

prompt_1 = ChatPromptTemplate.from_template(template_1)
prompt_2 = ChatPromptTemplate.from_template(template_2)
prompt_3 = ChatPromptTemplate.from_template(template_3)

retriever = doc_search.as_retriever(search_type="mmr", search_kwargs={'k': 3, 'fetch_k': 10})

gemini = ChatGoogleGenerativeAI(model="gemini-pro", temperature = 0.1, convert_system_message_to_human=True)

def get_documents_with_metadata(retrieved_ids):
  """
  벡터 ID 리스트를 받아 해당 문서 정보와 메타데이터를 반환합니다.
  """
  documents = doc_search.get_documents(retrieved_ids)
  for doc, retrieved_id in zip(documents, retrieved_ids):
    doc.metadata["id"] = retrieved_id  # 검색된 ID 추가
  return documents

# Define the chains for each pass
chain_1 = prompt_1 | gemini
chain_2 = RunnableMap({
    "context": lambda x: retriever.get_relevant_documents(x['question']),
    "question": lambda x: x['question']
}) | prompt_2 | gemini
chain_3 = prompt_3 | gemini

# Execute the chains
# 1st pass: Generate question variations
first_pass_result = chain_1.invoke({'question': query}).content

# 2nd pass: Retrieve answers based on FAISS and refine
second_pass_input = {'question': first_pass_result}
second_pass_result = chain_2.invoke(second_pass_input).content

# 3rd pass: Organize answers into a step-by-step guide
third_pass_input = {'answers': second_pass_result}
third_pass_result = chain_3.invoke(third_pass_input).content

# 검색 결과 출력 (파일명과 위치 정보 추가)
# for answer in third_pass_result:
#     print(answer)
#   # 검색된 문서 정보 (metadata) 에서 파일명과 위치 추출
#   document_id = answer["metadata"]["id"]
#   document_info = doc_search.get_document(document_id)
#   file_name = document_info.metadata["file_name"]
#   file_location = document_info.metadata["file_location"]
#   print(f"Answer from: {file_name} ({file_location})")
#   print(answer["generated_text"])
    

qa = RetrievalQA.from_chain_type(
    llm=gemini, 
    chain_type="stuff", 
    retriever=retriever, 
    verbose=True
)

result = qa.run(query)

print(result)