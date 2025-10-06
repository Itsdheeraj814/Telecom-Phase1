

# import shutil
# shutil.rmtree("chroma_store", ignore_errors=True)


# import pandas as pd
# from sentence_transformers import SentenceTransformer
# from langchain_community.document_loaders import DataFrameLoader
# from langchain_community.vectorstores import Chroma
# from langchain.chains import RetrievalQA
# from langchain_openai import ChatOpenAI
# from langchain.prompts import PromptTemplate

# # --- 1. API Key ---
# API_KEY = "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"

# # --- 2. Load CSV ---
# df = pd.read_csv("customer.csv")

# # Build a content column for embeddings
# df["content"] = df.apply(
#     lambda r: f"Name: {r['Name']}\nNumber: {r['Number']}\nType: {r['Type']}\nfav-food: {r['fav-food']}",
#     axis=1
# )

# # Load into LangChain documents
# loader = DataFrameLoader(df, page_content_column="content")
# docs = loader.load()  # One document per row

# # --- 3. Embeddings ---
# sbert = SentenceTransformer("all-MiniLM-L6-v2")

# class LocalEmbeddings:
#     def embed_documents(self, texts):
#         return sbert.encode(texts, show_progress_bar=False).tolist()

#     def embed_query(self, text):
#         return sbert.encode([text])[0].tolist()

# # --- 4. Vectorstore (Chroma for semantic retrieval) ---
# vectorstore = Chroma.from_documents(
#     documents=docs,
#     embedding=LocalEmbeddings(),
#     persist_directory="chroma_store"
# )

# retriever = vectorstore.as_retriever()

# # --- 5. LLM Setup ---
# llm = ChatOpenAI(
#     openai_api_key=API_KEY,
#     model="gpt-3.5-turbo",
#     base_url="https://openrouter.ai/api/v1"
# )

# # --- 6. Prompt Template ---
# template = """
# You are a CSV assistant. Use ONLY the provided context to answer.
# If the information is truly not present in the context, say "Not found in CSV".
# Be flexible with wording — treat singular/plural or similar phrases as the same 
# (e.g., "business" ≈ "business person", "student" ≈ "students").

# Always generate greetings for each matching row in the CSV context.
# Use the Name and Type from the context, and you may also mention their favorite food.

# Context:
# {context}

# Question: {question}
# """


# prompt = PromptTemplate(input_variables=["context", "question"], template=template)

# # --- 7. RAG Chain ---
# qa = RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever=retriever,
#     chain_type="stuff",
#     chain_type_kwargs={"prompt": prompt},
#     return_source_documents=True
# )

# # --- 8. Queries ---
# q1 = "generate the greetings for each one in the csv"
# res1 = qa.invoke({"query": q1})

# q2 = "generate greetings for each student"
# res2 = qa.invoke({"query": q2})

# q3 = "generate greetings for each who are not students"
# res3 = qa.invoke({"query": q3})

# # --- 9. Output ---
# print("Q1:", q1)
# print("A1:", res1["result"])

# print("\n\nQ2:", q2)
# print("A2:", res2["result"])

# print("\n\nQ3:", q3)
# print("A3:", res3["result"])

import google.generativeai as genai
import os

genai.configure(api_key="AIzaSyAs4aHnVzq-3QyYwXtvcQ6pTF2w9-WjC6M")

for m in genai.list_models():
    print(m.name, m.supported_generation_methods)



