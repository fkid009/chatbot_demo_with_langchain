import os
from dotenv import load_dotenv

from path import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore


load_dotenv()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1500,
    chunk_overlap = 200
)

txt_path = os.path.join(Path.DOC_PATH, "학사.txt")
loader = TextLoader(txt_path, encoding = "utf-8")
document_list = loader.load_and_split(text_splitter)

embedding = OpenAIEmbeddings()

picone_api_key = os.environ.get("PINECONE_API_KEY")
index_name = "academic"
pc = Pinecone(api_key = picone_api_key)

db = PineconeVectorStore.from_documents(
    documents = document_list,
    embedding = embedding,
    index_name = index_name
)