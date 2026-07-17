from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

documents = []

files = [
    "data/attendance_policy.pdf",
    "data/placement_rules.pdf",
    "data/academic_calendar.pdf"
]

for file in files:
    loader = PyPDFLoader(file)
    docs = loader.load()
    documents.extend(docs)

print(f"Loaded {len(documents)} documents")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("Vector database created successfully!")

print("STEP 1")
load_dotenv()

print("STEP 2")
genai.configure(...)

print("STEP 3")
model = genai.GenerativeModel(...)

print("STEP 4")
embedding_model = HuggingFaceEmbeddings(...)

print("STEP 5")
vector_db = Chroma(...)

print("STEP 6")