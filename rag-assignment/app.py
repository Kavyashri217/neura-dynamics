from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load document
loader = TextLoader("policies/refund.txt")
docs = loader.load()

# Chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# Embeddings + Vector DB
embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(chunks, embeddings)

# LLM
llm = ChatOpenAI(temperature=0)

# RAG Chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=db.as_retriever(search_kwargs={"k": 3}),
)

# Test questions
questions = [
    "What is the refund period?",
    "How long does refund processing take?",
    "Is international shipping available?",
    "Who is the CEO?"
]

for q in questions:
    print(f"\nQ: {q}")
    print("A:", qa.run(q))
