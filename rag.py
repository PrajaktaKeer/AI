from openai import OpenAI
import numpy
from dotenv import load_dotenv
import os
import json

load_dotenv()

client = OpenAI (
    base_url=os.getenv("BASE_URL"), #ollama serve
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBEDDING_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

#Load the documents
def load_documents(folder=KB_FOLDER):
    documents = []

    for filename in sorted(os.listdir(folder)):
        if  not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "source" : filename,
                "text" : f.read()
            })

    return documents

def generate_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text
    )
    return response.data[0].embedding

#add emebedding in the document
def add_embeddings(chunks):
    for chunk in chunks:
        vector = generate_embedding(chunk["text"])
        chunk["vector"] = vector

    return chunks

def cosine_similarity(a, b):
    dot_prod = numpy.dot(a, b)
    len_a = numpy.linalg.norm(a)
    len_b = numpy.linalg.norm(b)

    return dot_prod / (len_a * len_b)

#search top k chunks for a user query
def search(query, top_k=3):
    query_vector = generate_embedding(query)
    results = []

    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "score" : float(score),
            "source" : chunk["source"],
            "text" : chunk["text"],
            "size" : len(chunk["text"]),
            "chunk_id" : chunk["id"]
        })

    results.sort(key=lambda rec : rec["score"], reverse=True)
    return results[:top_k]

#testing method
# def test(query, chunks, top_k):
#     print("\nUser Query: " + query)

#     results = search(query, chunks, top_k)

#     for r in results:
#         print(f" {r['score']:.2f} - {r['source']} - {r['size']} characters")

#takes one file and creates multiple chunks from it. One section = one chunk
def chunk_document(document):
    chunks = []
    chunk_id = 0

    for part in document["text"].split("\n\n"):
        part.strip()
        if part:
            chunks.append({
                "id" : chunk_id,
                "source" : document["source"],
                "text" : part,
            })
            chunk_id+=1

    return chunks

def save_vector_score(chunks):
    with open(os.getenv("VECTOR_STORE_FILE"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)

def load_vector_store():
    with open(os.getenv("VECTOR_STORE_FILE"), "r", encoding="utf-8") as f:
        return json.load(f) #returns the chunks

def create_chunks():
    chunks = []

    if os.path.exists(os.getenv("VECTOR_STORE_FILE")):
        chunks = load_vector_store()
        print(f"Loaded {len(chunks)} chunks from vector store file.")
        return chunks

    documents = load_documents()

    for document in documents:
        chunks.extend(chunk_document(document))

    print(f"We have embedded {len(documents)} documents in {len(chunks)} chunks. All chunks are stored in vector store")

    add_embeddings(chunks)
    save_vector_score(chunks)
    return chunks


chunks = create_chunks()

# user_query = "what are the benefits of maternity leave?"

# test(user_query, chunks, 3)