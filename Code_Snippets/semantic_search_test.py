from openai import OpenAI
import numpy
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI (
    base_url=os.getenv("BASE_URL"), #ollama serve
    api_key=os.getenv("API_KEY")
)

def generate_embedding(text):
    response = client.embeddings.create(
        model=os.getenv("EMBEDDING_MODEL"),
        input=text
    )
    return response.data[0].embedding

def cosine_similarity(a, b):
    dot_prod = numpy.dot(a, b)
    len_a = numpy.linalg.norm(a)
    len_b = numpy.linalg.norm(b)

    return dot_prod / (len_a * len_b);

text1 = generate_embedding("Python is a programming language")
text2 = generate_embedding("We can write AI code snippets in Python")
text3 = generate_embedding("I love eating apples every day")

cosine12 = cosine_similarity(text1, text2)
cosine13 = cosine_similarity(text1, text3)

print("Similarity between 1 and 2 = " + f"{cosine12:.2f}")
print("Similarity between 1 and 3 = " + f"{cosine13:.2f}")