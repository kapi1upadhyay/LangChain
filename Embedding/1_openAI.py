from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

openai_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimension=32
)

embedding = openai_embeddings.embed_query("What is the capital of France?")
print(embedding)