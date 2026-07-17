from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenAI

load_dotenv()

model = ChatGoogleGenAI(
    model="gemini-2.5-flash-lite",
    temperature=0.7,
)

response = model.invoke("What is the capital of France?")
print(response.content)