from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Load the model locally
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "temperature": 0.7,
        "do_sample": True,
    },
)

# Wrap it as a chat model
chat = ChatHuggingFace(llm=llm)

# Chat loop
while True:
    user_input = input("User: ")

    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the chat.")
        break

    result = chat.invoke(user_input)
    print("Model:", result.content)