from dotenv import load_dotenv
import os
import streamlit as st
from transformers import pipeline
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.prompts import load_prompt

load_dotenv()

model_path = os.getenv("LOCAL_MODEL_PATH", "/Users/kapilupadhyay/Desktop/LangChain-1/model")

local_pipe = pipeline(
    "text-generation",
    model=model_path,
    tokenizer=model_path,
    max_new_tokens=256,
    temperature=0.7,
    do_sample=True,
)

llm = HuggingFacePipeline(pipeline=local_pipe)
model = ChatHuggingFace(llm=llm)

st.header('Reasearch Tool')

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template = load_prompt('template.json')



if st.button('Summarize'):
    chain = template | model
    result = chain.invoke({
        'paper_input':paper_input,
        'style_input':style_input,
        'length_input':length_input
    })
    st.write(result.content)