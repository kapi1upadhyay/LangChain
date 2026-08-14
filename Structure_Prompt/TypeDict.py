from typing import Optional, Literal

from pydantic import BaseModel, Field

from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate


# -------------------------------
# Load local Hugging Face model
# -------------------------------
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 512,
        "temperature": 0.2,
        "do_sample": False,
        "return_full_text": False,
    },
)

model = ChatHuggingFace(llm=llm)


# -------------------------------
# Pydantic Schema
# -------------------------------
class Review(BaseModel):
    key_themes: list[str] = Field(
        description="Key themes discussed in the review"
    )

    summary: str = Field(
        description="Short summary of the review"
    )

    sentiment: Literal["pos", "neg"] = Field(
        description="Overall sentiment"
    )

    pros: Optional[list[str]] = Field(
        default=None,
        description="List of pros"
    )

    cons: Optional[list[str]] = Field(
        default=None,
        description="List of cons"
    )

    name: Optional[str] = Field(
        default=None,
        description="Reviewer name if available"
    )


# -------------------------------
# Output Parser
# -------------------------------
parser = PydanticOutputParser(pydantic_object=Review)


# -------------------------------
# Prompt
# -------------------------------
prompt = PromptTemplate(
    template="""
You are an expert review analyzer.

Extract the review into the given JSON schema.

{format_instructions}

Review:
{review}
""",
    input_variables=["review"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)


# -------------------------------
# Chain
# -------------------------------
chain = prompt | model


review = """
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse!

The Snapdragon 8 Gen 3 processor makes everything lightning fast.

The battery easily lasts a full day.

The camera quality is amazing, especially at night.

However, the phone is quite heavy.

Samsung still includes too much bloatware.

The price is also very high.

Pros:
- Powerful processor
- Excellent camera
- Long battery life
- S-Pen support

Cons:
- Heavy
- Expensive
- Bloatware
"""


# -------------------------------
# Invoke
# -------------------------------
response = chain.invoke({"review": review})

print("Raw Response:\n")
print(response.content)

print("\n-----------------------------\n")

try:
    result = parser.parse(response.content)

    print("Parsed Output:\n")
    print(result)

except Exception as e:
    print("Parsing Failed!")
    print(e)