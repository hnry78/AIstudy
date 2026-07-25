import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch, RunnableParallel
import asyncio

#the initialization of the llm model
from dotenv import load_dotenv
load_dotenv()
try:
   llm = ChatOpenAI(
       model=os.getenv("model"),
       api_key=os.getenv("api_key"),
       base_url=os.getenv("base_url"),
       temperature=0,
   )
   print(f"Language model initialized: {llm.model}")
except Exception as e:
   print(f"Error initializing language model: {e}")
   llm = None

#Simulate an online computer store


#part1: Extract the technical specifications from the text input
prompt_extract = ChatPromptTemplate.from_messages([
    ("system", "Extract the technical computer specifications from the following text:\n\n{text_input}")
])
extract_chain = prompt_extract|llm|StrOutputParser()

str_transform = ChatPromptTemplate.from_template(
   "Transfom the following specifications into a JSON poject with needed keys:\n\n{specifications}"
)
full_chain = (
   {"specifications": extract_chain}
   | str_transform
   | llm
   | StrOutputParser()
)

#part2: identify the user's need and choose the proper handler
def buying_handler(request: str) -> str:
   print("\n--- DELEGATING TO BUYING HANDLER ---")
   return f"Buying Handler processed request: '{request}'. Result: Simulated buying action."
def searching_handler(request: str) -> str:
    print("\n--- DELEGATING TO SEARCHING HANDLER ---")
    return f"Searching Handler processed request: '{request}'. Result: Simulated searching action."
def refunding_handler(request: str) -> str:
    print("\n--- DELEGATING TO REFUNDING HANDLER ---")
    return f"Refunding Handler processed request: '{request}'. Result: Simulated refunding action."
def unclear_handler(request: str) -> str:
    print("\n--- HANDLING UNCLEAR REQUEST ---")
    return f"Coordinator could not delegate request: '{request}'. Please clarify."
coodinator_router_prompt = ChatPromptTemplate.from_messages([
    ("system", """Analyze the user's request and slect the appropiate handler to process it.
    -If the request is related to buying acomputer, output 'buying'.
    -If the request is related to searching for a computer, output 'searching'.
    -If the request is related to refunding a computer, output 'refunding'.
    -If the request is unclear or doesn't fit either category, output 'unclear'.
    ONLY output one word: 'buying', 'searching', 'refunding', or 'unclear'.
    """),
    ("user", "{request}")
])
select_chain = coodinator_router_prompt|llm|StrOutputParser()




map_chain = RunnableParallel(
    {
        "extracted": full_chain,
        "decision": select_chain,
        "request": RunnablePassthrough()
    }
)

buying_advice = ChatPromptTemplate.from_messages([
    ("system", """Provide advice based on the following information and the user's request:
    extracted Specifications: {extracted}
    User's decision: {decision}
"""),
    ("user", "User's request: {request}")
])

advice_chain = map_chain | buying_advice | llm | StrOutputParser()

async def main():
    request = "I want to buy a new gaming laptop with high-end graphics and fast processing."
    result = await advice_chain.ainvoke(request)
    print("\n--- Final Response ---\n")
    print(result)
asyncio.run(main())