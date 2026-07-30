from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()
llm = ChatOpenAI(temperature=0, api_key=os.getenv("api_key"), model=os.getenv("model"), base_url=os.getenv("base_url"))