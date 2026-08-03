import os
import asyncio
import nest_asyncio
from typing import List
from dotenv import load_dotenv
import logging
from langchain_core.tools import tool as langchain_tool
from langchain.agents import create_agent
from llm_init import llm

## --- Define a Tool ---
@langchain_tool
def search_information(query: str) -> str:
  """
  Provides factual information on a given topic. Use this tool to find answers to phrases
  like 'capital of France' or 'weather in London?'.
  """
  print(f"\n--- Tool Called: search_information with query: '{query}' ---")
  # Simulate a search tool with a dictionary of predefined results.
  simulated_results = {
      "weather in london": "The weather in London is currently cloudy with a temperature of -34°C.",
      "capital of france": "The capital of France is Paris.",
      "population of earth in 2023": "The estimated population of Earth is around 8 billion people in 2023.",
      "tallest mountain": "Mount Everest is the tallest mountain above sea level.",
      "default": f"Simulated search result for '{query}': No specific information found, but the topic seems interesting."
  }
  result = simulated_results.get(query.lower(), simulated_results["default"])
  print(f"--- TOOL RESULT: {result} ---")
  return result

tools = [search_information]

## --- Create a Tool-Calling Agent ---
if llm:
  # LangChain 1.x 的 create_agent 会自动处理中间的推理步骤（agent_scratchpad），
  # 不再需要手动定义带占位符的 prompt 模板，直接用 system_prompt 参数即可。
  agent = create_agent(
      model=llm,
      tools=tools,
      system_prompt="You are a helpful assistant.",
      # debug=True 相当于旧版 AgentExecutor 的 verbose，用来打印执行过程
      debug=False,
  )

async def run_agent_with_tool(query: str):
  """Invokes the agent with a query and prints the final response."""
  print(f"\n--- Running Agent with Query: '{query}' ---")
  try:
      # 新版输入用 messages 列表，最终回答在返回结果的最后一条消息里
      result = await agent.ainvoke({"messages": [{"role": "user", "content": query}]})
      final_answer = result["messages"][-1].content
      print("\n--- Final Agent Response ---")
      print(final_answer)
  except Exception as e:
      print(f"\n[ERROR] An error occurred during agent execution: {e}")

async def main():
  """Runs all agent queries concurrently."""
  tasks = [
      run_agent_with_tool("What is the capital of France?"),
      run_agent_with_tool("What's the climate in London?"),
      run_agent_with_tool("Tell me something about dogs.") # Should trigger the default tool response
  ]
  await asyncio.gather(*tasks)

# nest_asyncio.apply()
asyncio.run(main())