import os
import asyncio
import nest_asyncio
from typing import List
from dotenv import load_dotenv
import logging
from langchain_core.tools import tool as langchain_tool
from langchain.agents import create_agent
from llm_init import llm

import subprocess
from typing import Dict, Any
from pathlib import Path

WORKSPACE = Path("./agent_workspace").resolve()
WORKSPACE.mkdir(exist_ok=True)

@langchain_tool
def run_bash(cmd: str) -> Dict[str, Any]:
    """
    Executes a bash command in a controlled environment and returns the output.
    This tool is designed to safely run shell commands, capturing their output and handling errors.
    """
    banned = ["rm -rf", "sudo", "curl", "wget", "nc", "mkfs", "dd"]
    #防止危险命令
    if any(b in cmd.lower() for b in banned):
        return {"status": "error", "output": "CommandBlocked: Potentially dangerous"}
    try:
        res = subprocess.run(
            cmd, shell=True,
            capture_output=True, text=True, timeout=15,
            cwd=WORKSPACE
        )
        output = res.stdout if res.returncode == 0 else res.stderr
        return {"status": "success" if res.returncode == 0 else "error", "output": output.strip()}
    except subprocess.TimeoutExpired:
        return {"status": "error", "output": "Timeout: >15s"}
    except Exception as e:
        return {"status": "error", "output": f"BashError: {e}"}

if llm:
    agent = create_agent(
        model=llm,
        tools=[run_bash],
        system_prompt="You are a helpful assistant that can execute bash commands in a controlled environment.",
        debug=False,
    )
def run_agent_with_bash(query: str):
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": query}]})
        answer = result["messages"][-1].content
        print(answer)
    except Exception as e:
        print(f"[ERROR] An error occurred during agent execution: {e}")
if __name__ == "__main__":
    run_agent_with_bash("List all files in the current directory and show their sizes.")