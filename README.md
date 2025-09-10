# Dynamic Speculative Agent Planning with LangGraph

## Abstract

This project demonstrates a multi-agent system built with LangGraph for dynamic speculative planning. It leverages a supervisor agent to orchestrate specialist agents for complex task execution. The system is designed to be modular and extensible.

## Setup

To set up the environment:
```
conda create -n specplan python=3.10
conda activate specplan
pip install -r requirements.txt
```

To run the system, you need to set your Groq API key:
```
export GROQ_API_KEY=your_groq_key
```

## LangGraph Multi-Agent System

This project features a multi-agent system built with LangGraph, orchestrated by a supervisor agent.

**Architecture:**
- **Supervisor Agent:** Analyzes the user's request and routes it to the most appropriate specialist agent.
- **Specialist Agents:**
  - **GeneralAgent:** A general-purpose agent that can use tools (e.g., a calculator) to answer questions.
  - **CodeWriterAgent:** An expert programmer that writes high-quality Python code.

**How to Run:**
To use the multi-agent system, you can set `--approx_type` or `--target_type` to `multi_agent_system`.

Example:
```
python -m OpenAGI.runner --target_type multi_agent_system
```
This will run the multi-agent system as the target agent.