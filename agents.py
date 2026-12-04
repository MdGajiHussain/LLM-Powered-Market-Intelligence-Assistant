
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# Load environment variables
load_dotenv()

# Check Gemini API Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Please add it to your .env file."
    )


# Gemini LLM Configuration
def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GEMINI_API_KEY,
        temperature=0.2
    )


# Research Agent State
class ResearchState(TypedDict):
    topic: str
    question: str
    search_results: str
    draft: str
    final_report: str


# Research Node
def research_node(state: ResearchState):
    prompt = f"""
You are a professional market research analyst.

Topic: {state['topic']}

Research Question:
{state['question']}

Web Research Material:
{state['search_results']}

Instructions:
1. Analyze the available research material.
2. Identify important market trends.
3. Separate verified facts from estimates.
4. Do not invent statistics or sources.
5. Mention missing information clearly.

Create a structured first draft.
"""

    response = get_llm().invoke(prompt)

    return {
        "draft": response.content
    }


# Review Node
def review_node(state: ResearchState):
    prompt = f"""
You are a senior market research report reviewer.

Improve the following market research report.

Topic:
{state['topic']}

Research Draft:
{state['draft']}

Instructions:
- Be factual, clear and professional.
- Do not invent statistics or citations.
- Clearly mention uncertainty.
- Remove repeated information.
- Make recommendations practical.

Return the final report using these sections:

1. Executive Summary
2. Market Overview
3. Latest Market Trends
4. Competitor Analysis
5. Market Opportunities
6. Risks and Challenges
7. Strategic Recommendations
8. Sources and Limitations
"""

    response = get_llm().invoke(prompt)

    return {
        "final_report": response.content
    }


# Build LangGraph Workflow
def build_graph():

    graph = StateGraph(ResearchState)

    graph.add_node("research", research_node)
    graph.add_node("review", review_node)

    graph.add_edge(START, "research")
    graph.add_edge("research", "review")
    graph.add_edge("review", END)

    return graph.compile()


# Run Market Research Agent
def run_market_agent(
    topic: str,
    question: str,
    search_results: list
):

    context = "\n\n".join(
        f"""
Title: {x.get('title', '')}
URL: {x.get('url', '')}
Content: {x.get('content', '')}
"""
        for x in search_results
    )

    if not context.strip():
        context = "No external web research material was provided."

    result = build_graph().invoke({
        "topic": topic,
        "question": question,
        "search_results": context,
        "draft": "",
        "final_report": ""
    })

    return result["final_report"]
