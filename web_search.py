import os
from tavily import TavilyClient

def search_web(query: str, max_results: int = 6):
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    response = client.search(query=query, search_depth="advanced", max_results=max_results)
    return response.get("results", [])
