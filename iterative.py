import os
from typing import TypedDict,Annotated,Literal
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()


search_tool=TavilySearch(max_results=3)


tools=[search_tool]


#witer
writer_llm=ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.7
    

)

writer_llm_with_tools=writer_llm.bind_tools(tools)


#reviewer
review_llm=ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_kEY"),
    temperature=0.2
)


#state building
class State(TypedDict):
    topic:str
    messages:Annotated[list,add_messages]
    draft:str
    reviewer_feedback: str
    is_approved: bool
    attempt:int
    




