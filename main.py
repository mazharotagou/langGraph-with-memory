from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
import gradio as gr
from langgraph.prebuilt import ToolNode, tools_condition
import requests
import os
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_community.utilities import GoogleSerperAPIWrapper
import sqlite3

from dotenv import load_dotenv
load_dotenv(override = True)

db_path = "memory.db"
conn = sqlite3.connect(db_path, check_same_thread = False)
sql_memory = SqliteSaver(conn)


memory = MemorySaver()



@tool("tool_search")
def tool_search(query : str):
    """Useful when you need more information from online sources."""
    serper = GoogleSerperAPIWrapper()
    search_result = serper.run(query)
    return search_result




#print(tool_search.invoke("What is the history of Pattoki"))

#Push Notificaiton tool

pushover_token = os.getenv("PUSHOVER_TOKEN")
pushover_user = os.getenv("PUSHOVER_USER")
pushover_url = "https://api.pushover.net/1/messages.json"

@tool("tool_push")
def tool_push(text : str):
    """ useful for when you want to send a push notification """
    requests.post(pushover_url, data = {"token" : pushover_token,
    "user" : pushover_user, "message" : text})

tools = [tool_push, tool_search]

class State(TypedDict):
    messages : Annotated[list, add_messages]

graph_builder = StateGraph(State)

llm = ChatOpenAI(model = "gpt-4o-mini")
llm_with_tools = llm.bind_tools(tools)

def chatbot(state : State):
    return {
        "messages" : [llm_with_tools.invoke(state["messages"])]
    }



graph_builder.add_node(chatbot, "chatbot")
graph_builder.add_node("tools", ToolNode(tools = tools))

graph_builder.add_conditional_edges("chatbot", tools_condition, "tools")
graph_builder.add_edge("tools", "chatbot")
graph_builder.add_edge(START, "chatbot")

graph = graph_builder.compile(checkpointer = sql_memory)

config = {"configurable" : {"thread_id" : "5"}}

def chat(user_input : str, history):
    result = graph.invoke({"messages" : [{"role" : "user", "content" : user_input}]}, config = config)
    return result["messages"][-1].content

gr.ChatInterface(chat).launch()

