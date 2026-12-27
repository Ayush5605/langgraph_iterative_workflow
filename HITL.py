
import os
import uuid
from typing import TypedDict, Annotated

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch


# ============================================================
# 1. ENVIRONMENT
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env")


# ============================================================
# 2. TOOLS
# ============================================================

search_tool = TavilySearch(max_results=3)

tools = [search_tool]


# ============================================================
# 3. LLM CONFIGURATION
# ============================================================

writer_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=GEMINI_API_KEY,
    temperature=0.7
)

writer_llm_with_tools = writer_llm.bind_tools(tools)


# ============================================================
# 4. LANGGRAPH STATE
# ============================================================

class State(TypedDict):

    topic: str

    messages: Annotated[list, add_messages]

    draft: str

    review_feedback: str

    is_approved: bool

    attempt: int


# ============================================================
# 5. WRITER PROMPT
# ============================================================

WRITER_PROMPT = """
You are an expert LinkedIn content writer.

Your job is to write engaging, professional LinkedIn posts
about the given topic.

If the topic requires up-to-date information, statistics,
or current trends, use the Tavily web search tool first.

If you have received feedback on a previous draft,
carefully address every point in the new draft.

LINKEDIN POST RULES:

1. Strong hook in the first line.
2. One clear and valuable takeaway.
3. Easy to skim using short paragraphs.
4. Around 150-200 words.
5. Ends with an engaging question or call-to-action.
6. Professional but human tone.
7. Do not use hashtags.
8. Do not invent statistics or facts.
9. Return only the LinkedIn post without explanations.
"""


# ============================================================
# 6. NODE 1: WRITER AGENT
# ============================================================

def writer_node(state: State) -> dict:

    messages = state.get("messages", [])

    # Check if returning from tool execution
    continuing_after_tool = (
        len(messages) > 0
        and messages[-1].type == "tool"
    )

    attempt = state.get("attempt", 0)

    # Increment only when starting a new draft
    if not continuing_after_tool:
        attempt += 1

    print("\n" + "=" * 55)
    print(f"WRITER AGENT - ATTEMPT {attempt}")
    print("=" * 55)

    new_messages = []

    # Generate a new user prompt only when starting a draft
    if not continuing_after_tool:

        topic = state["topic"]
        feedback = state.get("review_feedback", "")

        if attempt == 1:

            user_message = (
                f"Write a professional LinkedIn post about: {topic}\n\n"
                "Search the web if current information is required."
            )

        else:

            user_message = (
                f"Your previous LinkedIn post about '{topic}' "
                "was rejected.\n\n"
                f"REVIEWER FEEDBACK:\n{feedback}\n\n"
                "Generate a completely improved version. "
                "Address every point in the feedback."
            )

        new_messages.append(
            HumanMessage(content=user_message)
        )

    # Preserve conversation history, including tool calls
    conversation = [
        SystemMessage(content=WRITER_PROMPT),
        *messages,
        *new_messages
    ]

    response = writer_llm_with_tools.invoke(conversation)

    new_messages.append(response)

    if response.tool_calls:
        print("\nWriter requested a tool call.")

    return {
        "messages": new_messages,
        "attempt": attempt
    }


# ============================================================
# 7. NODE 2: TOOL EXECUTION
# ============================================================

tool_node = ToolNode(tools)


# ============================================================
# 8. NODE 3: EXTRACT DRAFT
# ============================================================

def extract_draft_node(state: State) -> dict:

    last_message = state["messages"][-1]

    draft = last_message.content

    # Handle different content formats
    if isinstance(draft, list):

        text_blocks = []

        for block in draft:

            if isinstance(block, str):
                text_blocks.append(block)

            elif isinstance(block, dict) and "text" in block:
                text_blocks.append(block["text"])

        draft = "\n".join(text_blocks)

    if not isinstance(draft, str) or not draft.strip():
        raise ValueError("Writer returned an empty draft.")

    print("\n" + "=" * 55)
    print("GENERATED LINKEDIN POST")
    print("=" * 55)

    print(draft)

    return {
        "draft": draft
    }


# ============================================================
# 9. CONDITIONAL ROUTING: TOOL CALLING
# ============================================================

def should_use_tool(state: State) -> str:

    last_message = state["messages"][-1]

    if last_message.tool_calls:

        print("\nWriter requested a tool call.")

        return "tools"

    print("\nWriter completed the draft.")

    return "extract_draft"


# ============================================================
# 10. NODE 4: HUMAN REVIEW
# ============================================================

def human_review_node(state: State) -> dict:

    print(
        f"\nHuman review - Attempt {state['attempt']}"
    )

    # Pause execution and wait for human input
    human_response = interrupt({

        "draft": state["draft"],

        "attempt": state["attempt"],

        "instruction": (
            "Type 'approved' to accept the post, "
            "or provide feedback to request a rewrite."
        )
    })

    response = str(human_response).strip()

    if response.lower() in [
        "approved",
        "approve",
        "yes",
        "ok",
        "good"
    ]:

        return {
            "is_approved": True,
            "review_feedback": "Approved by human."
        }

    return {
        "is_approved": False,
        "review_feedback": response
    }


# ============================================================
# 11. CONDITIONAL ROUTING: REVIEW LOOP
# ============================================================

def should_stop_looping(state: State):

    if state["is_approved"]:

        print("\nPost approved successfully!")

        return END

    if state["attempt"] >= 3:

        print("\nMaximum attempts reached.")

        return END

    print("\nSending feedback back to writer...")

    return "writer"


# ============================================================
# 12. BUILD LANGGRAPH
# ============================================================

graph = StateGraph(State)


# Register nodes

graph.add_node("writer", writer_node)

graph.add_node("tools", tool_node)

graph.add_node("extract_draft", extract_draft_node)

graph.add_node("human", human_review_node)


# START -> WRITER

graph.add_edge(START, "writer")


# WRITER -> TOOLS OR EXTRACT DRAFT

graph.add_conditional_edges(
    "writer",
    should_use_tool,
    {
        "tools": "tools",
        "extract_draft": "extract_draft"
    }
)


# TOOLS -> WRITER

graph.add_edge("tools", "writer")


# EXTRACT DRAFT -> HUMAN REVIEW

graph.add_edge("extract_draft", "human")


# HUMAN REVIEW -> WRITER OR END

graph.add_conditional_edges(
    "human",
    should_stop_looping,
    {
        "writer": "writer",
        END: END
    }
)


# ============================================================
# 13. CHECKPOINTING
# ============================================================

checkpointer = MemorySaver()

app = graph.compile(
    checkpointer=checkpointer
)


# ============================================================
# 14. MAIN APPLICATION
# ============================================================

def main():

    print("\n" + "=" * 55)

    print("LINKEDIN POST GENERATOR - HITL EDITION")

    print("=" * 55)

    print("\nThis application uses:")

    print("1. Gemini - Content generation")
    print("2. Tavily - Web search")
    print("3. LangGraph - Workflow orchestration")
    print("4. Human-in-the-loop - Post approval")
    print("5. MemorySaver - Checkpointing")

    print("\n" + "=" * 55)

    topic = input(
        "\nWhat topic do you want a LinkedIn post about?\n> "
    ).strip()

    if not topic:

        print("\nNo topic provided. Exiting.")

        return

    # Unique thread ID for each execution
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }

    initial_state = {

        "topic": topic,

        "messages": [],

        "draft": "",

        "review_feedback": "",

        "is_approved": False,

        "attempt": 0
    }

    try:

        print("\nStarting generation...\n")

        # Initial graph execution
        result = app.invoke(
            initial_state,
            config=config
        )

        # Handle human interrupts
        while result.get("__interrupt__"):

            interrupt_data = result["__interrupt__"][0].value

            print("\n" + "=" * 55)

            print(
                f"DRAFT FOR REVIEW - ATTEMPT "
                f"{interrupt_data['attempt']}"
            )

            print("=" * 55)

            print(interrupt_data["draft"])

            print("\n" + "=" * 55)

            print(interrupt_data["instruction"])

            human_input = input(
                "\nYour response: "
            ).strip()

            if not human_input:
                print("Please provide approval or feedback.")
                continue

            # Resume graph from checkpoint
            result = app.invoke(
                Command(resume=human_input),
                config=config
            )

        # Final result
        print("\n" + "=" * 55)

        print("FINAL LINKEDIN POST")

        print("=" * 55)

        print(result["draft"])

        print("\n" + "=" * 55)

        print(f"Total attempts: {result['attempt']}")

        print(f"Approved: {result['is_approved']}")

        if not result["is_approved"]:

            print("\nWARNING: Post was not approved.")

            print(
                "Final feedback: ",
                result["review_feedback"]
            )

        print("\n" + "=" * 55)

    except KeyboardInterrupt:

        print("\nApplication interrupted by user.")

    except Exception as e:

        print(f"\nApplication error: {e}")


# ============================================================
# 15. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
