
import os
from typing import TypedDict, Annotated, Literal

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from pydantic import BaseModel, Field


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GEMINI_API_KEY or not GROQ_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY or GROQ_API_KEY in .env")


# ============================================================
# TOOLS
# ============================================================

search_tool = TavilySearch(max_results=3)

tools = [search_tool]


# ============================================================
# LLM CONFIGURATION
# ============================================================

# WRITER MODEL - GEMINI

writer_llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=GEMINI_API_KEY,
    temperature=0.7
)

writer_llm_with_tools = writer_llm.bind_tools(tools)


# REVIEWER MODEL - GROQ

review_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=GROQ_API_KEY,
    temperature=0.2
)


# ============================================================
# STRUCTURED REVIEW OUTPUT
# ============================================================

class ReviewResult(BaseModel):

    verdict: Literal["APPROVED", "REJECTED"] = Field(
        description="Whether the LinkedIn post is ready to publish"
    )

    feedback: str = Field(
        description="Explanation of the review and improvements needed"
    )


structured_reviewer = review_llm.with_structured_output(
    ReviewResult
)


# ============================================================
# LANGGRAPH STATE
# ============================================================

class State(TypedDict):

    topic: str

    messages: Annotated[list, add_messages]

    draft: str

    review_feedback: str

    is_approved: bool

    attempt: int


# ============================================================
# WRITER PROMPT
# ============================================================

WRITER_PROMPT = """
You are an expert LinkedIn content writer.

Your job is to write engaging, professional LinkedIn posts
about the given topic.

If the topic requires up-to-date information, statistics,
or current trends, use the web search tool to gather
fresh context before writing.

If you have already received feedback on a previous draft,
carefully address every point in the new draft.

RULES FOR LINKEDIN POSTS:

1. Strong hook in the first line.
2. One clear and valuable takeaway.
3. Easy to skim using short paragraphs.
4. Around 150-200 words.
5. Ends with an engaging question or call-to-action.
6. Professional but human tone.
7. Do not use hashtags.
8. Do not invent statistics or facts.
9. Return only the LinkedIn post, without explanations.
"""


# ============================================================
# REVIEWER PROMPT
# ============================================================

REVIEWER_PROMPT = """
You are a strict LinkedIn content reviewer.

Your job is to evaluate whether a LinkedIn post is
ready to publish.

Evaluate using these criteria:

1. Strong hook in the first line.
2. One clear and valuable takeaway.
3. Easy to skim using short paragraphs.
4. Roughly 150-200 words.
5. Ends with an engaging question or CTA.
6. Professional but human tone.
7. No hashtags.
8. No unsupported statistics or misleading claims.

APPROVAL RULES:

Approve only if the post genuinely meets all criteria.

Reject if even one criterion is clearly missing.

If rejected, provide specific and actionable feedback.
"""


# ============================================================
# NODE 1: WRITER
# ============================================================

def writer_node(state: State) -> dict:
    """Generates or rewrites the LinkedIn post and handles tool responses."""

    messages = state.get("messages", [])

    # Check whether we are returning from tool execution
    continuing_after_tool = (
        len(messages) > 0 and messages[-1].type == "tool"
    )

    # Increment attempts only when starting a new draft
    attempt = state.get("attempt", 0)

    if not continuing_after_tool:
        attempt += 1

    print("\n" + "=" * 55)
    print(f"WRITER AGENT - ATTEMPT {attempt}")
    print("=" * 55)

    new_messages = []

    # Create a new prompt only for a new writing attempt
    if not continuing_after_tool:

        topic = state["topic"]
        previous_feedback = state.get("review_feedback", "")

        if attempt == 1:
            user_message = (
                f"Write a professional LinkedIn post about: {topic}\n\n"
                "If current information is required, search the web first."
            )

        else:
            user_message = (
                f"Your previous LinkedIn post about '{topic}' was rejected.\n\n"
                f"REVIEWER FEEDBACK:\n{previous_feedback}\n\n"
                "Write a completely improved version addressing every "
                "issue mentioned in the feedback. "
                "Do not repeat the previous mistakes."
            )

        new_messages.append(HumanMessage(content=user_message))

    # IMPORTANT: Pass previous messages, including tool calls and results
    conversation = [
        SystemMessage(content=WRITER_PROMPT),
        *messages,
        *new_messages
    ]

    response = writer_llm_with_tools.invoke(conversation)

    # Store only newly generated messages
    new_messages.append(response)

    if response.tool_calls:
        print("\nWriter requested a tool call.")

    return {
        "messages": new_messages,
        "attempt": attempt
    }

# ============================================================
# NODE 2: TOOL EXECUTION
# ============================================================

tool_node = ToolNode(tools)


# ============================================================
# NODE 3: EXTRACT FINAL DRAFT
# ============================================================

def extract_draft_node(state: State) -> dict:

    """Extracts the final generated post from the AI response."""

    last_message = state["messages"][-1]

    draft = last_message.content

    # Handle models returning content blocks
    if isinstance(draft, list):

        draft = "\n".join(
            block["text"]
            for block in draft
            if isinstance(block, dict) and "text" in block
        )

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
# NODE 4: REVIEWER
# ============================================================

def reviewer_node(state: State) -> dict:

    """Reviews the generated LinkedIn post."""

    draft = state["draft"]

    print("\n" + "=" * 55)
    print("REVIEWER AGENT IS WORKING...")
    print("=" * 55)

    prompt = (
        "Review the following LinkedIn post.\n\n"
        f"POST:\n{draft}\n\n"
        "Evaluate it using the review criteria."
    )

    response = structured_reviewer.invoke([
        ("system", REVIEWER_PROMPT),
        ("human", prompt)
    ])

    is_approved = response.verdict == "APPROVED"

    feedback = response.feedback

    print(f"\nVERDICT: {response.verdict}")

    print(f"\nFEEDBACK: {feedback}")

    return {
        "review_feedback": feedback,
        "is_approved": is_approved
    }


# ============================================================
# CONDITIONAL ROUTING 1: TOOL CALLING
# ============================================================

def should_use_tool(state: State) -> str:

    """Checks whether the writer wants to call a tool."""

    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        print("\nWriter requested a tool call.")
        return "tools"

    print("\nWriter completed the draft.")
    return "extract_draft"


# ============================================================
# CONDITIONAL ROUTING 2: REVIEW LOOP
# ============================================================

def should_stop_looping(state: State):

    """Decides whether to finish or send feedback to writer."""

    if state["is_approved"]:

        print("\nPost has been approved!")

        return END

    if state["attempt"] >= 3:

        print("\nMaximum attempts reached.")

        return END

    print("\nSending reviewer feedback back to writer...")

    return "writer"


# ============================================================
# BUILD LANGGRAPH
# ============================================================

graph = StateGraph(State)


# Register nodes

graph.add_node("writer", writer_node)

graph.add_node("tools", tool_node)

graph.add_node("extract_draft", extract_draft_node)

graph.add_node("reviewer", reviewer_node)


# Define edges

graph.add_edge(START, "writer")


# Writer -> Tools OR Extract Draft

graph.add_conditional_edges(
    "writer",
    should_use_tool,
    {
        "tools": "tools",
        "extract_draft": "extract_draft"
    }
)


# Tools -> Writer

graph.add_edge("tools", "writer")


# Extract Draft -> Reviewer

graph.add_edge("extract_draft", "reviewer")


# Reviewer -> Writer OR END

graph.add_conditional_edges(
    "reviewer",
    should_stop_looping,
    {
        "writer": "writer",
        END: END
    }
)


# Compile graph

app = graph.compile()


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    print("\n" + "=" * 55)

    print("WELCOME TO LINKEDIN POST GENERATOR")

    print("=" * 55)

    print("\nThis application uses:")
    print("1. Gemini - LinkedIn content generation")
    print("2. Tavily - Web search")
    print("3. Groq - Content reviewing")
    print("4. LangGraph - Workflow orchestration")

    print("\n" + "=" * 55)

    topic = input(
        "\nWhat topic do you want a LinkedIn post about?\n> "
    ).strip()

    if not topic:

        print("\nNo topic provided. Exiting.")

        return

    print("\nStarting generation...\n")

    initial_state = {

        "topic": topic,

        "messages": [],

        "draft": "",

        "review_feedback": "",

        "is_approved": False,

        "attempt": 0
    }

    try:

        final_state = app.invoke(initial_state)

        print("\n" + "=" * 55)

        print("FINAL LINKEDIN POST")

        print("=" * 55)

        print(final_state["draft"])

        print("\n" + "=" * 55)

        print(f"Total attempts: {final_state['attempt']}")

        print(f"Approved: {final_state['is_approved']}")

        if not final_state["is_approved"]:

            print("\nWARNING: This post was not approved.")

            print(
                f"Final reviewer feedback: "
                f"{final_state['review_feedback']}"
            )

        print("\n" + "=" * 55)

    except Exception as e:

        print(f"\nApplication error: {e}")


if __name__ == "__main__":

    main()
