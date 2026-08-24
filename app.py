import streamlit as st
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

st.set_page_config(
    page_title="AI Meeting Notes Analyzer",
    page_icon="🤖",
    layout="wide"
)

# Cloud-ready Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0
)


class MeetingState(TypedDict):
    transcript: str
    topics: str
    summary: str
    action_items: str
    priority: str
    final_report: str


def content_to_text(content) -> str:
    """
    Convert Gemini response content into a normal string.
    Gemini may return either a string or a list of content blocks.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                text = item.get("text", "")
                if text:
                    parts.append(str(text))

            else:
                parts.append(str(item))

        return "\n".join(parts).strip()

    return str(content)


def extract_topics(state: MeetingState):
    response = llm.invoke(f"""
You are a meeting analysis assistant.

Read the meeting transcript below and identify the main discussion topics.

Return only a numbered list of the key topics.
Keep the topics short and clear.

Meeting Transcript:
{state["transcript"]}
""")

    return {
        "topics": content_to_text(response.content)
    }


def generate_summary(state: MeetingState):
    response = llm.invoke(f"""
You are a meeting analysis assistant.

Read the meeting transcript below and write a concise summary
of the meeting in 3 to 5 sentences.

Focus on:
- Main discussion
- Important decisions
- Overall outcome

Meeting Transcript:
{state["transcript"]}
""")

    return {
        "summary": content_to_text(response.content)
    }


def extract_action_items(state: MeetingState):
    response = llm.invoke(f"""
You are an action-item extraction assistant.

Read the meeting transcript below.

IMPORTANT:
Any person saying "I will..." followed by a task is an ACTION ITEM.

Any task with a deadline such as:
- this week
- tomorrow
- before Friday
- by Friday

is also an ACTION ITEM.

Extract every action item and its owner.

Return ONLY this format:

1. Task: [task]
   Owner: [person]

2. Task: [task]
   Owner: [person]

If there are no action items, return exactly:

No action items identified in this meeting.

DO NOT explain your answer.

Meeting Transcript:
{state["transcript"]}
""")

    return {
        "action_items": content_to_text(response.content)
    }


def classify_priority(state: MeetingState):
    combined_text = (
        state["transcript"] + " " + state["action_items"]
    ).lower()

    urgency_keywords = [
        "urgent",
        "asap",
        "by tomorrow",
        "this week",
        "before friday",
        "by friday",
        "immediately",
        "immediate"
    ]

    priority = (
        "High Priority"
        if any(k in combined_text for k in urgency_keywords)
        else "Low Priority"
    )

    return {
        "priority": priority
    }


def check_action_items(state: MeetingState):
    action_items = content_to_text(
        state["action_items"]
    ).strip()

    if (
        not action_items
        or "no action items" in action_items.lower()
    ):
        return "no_actions"

    return "has_actions"


def generate_final_report(state: MeetingState):
    topics = content_to_text(state["topics"])
    summary = content_to_text(state["summary"])
    action_items = content_to_text(state["action_items"])
    priority = content_to_text(state["priority"])

    if (
        not action_items.strip()
        or "no action items" in action_items.lower()
    ):
        priority = "No action items identified in this meeting."
        task_owners = "No task owners identified."

    else:
        owners = [
            line.strip()
            for line in action_items.splitlines()
            if "Owner:" in line
        ]

        task_owners = (
            "\n".join(owners)
            if owners
            else "No task owners identified."
        )

    report = f"""
MEETING ANALYSIS REPORT

Meeting Summary:
{summary}

Key Topics:
{topics}

Action Items:
{action_items}

Task Owners:
{task_owners}

Priority Level:
{priority}
"""

    return {
        "final_report": report
    }


# -----------------------------
# Build LangGraph workflow
# -----------------------------

workflow = StateGraph(MeetingState)

workflow.add_node(
    "extract_topics",
    extract_topics
)

workflow.add_node(
    "generate_summary",
    generate_summary
)

workflow.add_node(
    "extract_action_items",
    extract_action_items
)

workflow.add_node(
    "classify_priority",
    classify_priority
)

workflow.add_node(
    "generate_final_report",
    generate_final_report
)

workflow.add_edge(
    START,
    "extract_topics"
)

workflow.add_edge(
    "extract_topics",
    "generate_summary"
)

workflow.add_edge(
    "generate_summary",
    "extract_action_items"
)

workflow.add_conditional_edges(
    "extract_action_items",
    check_action_items,
    {
        "has_actions": "classify_priority",
        "no_actions": "generate_final_report"
    }
)

workflow.add_edge(
    "classify_priority",
    "generate_final_report"
)

workflow.add_edge(
    "generate_final_report",
    END
)

app = workflow.compile()


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("🤖 AI Meeting Notes Analyzer")

st.write(
    "Convert your meeting transcript into structured "
    "meeting insights using AI."
)

st.divider()

st.subheader("📝 Meeting Transcript")

transcript = st.text_area(
    "Paste your meeting transcript below:",
    height=250,
    placeholder=(
        "Example:\n"
        "John: We need to improve the website performance.\n"
        "Sarah: Yes, page load time is too slow."
    )
)

analyze_button = st.button(
    "🚀 Analyze Meeting",
    type="primary"
)


if analyze_button:

    if not transcript.strip():

        st.warning(
            "⚠️ Please enter a meeting transcript first."
        )

    else:

        with st.spinner(
            "🤖 AI is analyzing the meeting..."
        ):

            try:

                result = app.invoke(
                    {
                        "transcript": transcript,
                        "topics": "",
                        "summary": "",
                        "action_items": "",
                        "priority": "",
                        "final_report": ""
                    }
                )

                st.success(
                    "✅ Meeting analysis completed!"
                )

                st.divider()

                st.subheader(
                    "📋 Meeting Analysis Report"
                )

                # -------------------------
                # Meeting Summary
                # -------------------------

                st.markdown(
                    "### 📝 Meeting Summary"
                )

                st.write(
                    content_to_text(
                        result["summary"]
                    )
                )

                # -------------------------
                # Key Topics
                # -------------------------

                st.markdown(
                    "### 🎯 Key Topics"
                )

                st.markdown(
                    content_to_text(
                        result["topics"]
                    )
                )

                # -------------------------
                # Action Items
                # -------------------------

                st.markdown(
                    "### ✅ Action Items"
                )

                action_items = content_to_text(
                    result["action_items"]
                )

                st.markdown(action_items)

                # -------------------------
                # Task Owners
                # -------------------------

                st.markdown(
                    "### 👤 Task Owners"
                )

                owners = [
                    line.strip()
                    for line in action_items.splitlines()
                    if "Owner:" in line
                ]

                if owners:

                    for owner in owners:
                        st.write(
                            "• " + owner
                        )

                else:

                    st.write(
                        "No task owners identified."
                    )

                # -------------------------
                # Priority Level
                # -------------------------

                st.markdown(
                    "### 🚨 Priority Level"
                )

                if (
                    not action_items.strip()
                    or "no action items"
                    in action_items.lower()
                ):

                    st.info(
                        "ℹ️ No action items identified "
                        "in this meeting."
                    )

                elif result["priority"] == "High Priority":

                    st.error(
                        "🔴 HIGH PRIORITY"
                    )

                else:

                    st.success(
                        "🟢 LOW PRIORITY"
                    )

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )


st.divider()

st.caption(
    "Project 8 - AI Meeting Notes Analyzer | "
    "Built with LangGraph, Gemini and Streamlit"
)
