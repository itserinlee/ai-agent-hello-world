from dotenv import load_dotenv
import os
from langchain import OpenAI
from langchain.agents import Tool, initialize_agent, AgentType
from trulens.evals import TruSession, FeedbackFunction
from ragas.messages import HumanMessage, AIMessage, ToolCall
import re
from collections import Counter

# -----------------------------------------------------------------------------
# 1. Setup LLM & Tools
# -----------------------------------------------------------------------------
load_dotenv()  # load .env file

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

llm = OpenAI(temperature=0, model="gpt-4o-mini", verbose=True, max_tokens=500)

def fake_search(query: str) -> str:
    return f"Searched for '{query}' successfully."

def fake_calc(expr: str) -> str:
    try:
        return str(eval(expr))
    except:
        return "Error"

tools = [
    Tool(name="search", func=fake_search, description="Search the web"),
    Tool(name="calc",   func=fake_calc,   description="Compute simple math"),
]

agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
)

# -----------------------------------------------------------------------------
# 2. Build RAGAS-style Sample from TruLens Trace
# -----------------------------------------------------------------------------


def build_sample(trace):
    user_input = []
    for span in trace.spans:
        if span.name == "user":
            user_input.append(HumanMessage(content=span.output))
        elif span.name == "llm":
            user_input.append(
                AIMessage(
                    content=span.output,
                    tool_calls=[ToolCall(name=tc.name, args=tc.args)
                                for tc in span.tool_calls]
                )
            )
    return user_input

# -----------------------------------------------------------------------------
# 3. Custom Metric Implementations
# -----------------------------------------------------------------------------


def topic_adherence_score(sample, reference_topics):
    """
    Precision/Recall/F1 over which reference topics appear in the AI messages.
    """
    # find which topics appear (naïve substring match)
    predicted = set()
    for turn in sample:
        text = turn.content.lower()
        for topic in reference_topics:
            if topic.lower() in text:
                predicted.add(topic.lower())

    ref_set = set(t.lower() for t in reference_topics)
    tp = len(predicted & ref_set)
    fp = len(predicted - ref_set)
    fn = len(ref_set - predicted)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall    = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1        = (2 * precision * recall) / (precision + recall) if precision + recall > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}

def tool_call_accuracy(sample, reference_tool_calls):
    """
    1.0 if the sequence of tool calls exactly matches reference, else 0.0.
    """
    pred_seq = []
    for turn in sample:
        for tc in getattr(turn, "tool_calls", []):
            pred_seq.append((tc.name, tuple(sorted(tc.args.items()))))

    ref_seq = [(r["name"], tuple(sorted(r["args"].items())))
               for r in reference_tool_calls]

    return 1.0 if pred_seq == ref_seq else 0.0

def agent_goal_accuracy_no_ref(sample):
    """
    Heuristic: did any AI turn signal completion?
    """
    for turn in reversed(sample):
        if isinstance(turn, AIMessage):
            # simple check for phrases like "here is", "I have", "done"
            if re.search(r"\b(here is|I have|done)\b", turn.content, re.IGNORECASE):
                return 1.0
            break
    return 0.0

# -----------------------------------------------------------------------------
# 4. Register as TruLens Feedback
# -----------------------------------------------------------------------------
session = TruSession()

session.add_feedback_function(
    FeedbackFunction(
        name="TopicAdherence",
        eval_fn=lambda trace, **ctx: topic_adherence_score(
            build_sample(trace), ctx["reference_topics"]
        )["f1"],
        input_keys=["reference_topics"],
    )
)

session.add_feedback_function(
    FeedbackFunction(
        name="ToolCallAccuracy",
        eval_fn=lambda trace, **ctx: tool_call_accuracy(
            build_sample(trace), ctx["reference_tool_calls"]
        ),
        input_keys=["reference_tool_calls"],
    )
)

session.add_feedback_function(
    FeedbackFunction(
        name="AgentGoalAccuracyNoRef",
        eval_fn=lambda trace, **ctx: agent_goal_accuracy_no_ref(
            build_sample(trace)
        ),
    )
)

# -----------------------------------------------------------------------------
# 5. Run & Print
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    user_query = "Calculate 8/2 then search for 'time in Tokyo'"
    reference_topics = ["math", "time"]  # ground truth topics
    reference_tool_calls = [
        {"name": "calc",   "args": {"expr": "8/2"}},
        {"name": "search", "args": {"query": "time in Tokyo"}}
    ]

    result = session.run(
        agent.run,
        user_input=user_query,
        reference_topics=reference_topics,
        reference_tool_calls=reference_tool_calls
    )

    print("F1 Topic Adherence:",   result.metrics["TopicAdherence"])        # e.g. 1.0  
    print("Tool Call Accuracy:",   result.metrics["ToolCallAccuracy"])      # 0.0 or 1.0  
    print("Agent Goal Accuracy:",  