"""
==============================================================================
Lab 1: Build a Minimal Cognitive Loop Agent
==============================================================================
Course: Designing and Deploying AI Agents
Module: 2 - The Cognitive Loop & Agent Development Lifecycle

This lab implements the five phases of the Cognitive Loop:
    PERCEIVE → INTERPRET → REASON → ACT → LEARN

Technologies: LangChain, LangSmith, OpenAI GPT-4o-mini, DuckDuckGo Search

Author: Learning Tree International
Version: 1.0
==============================================================================
"""

# =============================================================================
# SECTION 1: ENVIRONMENT SETUP AND IMPORTS
# =============================================================================

import os
import numexpr
from typing import Annotated, Dict, List, Any

# LangChain Core Components
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.tools import tool

# LangChain Agent Components
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory

# External Search Tool
from ddgs import DDGS

# Load the OpenAI API key from the shared key file
from pathlib import Path
os.environ["OPENAI_API_KEY"] = Path("/home/student/keys/Key.txt").read_text().strip()

# Load environment variables (provides LANGCHAIN_API_KEY for LangSmith tracing)
from dotenv import load_dotenv
load_dotenv()

# -----------------------------------------------------------------------------
# LangSmith Configuration for Observability (MONITOR Phase)
# -----------------------------------------------------------------------------
# These environment variables enable tracing in LangSmith, allowing you to
# observe every step of the cognitive loop in the LangSmith dashboard.
# 
# IMPORTANT: Ensure LANGCHAIN_API_KEY is set in your environment before running.
# -----------------------------------------------------------------------------

os.environ["LANGCHAIN_TRACING_V2"] = "true"  # Enable LangSmith tracing
os.environ["LANGCHAIN_PROJECT"] = "cognitive-loop-lab1"  # Project name in LangSmith

# =============================================================================
# SECTION 2: TOOL DEFINITIONS (ACT Phase Components)
# =============================================================================
# Tools are the mechanisms through which the agent ACTS upon the environment.
# Each tool is decorated with @tool to register it with LangChain's tool system.
# =============================================================================

@tool
def search_web(query: Annotated[str, "The search query to look up on the web"]) -> str:
    """
    Search the web using DuckDuckGo and return formatted results.
    
    This tool implements the ACT phase for information retrieval tasks.
    DuckDuckGo is used because it requires no API key and provides reliable results.
    
    Args:
        query: The search query string to look up on the web.
        
    Returns:
        A formatted string containing the top 3 search results,
        including title, snippet, and URL for each result.
        
    Raises:
        Returns error message string if search fails (does not raise exception
        to allow agent to handle gracefully).
        
    Example:
        >>> search_web("latest AI news 2024")
        "Result 1:\nTitle: AI Breakthroughs...\nSnippet: ..."
    """
    try:
        # Initialize DuckDuckGo Search context manager
        with DDGS() as ddgs:
            # Perform text search, limiting to top 3 results for conciseness
            results = list(ddgs.text(query, max_results=3))
        
        # Handle empty results gracefully
        if not results:
            return "No search results found."
        
        # Format results for clear presentation to the LLM
        formatted_results = []
        for i, result in enumerate(results, 1):
            formatted_results.append(
                f"Result {i}:\n"
                f"Title: {result.get('title', 'N/A')}\n"
                f"Snippet: {result.get('body', 'N/A')}\n"
                f"URL: {result.get('href', 'N/A')}"
            )
        
        return "\n\n".join(formatted_results)
    
    except Exception as e:
        # Return error as string to allow agent to handle gracefully
        return f"Search failed: {str(e)}"


@tool
def calculate(expression: Annotated[str, "A mathematical expression to evaluate, e.g., '2 + 2 * 3'"]) -> str:
    """
    Safely evaluate a mathematical expression and return the result.
    
    This tool implements the ACT phase for computational tasks.
    Uses numexpr for safe evaluation (prevents code injection attacks
    that could occur with Python's eval()).
    
    Args:
        expression: A mathematical expression string containing numbers
                   and operators (+, -, *, /, ^, parentheses).
                   
    Returns:
        A formatted string containing the original expression and its result.
        
    Security Note:
        The expression is sanitized to only allow mathematical characters,
        preventing potential code injection attacks.
        
    Example:
        >>> calculate("15 * 0.15 + 85.50")
        "The result of 15 * 0.15 + 85.50 is: 87.75"
    """
    try:
        # SECURITY: Sanitize input to only allow mathematical characters
        # This prevents code injection attacks
        allowed_chars = "0123456789+-*/.() "
        cleaned = "".join(c for c in expression if c in allowed_chars)
        
        # Use numexpr for safe mathematical evaluation
        # .item() converts numpy scalar to Python native type
        result = numexpr.evaluate(cleaned).item()
        
        return f"The result of {expression} is: {result}"
    
    except Exception as e:
        # Provide helpful error message for invalid expressions
        return f"Calculation failed: {str(e)}. Please provide a valid mathematical expression."


# Register all tools in a list for the agent
tools = [search_web, calculate]

# =============================================================================
# SECTION 3: SYSTEM PROMPT (INTERPRET + REASON Phase Configuration)
# =============================================================================
# The system prompt instructs the LLM how to interpret user input and
# reason about which actions to take. This is the "brain" configuration.
# =============================================================================

SYSTEM_PROMPT = """You are a helpful AI assistant operating on the Cognitive Loop framework.

Your cognitive process follows these phases:
1. PERCEIVE: You receive and understand the user's input along with conversation history
2. INTERPRET: You extract the intent and key entities from the input
3. REASON: You think step-by-step about how to best respond, deciding if you need to use tools
4. ACT: You execute your decision by either using tools or responding directly
5. LEARN: The conversation is stored in memory for future context

Available Tools:
- search_web: Search the internet for current information. Use for questions about 
  current events, news, weather, or any factual information that may have changed recently.
- calculate: Evaluate mathematical expressions. Use for any calculations, percentages,
  unit conversions, or numerical computations.

Guidelines:
- Always think through which tool (if any) would help answer the question
- For factual questions about current events, news, or real-time data, use search_web
- For mathematical calculations, use calculate
- For general knowledge or conversational responses, respond directly without tools
- Be concise but thorough in your responses
- Reference previous conversation when relevant to show continuity
- If a tool fails, explain what happened and try an alternative approach"""

# =============================================================================
# SECTION 4: PROMPT TEMPLATE CONSTRUCTION
# =============================================================================
# The prompt template structures how information flows to the LLM:
# 1. System message (instructions)
# 2. Chat history (memory - LEARN phase output)
# 3. Current user input (PERCEIVE phase input)
# 4. Agent scratchpad (intermediate reasoning steps)
# =============================================================================

prompt = ChatPromptTemplate.from_messages([
    # System instructions define agent behavior
    SystemMessage(content=SYSTEM_PROMPT),
    
    # Chat history placeholder - populated from memory (LEARN phase)
    # This enables the agent to reference previous conversations
    MessagesPlaceholder(variable_name="chat_history"),
    
    # Current user input (PERCEIVE phase)
    ("human", "{input}"),
    
    # Agent scratchpad for intermediate reasoning steps (REASON phase)
    # This is where the agent's chain-of-thought and tool calls are tracked
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# =============================================================================
# SECTION 5: LLM INITIALIZATION
# =============================================================================
# The LLM is the core reasoning engine that powers INTERPRET and REASON phases.
# =============================================================================

llm = ChatOpenAI(
    model="gpt-4o-mini",  # Cost-effective model with strong reasoning
    temperature=0,         # Deterministic outputs for reproducibility
    # Note: OPENAI_API_KEY must be set in environment
)

# =============================================================================
# SECTION 6: MEMORY SYSTEM (LEARN Phase)
# =============================================================================
# ConversationBufferMemory stores the full conversation history,
# enabling the agent to learn from and reference previous interactions.
# =============================================================================

memory = ConversationBufferMemory(
    memory_key="chat_history",  # Key used in prompt template
    return_messages=True,        # Return as Message objects (not string)
    output_key="output"          # Which output key to store
)

# =============================================================================
# SECTION 7: AGENT CONSTRUCTION
# =============================================================================
# The agent combines the LLM, tools, and prompt into a reasoning system.
# AgentExecutor manages the cognitive loop execution.
# =============================================================================

# Create the tool-calling agent
# This agent can decide when and how to use the registered tools
agent = create_tool_calling_agent(llm, tools, prompt)

# Create the executor that runs the agent
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    verbose=True,              # Print reasoning steps (helpful for learning)
    handle_parsing_errors=True, # Gracefully handle malformed LLM outputs
    max_iterations=5,          # Prevent infinite loops
    return_intermediate_steps=True  # Include tool calls in output
)

# =============================================================================
# SECTION 8: COGNITIVE LOOP FUNCTIONS
# =============================================================================
# These functions explicitly implement and visualize each phase of the
# Cognitive Loop as described in Module 2.
# =============================================================================

def perceive(user_input: str, memory: ConversationBufferMemory) -> Dict[str, Any]:
    """
    PERCEIVE Phase: Gather information from the environment.
    
    This function captures the user's input and retrieves relevant context
    from the memory system, preparing all necessary information for
    subsequent processing phases.
    
    Args:
        user_input: The raw text input from the user.
        memory: The conversation memory containing chat history.
        
    Returns:
        A dictionary containing:
            - raw_input: The original user input
            - context_messages: Number of messages in memory
            - has_history: Boolean indicating if prior context exists
            
    Module Reference:
        Slide 7 - "Gather information from the environment"
    """
    # Load existing conversation history from memory
    chat_history = memory.load_memory_variables({}).get("chat_history", [])
    
    return {
        "raw_input": user_input,
        "context_messages": len(chat_history),
        "has_history": len(chat_history) > 0
    }


def run_cognitive_loop(user_input: str) -> Dict[str, Any]:
    """
    Execute the complete Cognitive Loop for a single user interaction.
    
    This function orchestrates all five phases of the Cognitive Loop:
    PERCEIVE → INTERPRET → REASON → ACT → LEARN
    
    The INTERPRET and REASON phases are combined within the LLM call,
    as the model simultaneously understands the input and decides on actions.
    
    Args:
        user_input: The user's question or command.
        
    Returns:
        A dictionary containing:
            - input: The original user input
            - output: The agent's response
            - tools_used: List of tools invoked during ACT phase
            - memory_size: Current number of messages in memory
            
    Module Reference:
        Slide 17 - "Minimal Cognitive Loop in Python"
    """
    # -------------------------------------------------------------------------
    # PHASE 1: PERCEIVE
    # Gather context from memory and capture user input
    # -------------------------------------------------------------------------
    perception = perceive(user_input, memory)
    
    print(f"\n{'='*60}")
    print(f"🔵 [PERCEIVE] Input received: '{user_input}'")
    print(f"🔵 [PERCEIVE] Context messages in memory: {perception['context_messages']}")
    
    # -------------------------------------------------------------------------
    # PHASES 2 & 3: INTERPRET + REASON
    # The LLM processes the input, extracts intent, and decides on actions
    # These phases happen together within the agent's reasoning process
    # -------------------------------------------------------------------------
    print(f"\n🟡 [INTERPRET + REASON] Processing with LLM...")
    
    # Invoke the agent executor - this runs the full reasoning cycle
    result = agent_executor.invoke({"input": user_input})
    
    # -------------------------------------------------------------------------
    # PHASE 4: ACT
    # Tool calls have been executed; report what actions were taken
    # -------------------------------------------------------------------------
    print(f"\n🟢 [ACT] Execution complete")
    
    if result.get("intermediate_steps"):
        for step in result["intermediate_steps"]:
            action, observation = step
            print(f"   🔧 Tool used: {action.tool}")
            print(f"   📥 Tool input: {action.tool_input}")
    else:
        print("   💬 Direct response (no tools needed)")
    
    # -------------------------------------------------------------------------
    # PHASE 5: LEARN
    # Conversation is automatically stored in memory by AgentExecutor
    # Here we verify and report on the learning
    # -------------------------------------------------------------------------
    print(f"\n🟣 [LEARN] Conversation stored in memory")
    updated_history = memory.load_memory_variables({}).get("chat_history", [])
    print(f"🟣 [LEARN] Total messages in memory: {len(updated_history)}")
    
    print(f"\n{'='*60}")
    
    return {
        "input": user_input,
        "output": result["output"],
        "tools_used": [step[0].tool for step in result.get("intermediate_steps", [])],
        "memory_size": len(updated_history)
    }


def run_conversation() -> None:
    """
    Run an interactive conversation loop with the Cognitive Loop Agent.
    
    This function provides a command-line interface for interacting with
    the agent. It supports:
        - Continuous conversation with memory persistence
        - 'quit' command to exit
        - 'clear' command to reset memory
        
    Usage:
        Simply run this function and type your questions at the prompt.
    """
    print("\n" + "="*60)
    print("🧠 COGNITIVE LOOP AGENT - Lab 1")
    print("="*60)
    print("\nThis agent demonstrates the 5 phases of the Cognitive Loop:")
    print("  PERCEIVE → INTERPRET → REASON → ACT → LEARN")
    print("\nCommands:")
    print("  Type any question to interact with the agent")
    print("  Type 'quit' to exit")
    print("  Type 'clear' to reset conversation memory")
    print("="*60)
    
    while True:
        # Get user input
        user_input = input("\n👤 You: ").strip()
        
        # Handle special commands
        if user_input.lower() == 'quit':
            print("\n👋 Goodbye! Check your LangSmith traces at smith.langchain.com")
            break
        
        if user_input.lower() == 'clear':
            memory.clear()
            print("🗑️  Memory cleared. Starting fresh conversation.")
            continue
        
        if not user_input:
            print("⚠️  Please enter a message.")
            continue
        
        # Run the cognitive loop and display response
        result = run_cognitive_loop(user_input)
        print(f"\n🤖 Assistant: {result['output']}")


def run_demo() -> None:
    """
    Run an automated demonstration of the Cognitive Loop Agent.
    
    This function executes a predefined set of queries that showcase
    all aspects of the Cognitive Loop:
        - Web search tool usage
        - Calculator tool usage
        - Memory recall (referencing previous conversation)
        - Direct responses without tools
        
    Use this for testing or to demonstrate the agent's capabilities.
    """
    print("\n" + "="*60)
    print("🧠 COGNITIVE LOOP AGENT - Automated Demo")
    print("="*60)
    print("\nThis demo will run through 5 test queries to showcase")
    print("all phases of the Cognitive Loop.\n")
    
    # Demonstration queries covering all tool types and memory
    demo_queries = [
        # Query 1: Tests search_web tool
        ("Web Search", "What is the current population of Tokyo?"),
        
        # Query 2: Tests calculate tool with real-world scenario
        ("Calculator", "Calculate 18% tip on a $67.50 dinner bill"),
        
        # Query 3: Tests memory recall (LEARN phase verification)
        ("Memory Recall", "What two topics did I just ask you about?"),
        
        # Query 4: Tests search_web with different query type
        ("News Search", "Search for the latest news about artificial intelligence"),
        
        # Query 5: Tests calculate with complex expression
        ("Complex Math", "What's 2**10 + 500 / 4?"),
    ]
    
    for test_name, query in demo_queries:
        print(f"\n{'*'*60}")
        print(f"🧪 TEST: {test_name}")
        print(f"📝 Query: {query}")
        print('*'*60)
        
        result = run_cognitive_loop(query)
        
        print(f"\n🤖 Response: {result['output']}")
        print(f"🔧 Tools used: {result['tools_used']}")
        print(f"💾 Memory size: {result['memory_size']} messages")
    
    print("\n" + "="*60)
    print("✅ Demo complete!")
    print("📊 View your traces at: https://smith.langchain.com")
    print(f"📁 Project: {os.environ.get('LANGCHAIN_PROJECT')}")
    print("="*60)


# =============================================================================
# SECTION 9: MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys
    
    print("\n" + "="*60)
    print("Lab 1: Build a Minimal Cognitive Loop Agent")
    print("Module 2: The Cognitive Loop & Agent Development Lifecycle")
    print("="*60)
    
    # Check for required environment variables
    if not os.environ.get("OPENAI_API_KEY"):
        print("\n❌ ERROR: OPENAI_API_KEY environment variable not set")
        print("   Please set it before running: export OPENAI_API_KEY='your-key'")
        sys.exit(1)
    
    if not os.environ.get("LANGCHAIN_API_KEY"):
        print("\n⚠️  WARNING: LANGCHAIN_API_KEY not set - LangSmith tracing disabled")
        print("   To enable tracing: export LANGCHAIN_API_KEY='your-key'")
    
    # Check for demo mode flag
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo()
    else:
        run_conversation()
