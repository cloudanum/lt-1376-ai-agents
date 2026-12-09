"""
==============================================================================
Lab 2: Add Memory to an Agent
==============================================================================
Course: Designing and Deploying AI Agents
Module: 3 - Agent Architectures & Memory Systems

This lab implements a memory-augmented cognitive loop agent featuring:
    - Working Memory: ConversationBufferMemory (session-scoped)
    - Long-Term Memory: ChromaDB vector database (persistent)
    - Semantic Retrieval: OpenAI embeddings + similarity search
    - Memory Integration: Retrieve → Reason → Store pattern

Technologies: LangChain, LangSmith, OpenAI GPT-4o-mini, ChromaDB, OpenAI Embeddings

Author: Learning Tree International
Version: 1.0
==============================================================================
"""

# =============================================================================
# SECTION 1: ENVIRONMENT SETUP AND IMPORTS
# =============================================================================

import os
import json
import hashlib
from datetime import datetime
from typing import Annotated, Dict, List, Any, Optional

# ChromaDB for persistent vector storage
import chromadb
from chromadb.config import Settings

# NumExpr for safe math evaluation
import numexpr

# LangChain Core Components
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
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
# LangSmith Configuration for Observability
# -----------------------------------------------------------------------------
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "memory-augmented-agent-lab2"

# =============================================================================
# SECTION 2: CHROMADB INITIALIZATION (Long-Term Memory)
# =============================================================================

CHROMA_PERSIST_DIR = "./chroma_db_lab2"
COLLECTION_NAME = "user_memories"

chroma_client = chromadb.Client(Settings(
    persist_directory=CHROMA_PERSIST_DIR,
    anonymized_telemetry=False
))

try:
    memory_collection = chroma_client.get_collection(name=COLLECTION_NAME)
    print(f"✅ Loaded existing memory collection: {COLLECTION_NAME}")
    print(f"   Contains {memory_collection.count()} memories")
except:
    memory_collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "User memories for personalization"}
    )
    print(f"✅ Created new memory collection: {COLLECTION_NAME}")

# =============================================================================
# SECTION 3: EMBEDDING MODEL INITIALIZATION
# =============================================================================

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

# =============================================================================
# SECTION 4: MEMORY STORAGE FUNCTIONS
# =============================================================================

def generate_memory_id(content: str) -> str:
    """Generate a unique ID for a memory based on content hash."""
    return hashlib.md5(content.encode()).hexdigest()[:16]


def store_memory(
    content: str,
    memory_type: str = "fact",
    importance: float = 0.5,
    source: str = "conversation"
) -> Dict[str, Any]:
    """
    Store a memory in the vector database with metadata.
    
    Args:
        content: The text content of the memory.
        memory_type: Category - "preference", "fact", "episodic", "feedback".
        importance: Score from 0.0-1.0.
        source: Where it came from - "user_stated", "auto_extracted".
        
    Returns:
        Dictionary containing the stored memory details.
    """
    memory_id = generate_memory_id(content + str(datetime.now().timestamp()))
    embedding = embeddings_model.embed_query(content)
    
    metadata = {
        "memory_type": memory_type,
        "importance": importance,
        "source": source,
        "timestamp": datetime.now().isoformat(),
        "content": content
    }
    
    memory_collection.add(
        ids=[memory_id],
        embeddings=[embedding],
        metadatas=[metadata],
        documents=[content]
    )
    
    return {"id": memory_id, "content": content, "metadata": metadata}


def retrieve_memories(
    query: str,
    n_results: int = 5,
    memory_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Retrieve relevant memories using semantic similarity search.
    
    Args:
        query: The text to search for related memories.
        n_results: Maximum number of memories to return.
        memory_type: Optional filter for specific memory types.
        
    Returns:
        List of memories sorted by relevance.
    """
    query_embedding = embeddings_model.embed_query(query)
    
    where_filter = None
    if memory_type:
        where_filter = {"memory_type": memory_type}
    
    try:
        results = memory_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
    except Exception as e:
        print(f"⚠️ Memory retrieval error: {e}")
        return []
    
    memories = []
    if results and results['documents'] and results['documents'][0]:
        for i, doc in enumerate(results['documents'][0]):
            similarity = 1 - results['distances'][0][i] if results['distances'] else 0
            memories.append({
                "content": doc,
                "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                "similarity": max(0, min(1, similarity))
            })
    
    return memories


def get_all_memories() -> List[Dict[str, Any]]:
    """Retrieve all stored memories for display/debugging."""
    try:
        results = memory_collection.get(include=["documents", "metadatas"])
        memories = []
        if results and results['documents']:
            for i, doc in enumerate(results['documents']):
                memories.append({
                    "content": doc,
                    "metadata": results['metadatas'][i] if results['metadatas'] else {}
                })
        return memories
    except:
        return []


def clear_all_memories() -> None:
    """Clear all memories from the vector database."""
    global memory_collection
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    except:
        pass
    
    memory_collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "User memories for personalization"}
    )
    print("🗑️ All memories cleared.")


def format_memories_for_prompt(memories: List[Dict[str, Any]]) -> str:
    """Format retrieved memories for inclusion in the system prompt."""
    if not memories:
        return "No relevant memories found."
    
    formatted = []
    for i, mem in enumerate(memories, 1):
        mem_type = mem.get('metadata', {}).get('memory_type', 'unknown')
        content = mem.get('content', '')
        similarity = mem.get('similarity', 0)
        formatted.append(f"{i}. [{mem_type}] {content} (relevance: {similarity:.2f})")
    
    return "\n".join(formatted)


# =============================================================================
# SECTION 5: TOOL DEFINITIONS
# =============================================================================

@tool
def search_web(query: Annotated[str, "The search query to look up on the web"]) -> str:
    """Search the web using DuckDuckGo and return formatted results."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No search results found."
        formatted_results = []
        for i, result in enumerate(results, 1):
            formatted_results.append(
                f"Result {i}:\nTitle: {result.get('title', 'N/A')}\n"
                f"Snippet: {result.get('body', 'N/A')}\n"
                f"URL: {result.get('href', 'N/A')}"
            )
        return "\n\n".join(formatted_results)
    except Exception as e:
        return f"Search failed: {str(e)}"


@tool
def calculate(expression: Annotated[str, "A mathematical expression to evaluate"]) -> str:
    """Safely evaluate a mathematical expression."""
    try:
        allowed_chars = "0123456789+-*/.() "
        cleaned = "".join(c for c in expression if c in allowed_chars)
        result = numexpr.evaluate(cleaned).item()
        return f"The result of {expression} is: {result}"
    except Exception as e:
        return f"Calculation failed: {str(e)}"


@tool
def remember_preference(
    preference: Annotated[str, "A user preference to remember, e.g., 'User prefers Python over JavaScript'"]
) -> str:
    """Store a user preference in long-term memory."""
    result = store_memory(preference, memory_type="preference", importance=0.8, source="user_stated")
    return f"I've remembered your preference: {preference}"


@tool
def remember_fact(
    fact: Annotated[str, "A fact about the user to remember, e.g., 'User works at Acme Corp'"]
) -> str:
    """Store a fact about the user in long-term memory."""
    result = store_memory(fact, memory_type="fact", importance=0.7, source="user_stated")
    return f"I've noted: {fact}"


@tool
def recall_memories(
    topic: Annotated[str, "The topic to search memories for"]
) -> str:
    """Explicitly search long-term memory for a topic."""
    memories = retrieve_memories(topic, n_results=5)
    if not memories:
        return f"I don't have any memories related to '{topic}'."
    formatted = format_memories_for_prompt(memories)
    return f"Here's what I remember about '{topic}':\n{formatted}"


tools = [search_web, calculate, remember_preference, remember_fact, recall_memories]

# =============================================================================
# SECTION 6: SYSTEM PROMPT TEMPLATE
# =============================================================================

SYSTEM_PROMPT_TEMPLATE = """You are a helpful AI assistant with persistent memory capabilities.

## Your Memory System
You have access to a long-term memory system that stores information across conversations.
Before each response, relevant memories are automatically retrieved and shown below.

## Retrieved Memories
{retrieved_memories}

## Your Cognitive Process
1. PERCEIVE: Receive user input + retrieved memories
2. INTERPRET: Understand intent considering past context
3. REASON: Decide actions, incorporating what you remember about the user
4. ACT: Execute using tools or respond directly
5. LEARN: Store new important information for future reference

## Available Tools
- search_web: Search the internet for current information
- calculate: Evaluate mathematical expressions
- remember_preference: Store a user preference for future reference
- remember_fact: Store a fact about the user
- recall_memories: Explicitly search your memory for a topic

## Memory-Aware Guidelines
- Proactively apply remembered preferences without asking again
- Reference past interactions naturally: "As you mentioned before..." or "Since you prefer..."
- When the user shares preferences or facts, use remember_preference or remember_fact
- If memories conflict with new information, trust the newer information and update
- Be concise but personalized in responses

## Important
- You can see retrieved memories above - use them to personalize your response
- If no relevant memories exist, respond helpfully without referencing memory
- Always be helpful first, memory-aware second"""

# =============================================================================
# SECTION 7: LLM AND WORKING MEMORY INITIALIZATION
# =============================================================================

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

working_memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="output"
)

# =============================================================================
# SECTION 8: MEMORY-AUGMENTED AGENT CONSTRUCTION
# =============================================================================

def create_memory_augmented_agent(retrieved_memories_str: str) -> AgentExecutor:
    """
    Create an agent with retrieved memories injected into the prompt.
    
    Args:
        retrieved_memories_str: Formatted string of retrieved memories.
        
    Returns:
        Configured AgentExecutor ready to process queries.
    """
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        retrieved_memories=retrieved_memories_str
    )
    
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=system_prompt),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=working_memory,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
        return_intermediate_steps=True
    )
    
    return agent_executor


# =============================================================================
# SECTION 9: AUTOMATIC MEMORY EXTRACTION
# =============================================================================

def extract_and_store_memories(user_input: str, assistant_response: str) -> List[Dict]:
    """
    Automatically extract and store important information from a conversation turn.
    
    Args:
        user_input: What the user said.
        assistant_response: How the assistant responded.
        
    Returns:
        List of stored memory dictionaries.
    """
    extraction_prompt = f"""Analyze this conversation turn and extract any important information worth remembering.

User said: {user_input}
Assistant responded: {assistant_response}

Extract ONLY if the user explicitly shared:
1. Preferences (likes, dislikes, preferred styles, tools, languages)
2. Facts (name, job, company, location, projects)
3. Important context (goals, constraints, deadlines)

Return a JSON array of memories to store. Each memory should have:
- "content": The information to remember (phrase it as a fact about the user)
- "type": "preference" or "fact" or "episodic"
- "importance": 0.0-1.0 (how important to remember)

If nothing worth remembering, return an empty array: []

Return ONLY valid JSON, no explanation."""

    try:
        response = llm.invoke([HumanMessage(content=extraction_prompt)])
        memories_json = response.content.strip()
        
        if memories_json.startswith("```"):
            memories_json = memories_json.split("```")[1]
            if memories_json.startswith("json"):
                memories_json = memories_json[4:]
        
        memories = json.loads(memories_json)
        
        stored = []
        for mem in memories:
            if mem.get('content'):
                result = store_memory(
                    content=mem['content'],
                    memory_type=mem.get('type', 'fact'),
                    importance=mem.get('importance', 0.5),
                    source="auto_extracted"
                )
                stored.append(result)
        
        return stored
    
    except Exception as e:
        return []


# =============================================================================
# SECTION 10: MEMORY-AUGMENTED COGNITIVE LOOP
# =============================================================================

def perceive_with_memory(user_input: str) -> Dict[str, Any]:
    """
    PERCEIVE Phase: Gather input and retrieve relevant memories.
    
    Args:
        user_input: The user's query.
        
    Returns:
        Perception data including retrieved memories.
    """
    chat_history = working_memory.load_memory_variables({}).get("chat_history", [])
    retrieved = retrieve_memories(user_input, n_results=5)
    
    return {
        "raw_input": user_input,
        "working_memory_size": len(chat_history),
        "retrieved_memories": retrieved,
        "retrieved_count": len(retrieved)
    }


def run_memory_augmented_loop(user_input: str) -> Dict[str, Any]:
    """
    Execute the memory-augmented cognitive loop.
    
    PERCEIVE → RETRIEVE → REASON → ACT → STORE
    
    Args:
        user_input: The user's question or command.
        
    Returns:
        Result dictionary with output and memory statistics.
    """
    # PHASE 1: PERCEIVE
    print(f"\n{'='*60}")
    print(f"🔵 [PERCEIVE] Input: '{user_input}'")
    
    perception = perceive_with_memory(user_input)
    print(f"🔵 [PERCEIVE] Working memory: {perception['working_memory_size']} messages")
    
    # PHASE 2: RETRIEVE
    print(f"\n🔍 [RETRIEVE] Searching long-term memory...")
    print(f"🔍 [RETRIEVE] Found {perception['retrieved_count']} relevant memories")
    
    if perception['retrieved_memories']:
        for i, mem in enumerate(perception['retrieved_memories'], 1):
            mem_type = mem['metadata'].get('memory_type', 'unknown')
            content_preview = mem['content'][:50] + "..." if len(mem['content']) > 50 else mem['content']
            print(f"   Memory {i}: [{mem_type}] {content_preview} (similarity: {mem['similarity']:.2f})")
    
    memories_str = format_memories_for_prompt(perception['retrieved_memories'])
    
    # PHASE 3: REASON
    print(f"\n🟡 [REASON] Processing with memory-augmented LLM...")
    agent_executor = create_memory_augmented_agent(memories_str)
    result = agent_executor.invoke({"input": user_input})
    
    # PHASE 4: ACT
    print(f"\n🟢 [ACT] Execution complete")
    if result.get("intermediate_steps"):
        for step in result["intermediate_steps"]:
            action, observation = step
            print(f"   🔧 Tool used: {action.tool}")
            print(f"   📥 Tool input: {action.tool_input}")
    else:
        print("   💬 Direct response (no tools needed)")
    
    # PHASE 5: STORE (LEARN)
    print(f"\n🟣 [STORE] Extracting memories from interaction...")
    new_memories = extract_and_store_memories(user_input, result["output"])
    
    if new_memories:
        print(f"🟣 [STORE] Stored {len(new_memories)} new memories:")
        for mem in new_memories:
            content_preview = mem['content'][:50] + "..." if len(mem['content']) > 50 else mem['content']
            print(f"   - {content_preview}")
    else:
        print("🟣 [STORE] No new memories extracted")
    
    total_memories = len(get_all_memories())
    print(f"🟣 [STORE] Total memories in long-term storage: {total_memories}")
    print(f"{'='*60}")
    
    return {
        "input": user_input,
        "output": result["output"],
        "tools_used": [step[0].tool for step in result.get("intermediate_steps", [])],
        "memories_retrieved": perception['retrieved_count'],
        "memories_stored": len(new_memories),
        "total_memories": total_memories
    }


# =============================================================================
# SECTION 11: SESSION MANAGEMENT
# =============================================================================

def simulate_session_restart() -> None:
    """
    Simulate a session restart to demonstrate memory persistence.
    
    Clears working memory while preserving long-term memory.
    """
    global working_memory
    
    print("\n" + "="*60)
    print("🔄 SIMULATING SESSION RESTART")
    print("   - Clearing working memory (conversation history)")
    print("   - Long-term memory (ChromaDB) persists")
    print("="*60)
    
    working_memory.clear()
    
    print("✅ Working memory cleared. Long-term memories preserved.")
    print(f"📊 Long-term memory contains {len(get_all_memories())} memories\n")


# =============================================================================
# SECTION 12: INTERACTIVE AND DEMO MODES
# =============================================================================

def run_conversation() -> None:
    """
    Run an interactive conversation with the memory-augmented agent.
    
    Supports commands:
        - 'quit': Exit
        - 'clear': Clear working memory only
        - 'clear all': Clear all memories
        - 'memories': Display all stored memories
        - 'restart': Simulate session restart
    """
    print("\n" + "="*60)
    print("🧠 MEMORY-AUGMENTED AGENT - Lab 2")
    print("="*60)
    print("\nThis agent has persistent memory across sessions!")
    print("\nCommands:")
    print("  'quit'      - Exit")
    print("  'clear'     - Clear working memory (keeps long-term)")
    print("  'clear all' - Clear ALL memories")
    print("  'memories'  - Show all stored memories")
    print("  'restart'   - Simulate session restart")
    print("="*60)
    
    while True:
        user_input = input("\n👤 You: ").strip()
        
        if user_input.lower() == 'quit':
            print("👋 Goodbye! Your memories are saved for next time.")
            break
        
        if user_input.lower() == 'clear':
            working_memory.clear()
            print("🗑️ Working memory cleared. Long-term memories preserved.")
            continue
        
        if user_input.lower() == 'clear all':
            working_memory.clear()
            clear_all_memories()
            print("🗑️ All memories cleared.")
            continue
        
        if user_input.lower() == 'memories':
            all_mems = get_all_memories()
            print(f"\n📚 All Stored Memories ({len(all_mems)} total):")
            if all_mems:
                for i, mem in enumerate(all_mems, 1):
                    mem_type = mem['metadata'].get('memory_type', '?')
                    print(f"  {i}. [{mem_type}] {mem['content']}")
            else:
                print("  No memories stored yet.")
            continue
        
        if user_input.lower() == 'restart':
            simulate_session_restart()
            continue
        
        if not user_input:
            continue
        
        result = run_memory_augmented_loop(user_input)
        print(f"\n🤖 Assistant: {result['output']}")


def run_demo() -> None:
    """
    Run an automated demonstration of memory persistence.
    
    This demo:
    1. Teaches the agent about a user (stores memories)
    2. Simulates a session restart (clears working memory)
    3. Tests that the agent remembers the user (retrieves memories)
    """
    print("\n" + "="*60)
    print("🧠 MEMORY-AUGMENTED AGENT - Automated Demo")
    print("="*60)
    print("\nThis demo shows how memory persists across sessions.\n")
    
    # Start fresh
    clear_all_memories()
    working_memory.clear()
    
    # Phase 1: Teach the agent
    print("\n📍 PHASE 1: Teaching the Agent About the User")
    print("-"*60)
    
    demo_inputs_phase1 = [
        "Hi! My name is Alex and I'm a data scientist at TechCorp.",
        "I prefer Python over R for data analysis.",
        "I'm currently working on a machine learning project for customer churn prediction.",
    ]
    
    for inp in demo_inputs_phase1:
        print(f"\n👤 User: {inp}")
        result = run_memory_augmented_loop(inp)
        print(f"🤖 Assistant: {result['output']}")
    
    # Phase 2: Session restart
    print("\n" + "="*60)
    print("📍 PHASE 2: Simulating Session Restart")
    simulate_session_restart()
    
    # Phase 3: Test memory persistence
    print("\n📍 PHASE 3: Testing Memory Persistence")
    print("-"*60)
    
    demo_inputs_phase2 = [
        "What do you remember about me?",
        "Can you suggest some Python libraries for my project?",
        "What's my name and where do I work?",
    ]
    
    for inp in demo_inputs_phase2:
        print(f"\n👤 User: {inp}")
        result = run_memory_augmented_loop(inp)
        print(f"🤖 Assistant: {result['output']}")
    
    # Summary
    print("\n" + "="*60)
    print("✅ Demo Complete!")
    print(f"📊 Total memories stored: {len(get_all_memories())}")
    print("="*60)


# =============================================================================
# SECTION 13: MAIN ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys
    
    print("\n" + "="*60)
    print("Lab 2: Add Memory to an Agent")
    print("Module 3: Agent Architectures & Memory Systems")
    print("="*60)
    
    # Check environment
    if not os.environ.get("OPENAI_API_KEY"):
        print("\n❌ ERROR: OPENAI_API_KEY not set")
        print("   Please set it before running: export OPENAI_API_KEY='your-key'")
        sys.exit(1)
    
    if not os.environ.get("LANGCHAIN_API_KEY"):
        print("\n⚠️ WARNING: LANGCHAIN_API_KEY not set - LangSmith tracing disabled")
        print("   To enable tracing: export LANGCHAIN_API_KEY='your-key'")
    
    # Run appropriate mode
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo()
    else:
        run_conversation()
