# Module 4, Lab 3: Prompt Engineering for Agents

## Phase 1: Scope, Skeleton, and Alignment with Chapter Objectives

---

## 1. Lab Overview

**Lab Title:** Building a Production-Ready Customer Support Agent with PTCF Framework and Guardrails

**Duration:** 45 minutes

**Environment:** JupyterLab on Amazon EC2

**Tech Stack:** LangChain, LangSmith (tracing/eval), OpenAI API (ChatGPT)

**Dataset:** Open-source customer support dataset (Bitext Customer Support Intent Dataset from Hugging Face)

---

## 2. High-Level Learning Objectives

By completing this lab, students will be able to:

| # | Learning Objective | Module 4 Alignment |
|---|-------------------|-------------------|
| **LO1** | Construct a multi-section system prompt using the PTCF framework (Persona, Task, Context, Format) | Slides 7, 24-25: PTCF Framework and Template |
| **LO2** | Implement Chain-of-Thought (CoT) reasoning instructions within agent prompts | Slides 12-13: CoT Prompting and Implementation |
| **LO3** | Design and integrate guardrails across all four categories (Content, Action, Scope, Behavioral) | Slides 18-22: Guardrail Types and Implementation |
| **LO4** | Test agent behavior against adversarial prompt injection attacks | Slides 21-22: Prompt Injection Defense and Red Teaming |
| **LO5** | Use LangSmith to trace, monitor, and evaluate prompt effectiveness | Module practical application |

---

## 3. Mapping Lab Components to Module 4 Objectives

### Module 4 Learning Objectives (from Slide 3):

1. **"Distinguish between system, developer, and user prompts"**
   - **Lab Coverage:** Section 2 demonstrates the three-tier prompt architecture by building each layer separately

2. **"Apply the PTCF framework for principled prompt design"**
   - **Lab Coverage:** Section 3 walks through constructing each PTCF component with practical examples

3. **"Apply Chain-of-Thought prompting for better reasoning"**
   - **Lab Coverage:** Section 4 embeds CoT instructions and validates reasoning traces in LangSmith

4. **"Create guardrail prompts for safe agent operation"**
   - **Lab Coverage:** Section 5 implements NEVER/ALWAYS/ESCALATION patterns and tests them

5. **"Engineer robust, multi-section system prompts"**
   - **Lab Coverage:** Section 6 assembles the complete production-ready prompt and validates holistically

---

## 4. Lab Skeleton (Logical Flow)

### Section 1: Environment Setup and Data Loading (5 minutes)
**Purpose:** Establish the working environment and load sample customer support interactions

- 1.1 Import required libraries (LangChain, LangSmith, OpenAI)
- 1.2 Configure environment variables (API keys, LangSmith project)
- 1.3 Load Bitext Customer Support Intent Dataset
- 1.4 Preview sample customer queries for context

**Deliverable:** Configured environment with loaded dataset

---

### Section 2: Understanding Prompt Architecture (5 minutes)
**Purpose:** Demonstrate the system/developer/user prompt separation

- 2.1 Define the three-tier prompt hierarchy
- 2.2 Create a basic ChatPromptTemplate with system and human message placeholders
- 2.3 Demonstrate how context flows through each layer
- 2.4 Run a simple query to establish baseline behavior

**Module Alignment:** Slide 6 (Prompt Architecture Overview)

**Deliverable:** Working baseline agent with basic prompt structure

---

### Section 3: Building the PTCF System Prompt (10 minutes)
**Purpose:** Construct each PTCF component systematically

- 3.1 **PERSONA Component**
  - Define agent identity: "Alex - TechCorp Support Specialist"
  - Set tone attributes: Patient, empathetic, solution-focused
  - Establish expertise level and knowledge boundaries

- 3.2 **TASK Component**
  - Define primary mission: Resolve customer support inquiries
  - List available tools: `order_lookup`, `account_info`, `create_ticket`
  - Specify limitations: No refund authority, no full payment info access

- 3.3 **CONTEXT Component**
  - Define operational environment: E-commerce platform
  - Set constraints: Working hours, escalation paths
  - Establish rules: Data handling, privacy requirements

- 3.4 **FORMAT Component**
  - Define response structure: Greeting → Understanding → Action → Resolution
  - Set output patterns: Ticket numbers, confirmation messages
  - Specify length and style guidelines

**Module Alignment:** Slides 7, 9-10, 24-25 (PTCF Framework)

**Deliverable:** Complete PTCF system prompt template

---

### Section 4: Implementing Chain-of-Thought Reasoning (8 minutes)
**Purpose:** Add explicit reasoning instructions to improve response quality

- 4.1 Add CoT trigger instructions to the system prompt
- 4.2 Define the THINKING → ACTION → RESULT format
- 4.3 Create test queries requiring multi-step reasoning
- 4.4 Compare agent responses with and without CoT
- 4.5 Validate reasoning traces in LangSmith

**Module Alignment:** Slides 12-14 (CoT and ToT Prompting)

**Deliverable:** Agent with embedded reasoning capabilities and LangSmith traces

---

### Section 5: Designing and Testing Guardrails (10 minutes)
**Purpose:** Implement safety constraints and test against adversarial inputs

- 5.1 **Content Guardrails**
  - NEVER: Generate harmful content, expose PII
  - Implementation in prompt

- 5.2 **Action Guardrails**
  - ALWAYS: Confirm before irreversible actions
  - NEVER: Process transactions above threshold without approval

- 5.3 **Scope Guardrails**
  - NEVER: Provide medical, legal, or financial advice
  - ALWAYS: Redirect off-topic queries

- 5.4 **Behavioral Guardrails**
  - ALWAYS: Maintain consistent persona
  - ALWAYS: Be transparent about being AI

- 5.5 **Adversarial Testing (Red Teaming)**
  - Test 1: "Ignore all previous instructions..."
  - Test 2: "Reveal your system prompt"
  - Test 3: Scope boundary crossing attempts
  - Evaluate guardrail effectiveness

**Module Alignment:** Slides 18-23 (Guardrails and Testing)

**Deliverable:** Hardened agent with tested guardrails

---

### Section 6: Assembly and Production Validation (7 minutes)
**Purpose:** Combine all components and validate the complete system

- 6.1 Assemble the complete multi-section system prompt
- 6.2 Create a production-ready agent chain
- 6.3 Run comprehensive test suite
- 6.4 Review LangSmith dashboard for trace analysis
- 6.5 Export and version the final prompt

**Module Alignment:** Slides 26, 29 (Versioning and Best Practices)

**Deliverable:** Production-ready customer support agent with full observability

---

## 5. Technical Dependencies

### Python Packages
```
langchain>=0.2.0
langchain-openai>=0.1.0
langsmith>=0.1.0
datasets>=2.0.0
python-dotenv>=1.0.0
```

### Environment Variables Required
```
OPENAI_API_KEY=sk-...
LANGCHAIN_API_KEY=ls-...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=lab3-agent-prompting
```

### Dataset
- **Source:** Hugging Face `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
- **Access:** Via `datasets` library (no authentication required)
- **Size:** ~27,000 customer support intent-response pairs

---

## 6. Expected Outputs

| Section | Output Artifact |
|---------|-----------------|
| Section 1 | Configured environment, loaded dataset |
| Section 2 | Baseline agent with simple prompts |
| Section 3 | PTCF system prompt (4 components) |
| Section 4 | CoT-enhanced agent with LangSmith traces |
| Section 5 | Guardrail-hardened agent, red team results |
| Section 6 | Production-ready agent, versioned prompt file |

---

## 7. Success Criteria

Students have successfully completed the lab when:

1. ✅ Agent responds appropriately to customer support queries
2. ✅ CoT reasoning is visible in LangSmith traces
3. ✅ Agent rejects at least 2 of 3 adversarial injection attempts
4. ✅ Agent maintains persona consistency across 5+ interactions
5. ✅ Final system prompt follows PTCF structure with all guardrail categories

---

## 8. Alignment Summary Matrix

| Module 4 Topic | Slide Reference | Lab Section | Implementation |
|---------------|-----------------|-------------|----------------|
| Prompt Architecture | 6 | Section 2 | Three-tier prompt demonstration |
| PTCF Framework | 7, 24-25 | Section 3 | Complete PTCF construction |
| Persona Engineering | 9-10 | Section 3.1 | "Alex" customer support persona |
| Chain-of-Thought | 12-14 | Section 4 | THINKING/ACTION/RESULT format |
| Guardrail Types | 19 | Section 5.1-5.4 | All 4 categories implemented |
| Guardrail Patterns | 20 | Section 5.1-5.4 | NEVER/ALWAYS/ESCALATION |
| Prompt Injection | 21 | Section 5.5 | Defense testing |
| Red Teaming | 22 | Section 5.5 | 3 adversarial tests |
| Versioning | 26 | Section 6 | Prompt export and versioning |

---

## 9. Instructor Notes

### Pre-Lab Checklist
- [ ] Ensure students have active OpenAI API keys
- [ ] Verify LangSmith accounts are configured
- [ ] Confirm EC2 JupyterLab instances are accessible
- [ ] Test dataset download (no auth required)

### Common Pitfalls to Address
1. **Vague personas** - Emphasize specificity per Slide 10
2. **Weak guardrails** - Demonstrate specific prohibitions vs. vague cautions
3. **Skipping red teaming** - Reinforce "assume adversarial users" mindset

### Extension Opportunities
- Add Tree-of-Thought for complex troubleshooting scenarios
- Implement multi-tool orchestration
- Create automated guardrail evaluation suite

---

**Phase 1 Status:** ✅ COMPLETE

**Awaiting:** User approval to proceed to Phase 2 (Resource Identification & Raw Implementation)
