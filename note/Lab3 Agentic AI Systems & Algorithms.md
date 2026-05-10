

# **Lab Assignment 3: Agentic AI Systems & Algorithms**
**Course:** AI Framework Development, Post-Graduate, SEI, BJTU  
**Topic:** Agentic AI Architectures and Reasoning Algorithms  
**Difficulty:** ⭐⭐⭐⭐ (High)  
**Estimated Time:** 2–3 Hours (Execution & Testing)  
**Environment:** Local PC/Laptop (CPU or GPU)  

---

## **1. Learning Objectives**
By completing this lab, students will:
1.  **Distinguish Training vs. Inference:** Understand how Agentic AI shifts compute from training time (Lab 2) to inference time (Lab 3).
2.  **Implement Agent Loops:** Build the core "Perceive → Plan → Act → Observe → Reflect" cycle.
3.  **Choose a Specialization:**
    *   **Track A (Architecture):** Design a modular agent system with tool use and memory.
    *   **Track B (Algorithm):** Implement a SOTA reasoning algorithm (e.g., Reflexion, ToT) within an agent.
4.  **Validate Agency:** Prove the agent can solve multi-step tasks that a standard LLM cannot.
5.  **Document AI Collaboration:** Record the iterative process of prompting, debugging, and verifying AI-generated agent code.

---

## **2. Prerequisites & Hardware Guidelines**
*   **Hardware:** This lab is **hardware-agnostic**.
    *   **CPU Users:** Use small models (`SmolLM-135M`, `Qwen2.5-0.5B`) and limit agent steps to 3–5 cycles.
    *   **GPU Users:** You may use larger models (`Phi-3`, `Llama-3-8B`) and more complex multi-step tasks.
*   **Time Limit:** **3 Hours Max.** Agent loops can run indefinitely. You **must** implement a `max_steps` constraint (e.g., 5 steps) to prevent infinite loops and timeout.
*   **Software:** Python 3.9+, `transformers`, `langchain` (optional, but custom implementation preferred), `duckduckgo-search` (or mock tools).
*   **Base Model:** Use the **fine-tuned model from Lab 2** (if available) or the same base model (`SmolLM`/`Phi`) to ensure consistency.

---

## **3. Task Tracks (Choose One)**

### **Track A: Agentic Architecture (The "Body")**
*Focus: System Design, Tool Use, Memory, Multi-Step Orchestration.*

1.  **Goal:** Build a functional Agent that can use at least **2 external tools** to solve a task.
2.  **Required Components:**
    *   **Tool Interface:** Implement two tools (e.g., `Calculator`, `WebSearch` (mock), or `FileReader`).
    *   **Memory:** Implement a short-term memory buffer (store past observations).
    *   **Loop:** Implement the `While not solved:` loop that calls the LLM, parses the action, executes the tool, and feeds back the observation.
3.  **Validation:**
    *   Task: Solve a multi-step problem (e.g., "What is the population of [City] multiplied by 2?").
    *   Success Criteria: The agent must correctly call the search tool, extract the number, call the calculator, and output the final answer.
4.  **Vibe Coding Focus:** Use AI to generate the tool parsing logic (regex/JSON extraction), which is often error-prone.

### **Track B: Agentic Algorithm (The "Brain")**
*Focus: SOTA Reasoning Strategies, Self-Correction, Planning.*

1.  **Goal:** Implement a specific reasoning algorithm that enhances the agent's decision-making.
2.  **Algorithm Options (Choose One):**
    *   **Reflexion:** The agent attempts a task, critiques its own failure, and retries with the critique in context.
    *   **Tree of Thoughts (ToT):** The agent generates 3 possible next steps, evaluates them, and selects the best one before proceeding.
    *   **ReAct (Reason + Act):** Strictly enforce the `Thought → Action → Observation` pattern with few-shot prompting.
3.  **Required Components:**
    *   **Critique/Evaluation Module:** A function or prompt that scores the agent's current trajectory.
    *   **Backtracking/Selection:** Logic to discard bad paths or incorporate feedback.
4.  **Validation:**
    *   Task: Solve a logic puzzle or hard math problem (e.g., GSM8K sample).
    *   Success Criteria: Show a log where the agent **failed initially**, **critiqued itself**, and **succeeded on the second attempt** (for Reflexion) OR selected the correct branch (for ToT).
5.  **Vibe Coding Focus:** Use AI to design the "Critique" prompt, which requires nuanced understanding of failure modes.

---

## **4. "Vibe Coding" & Verification Requirements**
*This is a critical part of the grade. Agent code is complex; AI assistance is expected but must be verified.*

### **A. AI Collaboration Log (Required)**
You must include a section in your report titled **"AI Collaboration Diary"**. For your chosen track, document:
1.  **The Prompt:** What exactly did you ask the AI? (e.g., *"Generate a Python class for a ReAct agent loop"*).
2.  **The Hallucination Check:** Did the AI suggest a library or function that doesn't exist? How did you catch it?
3.  **The Debugging:** Agent loops often get stuck. Document one instance where the agent looped infinitely or parsed tools wrongly, and how you prompted the AI to fix it.
4.  **The Verification:** How did you ensure the agent wasn't just guessing? (e.g., "I checked the tool call logs to confirm it actually searched").

### **B. Execution & Validation Report**
1.  **Trace Log:** Include the **full text transcript** of one successful agent run (Thoughts, Actions, Observations, Final Answer).
2.  **Step Count:** Report how many steps it took. Did it hit your `max_steps` limit?
3.  **Failure Analysis:** Include one example where the agent **failed**. Why did it fail? (Bad tool output? Hallucination? Logic error?).

---

## **5. Grading Rubric**

| Component                | Weight | Criteria                                                     |
| :----------------------- | :----- | :----------------------------------------------------------- |
| **Agent Implementation** | 40%    | Code runs, tools work, loop terminates correctly (no infinite loops). |
| **Track Specifics**      | 20%    | **Track A:** 2+ tools working. **Track B:** Algorithm logic (Reflexion/ToT) clearly visible in logs. |
| **AI Collaboration Log** | 25%    | Detailed prompts, evidence of catching AI errors, and manual verification. |
| **Report Quality**       | 15%    | Clear trace logs, failure analysis, and reflection on Agency vs. Standard Chat. |
| **Penalty**              | -N/A   | Infinite loops without timeout handling results in automatic failure for the implementation part. |

---

## **6. Technical Constraints & Tips**
1.  **Timeout Handling:** You **must** implement a `max_steps` (e.g., 5) and a `timeout` (e.g., 60 seconds) for your agent. Infinite loops are the #1 failure mode in Agent labs.
2.  **Tool Safety:** If implementing code execution (Python interpreter), ensure it runs in a safe environment (or mock it). Do not run arbitrary code without sandboxing.
3.  **Parsing:** LLMs are bad at structured output. Use **JSON Mode** (if supported) or robust Regex to parse tool calls. Expect the AI-generated parser to fail initially.
4.  **Model Context:** Agents consume context quickly. Keep your system prompts concise.
5.  **Vibe Coding Strategy:** Ask the AI to write unit tests for your tools first. It's easier to debug tools than the agent loop.

---

## **7. Deliverables**
Submit a single ZIP file containing:
1.  **`src/`**: All Python scripts (`.py` or `.ipynb`).
2.  **`report.pdf`**: 
    *   Architecture diagram (Track A) OR Algorithm flowchart (Track B).
    *   **Full Agent Trace Log** (one success, one failure).
    *   **AI Collaboration Diary** (Prompts & Debugging logs).
    *   Reflection: "Is this agent actually reasoning, or just pattern matching?"
3.  **`requirements.txt`**: List of dependencies.

---

## **8. Example "AI Collaboration Diary" Entry (Track B)**
*(Students should follow this format)*

> **Component:** Reflexion Critique Prompt  
> **Prompt Used:** *"Write a prompt that critiques an agent's failed math reasoning. Tell it to identify the calculation error."*  
> **Issue:** The AI generated a critique that was too vague ("You did bad"). The agent didn't learn.  
> **Debugging:** I tested the critique on a known error. I asked the AI: *"Make the critique specific to numerical steps. Ask it to re-calculate the specific line."*  
> **Verification:** I ran the agent on a GSM8K problem. The log showed it identified "Step 3 multiplication was wrong" specifically.  
> **Learning:** I learned that generic feedback doesn't help agents; specific error localization is required for Reflexion to work.

---

