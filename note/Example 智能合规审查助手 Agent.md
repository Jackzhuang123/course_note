[TOC]



# Example: 智能合规审查助手 Agent



本示例是设计一个 **“智能合规审查助手”** 。该 Agent 需要审查用户上传的合同条款，结合外部法规知识库（如 GDPR、CCPA、中国个保法），通过 ReAct 模式进行推理和检索，并具备 Reflexion 能力——即从每次审查的错误或遗漏中学习，在后续步骤中自我纠正、补充建议。



## 1. 用例：智能合规审查助手 (Smart Compliance Reviewer)

**场景**：法务人员提交一份合同条款（例如“数据处理附录”），要求 Agent 判断其是否符合 GDPR（欧盟通用数据保护条例）。Agent 需要：

- 理解条款内容；
- 从外部知识库检索相关法律条文、官方指南或处罚案例；
- 推理出不合规点及风险等级；
- 若第一轮审查有遗漏或被用户指正，Agent 通过自我反思（Reflexion）重新生成更准确的审查结果。

**为什么适合**：

- 需要外部知识（法规文本、判例）；
- 典型的 ReAct 循环（思考 → 检索 → 回答）；
- 允许反馈和反思，符合 Reflexion 范式（基于错误或缺失信息，改进下一步行动）。

## 2. 需求与功能

| 需求                                | 功能对应                                 |
| ----------------------------------- | ---------------------------------------- |
| 接收用户输入（合同条款）            | 输入解析器                               |
| 解读条款中的潜在风险                | LLM 推理模块（ReAct 的 `Thought`）       |
| 检索外部法规知识                    | 向量数据库 + 检索器 (ReAct 的 `Action`)  |
| 生成初步审查意见                    | LLM 生成 `Final Answer`                  |
| 用户可提供反馈（遗漏点 / 错误建议） | 记忆模块存储反馈                         |
| Agent 自我反思，生成修订版          | Reflection 节点 (LangGraph 中的反思循环) |
| 最终输出完整审查报告                | 输出格式化模块                           |

## 3. Agentic 循环、提示词与 LLM 响应（模拟）

我们使用 **LangGraph** 构建如下状态图：

```
Start → Agent (ReAct) → [If need retrieval] → Retrieve → Agent (continue)
                      ↓
                  (final answer)
                      ↓
                Reflection Gate ← User feedback (yes/no)
                      ↓
                  (reflection) → Update memory → Agent (second pass)
                      ↓
                  Final report
```

### 3.1 状态定义（State）

```json
{
  "input": "用户输入的合同条款文本",
  "scratchpad": "存放 Agent 的思考、行动、观察",
  "retrieved_docs": ["检索到的法规片段"],
  "final_answer": "初步审查结果",
  "user_feedback": "用户指出的遗漏或错误",
  "reflection": "Agent 的自我反思内容",
  "iteration": 0,
  "max_iterations": 2
}
```

### 3.2 第一轮：ReAct 循环（无反馈）

#### Step 1: Agent 收到输入

**用户输入**：
> 合同第 3.2 条：「乙方可将用户个人数据传输至任何国家的子公司，无需另行通知数据主体。」

**System Prompt (ReAct)**：
```
你是一位 GDPR 合规专家。你的任务是分析用户给出的合同条款，识别不合规点。
你可以使用以下工具：
- search_gdpr(query): 检索 GDPR 相关条款、指南或判例。

你需要严格按以下格式输出：
Thought: <你对当前情况的推理>
Action: <工具名，如果需要，否则输出 Final Answer>
Action Input: <工具的输入参数>
Observation: <系统返回的工具结果>
... (重复 Thought/Action/Observation 最多3次)
最终必须输出：
Final Answer: <你的审查结论，包括合规/不合规、理由、引用条文编号>
```

#### Step 2: LLM 第一轮响应（模拟）

```
Thought: 此条款允许数据跨境传输至任何国家的子公司，且无需通知数据主体。这很可能违反 GDPR 第五章关于跨境传输的限制，以及第 13 条关于信息提供义务的要求。我需要检索具体条文。
Action: search_gdpr
Action Input: "GDPR 跨境传输 充分性认定 白名单国家 无需通知数据主体"
```

**检索工具返回（Observation）**：
```
Observation: 
1. GDPR 第 45 条：只有在欧盟委员会做出充分性认定的国家传输数据才无需额外保障。
2. GDPR 第 46 条：若无充分性认定，需采用标准合同条款或有约束力的公司规则。
3. GDPR 第 13 条：控制者必须向数据主体提供接收者所在国等信息。
4. 目前非欧盟国家中只有日本、韩国、英国等有限国家获得充分性认定。
```

#### Step 3: Agent 继续推理

```
Thought: 合同中的“任何国家”显然包括了未获得充分性认定的国家。同时“无需通知数据主体”直接违反第13条。我已获得充分依据。
Action: Final Answer
Final Answer: 
该条款严重违反 GDPR：
1. 违反第45/46条：未经充分性认定或适当保障，不得向任意国家传输数据。
2. 违反第13条：必须告知数据主体数据接收方及其所在国。
风险等级：高。建议修改为：仅在欧盟委员会认定充分的国家或依据标准合同条款传输，且须在隐私通知中披露。
```

此时 `final_answer` 被填充，`iteration = 1`。

### 3.3 用户反馈（触发 Reflexion）

用户（法务）认为 Agent 遗漏了一个重要问题：
> 用户反馈：你还应该检查该条款是否允许“再传输”至次级处理者，以及是否违反 GDPR 第28条关于数据处理者的要求。

LangGraph 接收到反馈后，进入 **Reflection 节点**。

#### Reflection 节点 Prompt：

```
你是自我反思专家。用户指出你之前的审查不完整。请分析：
- 遗漏了哪些方面？
- 为什么遗漏了？
- 给出具体的改进计划，用于第二轮审查。

用户反馈：{user_feedback}
之前的审查结果：{final_answer}
原始合同条款：{input}

输出格式：
反思内容：<分析遗漏及其原因>
改进行动：<下一轮应执行的额外检索或检查>
```

**LLM 反思响应（模拟）**：
```
反思内容：第一轮审查聚焦于跨境传输合法性及通知义务，但忽略了合同中若存在“再传输”权限时，需遵守 GDPR 第28条对次级处理者的管控要求。该条款允许传输至子公司后，子公司可能进一步外包，而合同未限制。此属典型遗漏。

改进行动：需要检索 GDPR 第28条关于“sub-processor”的事先授权要求，以及 whether 数据传输至子公司可视为“数据处理者”的委任。同时检查原始条款中是否有“sub-contract”相关表述。
```

反思内容存入 `reflection`，`iteration` 增加为 2。

### 3.4 第二轮 Agent（带反思记忆）

Agent 再次运行，但系统提示中加入了反思记忆：

**System Prompt (第二轮)**：
```
你是 GDPR 合规专家。你之前给出过一轮审查，用户反馈你遗漏了以下几点：
{reflection}
请基于此改进建议，重新审查合同条款，并可再次调用 search_gdpr 工具。最终输出 Revised Final Answer。
```

**LLM 第二轮响应（模拟）**：
```
Thought: 用户指出我未检查“再传输”及 GDPR 第28条。我需要检索第28条的具体要求，并重新审视原始条款。
Action: search_gdpr
Action Input: "GDPR 第28条 次级处理者 事先授权 合同要求"
```

**Observation**：
```
Observation: GDPR 第28.2条：处理者未经控制者事先特别或一般书面授权，不得聘用另一个处理者（次级处理者）。若为一般授权，控制者须以书面形式列出变更程序。处理者必须与次级处理者签订相同数据保护义务的合同。
```

**LLM 最终响应**：
```
Thought: 原始条款未禁止子公司再聘用次级处理者，也未提及任何授权机制。因此除了第一轮发现的违规外，还违反第28条。
Action: Final Answer
Revised Final Answer: 
基于反思补充审查，该条款还存在以下违规：
3. 违反 GDPR 第28条：未限制或规范数据处理者（子公司）再聘用次级处理者的行为，缺失事先书面授权要求。
综上，该条款共违反三条核心规定：第45/46条、第13条、第28条。建议重写并引入 SCC 或 BCR，且增加次级处理者管控条款。
```

### 3.5 最终报告输出

LangGraph 将第二轮 `final_answer` 与 `reflection`、工具调用记录一起输出为最终报告。流程结束。

---

## 4. 核心提示词与响应总结表

| 环节         | 提示词类型           | 关键内容                     | LLM 响应行为                     |
| ------------ | -------------------- | ---------------------------- | -------------------------------- |
| ReAct 初始化 | System + 格式约束    | 说明角色、可用工具、输出格式 | 输出 Thought/Action/Action Input |
| 检索         | Action Input         | 生成查询语句                 | 调用检索工具返回 Obs             |
| 最终答案     | Final Answer         | 合规分析与建议               | 生成结论                         |
| 用户反馈     | Reflection Prompt    | 分析遗漏、原因、改进计划     | 输出反思 + 改进行动              |
| 第二轮 Agent | 原 System + 反思内容 | 追加记忆，要求改进           | 重新 ReAct，输出修订答案         |

整个循环展示了 **Reflexion**（反思错误）与 **ReAct**（推理+行动）在 **LangGraph** 状态机下的协同，且完全依赖外部知识库检索。

----



# 技术架构与实现

下面给出“智能合规审查助手”的完整技术架构设计，涵盖组件选型、实现方案和端到端开发路径。

---

## 1. 整体技术架构图

```mermaid
graph TB
    subgraph "用户层"
        User[法务用户] --> WebUI[Streamlit/Gradio Web界面]
    end

    subgraph "应用编排层"
        WebUI --> StateGraph[LangGraph StateGraph]
        StateGraph --> ReActNode[ReAct Agent Node]
        StateGraph --> ReflectionNode[Reflection Node]
        StateGraph --> RouterNode[Route Node]
    end

    subgraph "模型服务层"
        Ollama[Ollama Local Server]
        Ollama --> Qwen25[Qwen 2.5 7B / Llama 3.1 8B]
        Ollama --> EmbedModel[BAAI/bge-small-zh / nomic-embed-text]
    end

    subgraph "检索层"
        ReActNode --> ChromaDB[(ChromaDB Vector Store)]
        ChromaDB --> GDPR_Docs[GDPR法规文档]
        ChromaDB --> Cases[欧盟判例数据库]
    end

    subgraph "工具层"
        ReActNode --> SearchTool[search_gdpr Tool]
        SearchTool --> ChromaDB
        ReActNode --> Memory[In-Memory State]
    end

    subgraph "监控层"
        LangSmith[LangSmith / Langfuse]
        LangSmith --> StateGraph
    end
```


## 2. 各层组件详细说明

### 2.1 大语言模型（LLM）：本地免费方案

**选型方案**

| 场景           | 推荐模型                 | 规模    | 硬件要求   | 特点                                                  |
| -------------- | ------------------------ | ------- | ---------- | ----------------------------------------------------- |
| 主推理 LLM     | **Qwen 2.5 7B Instruct** | 7B 参数 | 8GB 显存   | 中文理解能力是目前8B模型的天花板，32K长上下文开箱即用 |
| 备选方案 1     | **Llama 3.1 8B**         | 8B 参数 | 8GB 显存   | 英文任务表现优异，国际化通用性更强                    |
| 备选方案 2     | **Gemma 3 7B**           | 7B 参数 | 8GB 显存   | Google 开源，MTEB基准表现优秀                         |
| Embedding 模型 | **BAAI/bge-small-zh**    | 384 维  | 4GB 内存   | 中文语义匹配表现优异                                  |
| Embedding 备选 | **all-MiniLM-L6-v2**     | 384 维  | 1-2GB 内存 | 轻量级，适合个人开发者快速原型                        |

**部署方案：Ollama**

Ollama 是一款开源的本地大模型运行平台，支持 macOS、Windows、Linux 三端一键安装，核心价值是让开发者无需云服务即可在本地运行超过 150 个开源大模型。截至 2026 年 4 月，Ollama 已在 GitHub 累积 165k Stars，拥有超过 40,000 个社区集成，是目前本地 LLM 部署领域使用最广泛的工具之一。

**安装与启动命令**：

```bash
# 安装 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 拉取并运行主 LLM（Qwen 2.5 7B，约 4.5GB）
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama run qwen2.5:7b-instruct-q4_K_M

# 拉取 Embedding 模型（约 500MB）
ollama pull nomic-embed-text
```

Ollama 默认提供 OpenAI 兼容的 REST API 接口 `http://localhost:11434`，LangChain 可通过 `ChatOllama` 和 `OllamaEmbeddings` 直接接入。

**硬件配置建议**：

| 模型规模   | 最低显存 | 推荐配置                       | 推理速度参考   |
| ---------- | -------- | ------------------------------ | -------------- |
| 7B–8B 参数 | 8GB 显存 | NVIDIA RTX 3080 / Apple M2 Pro | 约 40–80 tok/s |
| 嵌入模型   | 无需 GPU | 8GB RAM                        | CPU 可流畅运行 |


### 2.2 向量数据库：Chroma

考虑到数据规模（GDPR 法规文档通常只需存储几十万条切片）和开发简便性，推荐使用 **Chroma** 作为向量数据库。

**为何选择 Chroma：**

| 对比维度       | Chroma                     | Qdrant               | Milvus               |
| -------------- | -------------------------- | -------------------- | -------------------- |
| 开发语言       | Python                     | Rust                 | Go + C++             |
| 部署复杂度     | 极低（作为 Python 库嵌入） | 低（单节点部署简单） | 高（需多个组件协调） |
| 数据规模建议   | 百万级向量以内             | 十亿级可支撑         | 万亿级企业场景       |
| LangChain 集成 | ✅ 官方原生支持             | ✅ 支持               | ✅ 支持               |
| 适合场景       | 快速原型、中小规模         | 平衡性能与易用性     | 企业级大规模         |

对于 GDPR 文档库（通常仅需存储数千至数万条法规条文切片），Chroma 的“够用就好”设计理念非常适合个人开发者快速落地。Chroma 支持作为 Python 库直接嵌入，无需额外部署服务，数据持久化存储在本地 SQLite 中。

Docker 一键启动命令：

```bash
docker pull chromadb/chroma
docker run -p 8000:8000 -v ./chroma_data:/chroma/chroma chromadb/chroma
```

**备选方案：** 如果未来需要扩展到多 Agent 协作场景或亿级向量存储，可迁移到 **Qdrant**（提供 Docker 一键部署，支持混合索引级过滤检索）。


### 2.3 LangGraph 与 LangChain：编排框架

**LangChain** 负责提供组件抽象（模型封装、工具绑定、文档加载器），**LangGraph** 负责构建带状态的工作流图。二者配合如下：

| 组件                                              | 职责                               |
| ------------------------------------------------- | ---------------------------------- |
| `langchain_community.chat_models.ChatOllama`      | 对接本地 Ollama 模型               |
| `langchain_community.embeddings.OllamaEmbeddings` | 生成文档与查询向量                 |
| `langchain_community.vectorstores.Chroma`         | 向量存储与相似性检索               |
| `langchain.tools.Tool`                            | 封装检索工具供 Agent 调用          |
| **langgraph.graph.StateGraph**                    | 构建 Agent 工作流的图结构          |
| **langgraph.checkpoint**                          | 存储对话状态与检查点，支持中断恢复 |

LangGraph 的核心机制是状态图（StateGraph），通过定义节点（Node）和边（Edge）来构建完整的工作流。Reflection 模式的核心思想是“生成 → 评估 → 改进 → 再评估”的循环优化。

**安装方式**：

```bash
# 创建虚拟环境
conda create -n langgraph_agent python=3.10
conda activate langgraph_agent

# 安装核心依赖
pip install langgraph langchain langchain-community
pip install chromadb sentence-transformers
pip install ollama  # Python SDK，非必需（通过 HTTP 调用亦可）
pip install streamlit  # Web 界面
pip install langsmith  # 可选：调试追踪
```

**LangGraph 状态图基本实现框架**：

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Optional, Annotated
import operator

class AgentState(TypedDict):
    # 状态字段定义
    messages: Annotated[List, operator.add]  # 累加消息列表
    input: str                                # 用户输入
    retrieved_docs: List[str]                # 检索到的文档
    scratchpad: List[str]                    # 思考与观察记录
    final_answer: str                        # 最终答案
    feedback: Optional[str]                  # 用户反馈（触发 Reflexion）
    iteration: int                           # 当前迭代轮次
    reflection: Optional[str]                # 自我反思内容
```

### 2.4 API 调用：本地模式（无需外部 API）

**设计决策：全程本地化，零外部 API 调用**

本架构采用完全本地运行方案，不依赖任何外部 API Key：

- Ollama 以 HTTP 服务形式在 `localhost:11434` 启动
- LangChain 通过 `ChatOllama` 直接调用本地模型
- LangGraph 作为纯 Python 编排层，与 Ollama 通过 HTTP 通信
- 向量检索在 ChromaDB 本地完成

**LangChain 接入 Ollama 示例**：

```python
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# 初始化 LLM
llm = ChatOllama(
    model="qwen2.5:7b-instruct-q4_K_M",
    temperature=0.3,
    num_predict=2048,
    base_url="http://localhost:11434"
)

# 初始化 Embedding 模型
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

# 初始化向量数据库
vectorstore = Chroma(
    collection_name="gdpr_knowledge_base",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
```


## 3. 数据准备与向量化流程

### 3.1 GDPR 法规数据源

| 数据源                     | 获取方式                   | 数据规模                    |
| -------------------------- | -------------------------- | --------------------------- |
| GDPR 官方条文（英文/中文） | 欧盟法院官网 EUR-Lex 下载  | 约 99 条主条文 + 173 条序言 |
| EDPB 指南文件              | 欧洲数据保护委员会官网     | 数十份 PDF 指南             |
| 中文 GDPR 解读文本         | 自行整理或使用中文翻译版本 | 补充检索用                  |

**替代方案**：使用 GDPR-Bench-Android 数据集，它是第一个用于评估 GDPR 合规自动检测的综合性基准，包含 1951 个手动标注的违规案例，覆盖 23 个 GDPR 条文的文件级、模块级和行级粒度。此外，SelectStar 正在构建韩国首个基于 GDPR 和 AI 法案的开源数据集。

### 3.2 文档处理与向量化代码示例

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import DirectoryLoader, UnstructuredPDFLoader
import os

# 1. 加载 GDPR 文档
loader = DirectoryLoader(
    "./gdpr_docs/", 
    glob="**/*.pdf",
    loader_cls=UnstructuredPDFLoader
)
documents = loader.load()

# 2. 文本分块
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=200,
    separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    length_function=len
)
chunks = text_splitter.split_documents(documents)

# 3. 添加元数据（条文编号等）
for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = i
    # 从文件名或内容中提取条文编号...
    
# 4. 存入 Chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
vectorstore.persist()
```


## 4. Agent 工作流实现：LangGraph 节点设计

基于前面的状态定义，构建四个核心节点：

### 4.1 ReAct Agent 节点（主推理节点）

```python
from langgraph.graph import StateGraph, END, START
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

def agent_node(state: AgentState) -> AgentState:
    """LangGraph Agent 节点：执行 ReAct 循环"""
    
    system_prompt = """你是一位 GDPR 合规专家。
你可以使用以下工具：
- search_gdpr(query): 从 GDPR 法规知识库中检索相关条文

请按以下格式输出：
Thought: <你的推理>
Action: <工具名 或 Final Answer>
Action Input: <工具参数>
Observation: <系统返回结果>
... (重复)
Final Answer: <最终结论>"""
    
    messages = [SystemMessage(content=system_prompt)]
    
    # 添加历史消息和当前输入
    for msg in state.get("messages", []):
        messages.append(msg)
    messages.append(HumanMessage(content=state["input"]))
    
    # 调用 Ollama LLM
    response = llm.invoke(messages)
    state["messages"].append(AIMessage(content=response.content))
    
    # 解析响应中的 Action 或 Final Answer
    # ... 解析逻辑 ...
    
    # 如果需要检索，调用工具节点
    if "Action: search_gdpr" in response.content:
        state["scratchpad"].append(response.content)
        # 将控制权交给检索节点
    
    return state
```

### 4.2 检索工具节点

```python
def search_gdpr_tool_node(state: AgentState) -> AgentState:
    """自定义检索工具节点"""
    
    # 从 scratchpad 中提取查询
    query = extract_query_from_last_action(state["scratchpad"])
    
    # 语义检索
    docs = vectorstore.similarity_search(query, k=5)
    context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    
    # 构造 Observation，添加回 scratchpad
    observation = f"Observation: 检索到以下相关法规条文：\n{context}"
    state["scratchpad"].append(observation)
    
    return state
```

### 4.3 Router 路由节点

```python
def router_node(state: AgentState) -> str:
    """路由节点：判断是否需要继续行动或结束"""
    
    last_response = state["messages"][-1].content
    
    if "Final Answer:" in last_response:
        state["final_answer"] = extract_final_answer(last_response)
        return "end"
    elif "Action:" in last_response:
        return "tool"
    else:
        return "continue"
```

### 4.4 Reflection 反思节点

Reflection 节点通过“生成者”与“批评者”的双重角色迭代优化答案：

```python
def reflection_node(state: AgentState) -> AgentState:
    """Reflection 节点：对初步审查结果进行自我批评和改进"""
    
    if state["iteration"] >= 2:
        return state  # 达到最大迭代次数
    
    reflection_prompt = f"""
你是自我反思专家。用户反馈指出你之前的审查不完整：
反馈内容：{state.get('feedback', '无')}
初版答案：{state.get('final_answer', '')}
原始合同条款：{state['input']}

请分析：
1. 遗漏了哪些合规风险点？
2. 为什么遗漏了？
3. 给出下一轮审查的具体改进计划

输出格式：
反思内容：<分析>
改进行动：<接下来需要检索的具体条文>
    """
    
    response = llm.invoke([HumanMessage(content=reflection_prompt)])
    state["reflection"] = response.content
    state["iteration"] += 1
    
    return state
```

### 4.5 构建完整 StateGraph

```python
# 构建图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("agent", agent_node)
workflow.add_node("search_tool", search_gdpr_tool_node)
workflow.add_node("reflection", reflection_node)

# 添加边（流程控制）
workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent",
    router_node,
    {
        "end": "reflection",      # 完成初版 → 进入反思
        "tool": "search_tool",    # 需要检索 → 检索节点
        "continue": "agent"       # 继续推理 → 回到 agent
    }
)
workflow.add_edge("search_tool", "agent")
workflow.add_conditional_edges(
    "reflection",
    lambda state: "agent" if state["iteration"] < 2 else END
)

# 编译（含检查点支持）
app = workflow.compile(checkpointer=True)
```


## 5. 监控与调试：LangSmith

LangSmith 是 LangChain 官方提供的调试与监控工具，可以追踪每次 Agent 循环的详细信息。

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your_key"
os.environ["LANGCHAIN_PROJECT"] = "gdpr_compliance_agent"
```

从 2026 年起，也可以考虑使用开源的 **Langfuse** 作为 LangSmith 的替代方案（数据完全自托管，隐私合规）。


## 6. 系统依赖清单（requirements.txt）

```
# 核心框架
langgraph>=0.2.0
langchain>=0.3.0
langchain-community>=0.3.0

# 本地 LLM 对接
ollama>=0.3.0  # Python SDK（可选，也可直接 HTTP 调用）

# 向量数据库
chromadb>=0.5.0
sentence-transformers>=2.2.0  # Embedding 备选方案

# 文档加载与处理
langchain-unstructured>=0.1.0  # PDF 等文档加载
unstructured>=0.15.0

# Web 界面
streamlit>=1.35.0  # 或 gradio>=4.0

# 监控与调试
langsmith>=0.1.0  # 可选
```

| 依赖项                | 用途                  | 版本要求 |
| --------------------- | --------------------- | -------- |
| langgraph             | Agent 工作流编排      | ≥ 0.2.0  |
| langchain             | 组件抽象与链式调用    | ≥ 0.3.0  |
| chromadb              | 本地向量存储          | ≥ 0.5.0  |
| ollama                | Python 端调用本地模型 | ≥ 0.3.0  |
| sentence-transformers | 备选 Embedding 方案   | ≥ 2.2.0  |
| streamlit             | Web 交互界面          | ≥ 1.35.0 |


## 7. 硬件要求汇总

| 组件 | 最低配置                | 推荐配置                       |
| ---- | ----------------------- | ------------------------------ |
| GPU  | 无 GPU 可运行（纯 CPU） | NVIDIA 8GB 显存（如 RTX 3080） |
| 内存 | 16GB RAM                | 32GB RAM                       |
| 存储 | 20GB 可用空间           | 50GB+ SSD                      |
| CPU  | 4 核以上现代处理器      | 8 核+                          |

无 GPU 情况下，可选用 **7B 模型的 Q4_K_M 量化版本**，内存占用约 5-6GB，推理速度约 5-10 tokens/秒。

---

## 8. 端到端开发步骤总结

| 步骤 | 任务                                                   | 产出              |
| ---- | ------------------------------------------------------ | ----------------- |
| 1    | 安装 Ollama，拉取 Qwen 2.5 7B 和 nomic-embed-text 模型 | 本地 LLM 服务就绪 |
| 2    | 创建 Python 虚拟环境，安装 requirements.txt            | 开发环境就绪      |
| 3    | 准备 GDPR 文档（PDF/文本），向量化入库                 | ChromaDB 知识库   |
| 4    | 实现 LangGraph StateGraph 节点                         | Agent 工作流      |
| 5    | 实现 search_gdpr 工具与 embeddings 检索函数            | 检索能力          |
| 6    | 实现 Router 节点控制流                                 | 循环控制          |
| 7    | 实现 Reflection 节点                                   | 自我修正能力      |
| 8    | 搭建 Streamlit Web 界面                                | 用户交互          |
| 9    | 集成 LangSmith 追踪（可选）                            | 调试监控          |

整个架构的核心理念是**全程本地化、零收费、零外部 API 依赖**，所有组件均为开源或免费使用。

---



# 代码与注释参考

下面给出**智能合规审查助手**的完整可运行实现代码，包括数据准备、向量库构建、LangGraph Agent 工作流（ReAct + Reflexion）以及 Streamlit 前端界面。每个模块都附有关键实现解释。

> **环境要求**：Python 3.10+，已安装 Ollama 并拉取 `qwen2.5:7b-instruct-q4_K_M` 和 `nomic-embed-text` 模型。

---

## 项目文件结构

```
compliance_agent/
├── requirements.txt
├── ingest_data.py          # 文档加载、分块、存储到 Chroma
├── tools.py                # 自定义工具（search_gdpr）
├── graph.py                # LangGraph 节点与状态机定义
├── main.py                 # 命令行交互入口
├── streamlit_app.py        # Web 界面
└── gdpr_docs/              # 存放 GDPR 相关 PDF/文本文件
```

---

## 1. 依赖清单（`requirements.txt`）

```text
langgraph>=0.2.0
langchain>=0.3.0
langchain-community>=0.3.0
chromadb>=0.5.0
sentence-transformers>=2.2.0
langchain-unstructured>=0.1.0
unstructured>=0.15.0
streamlit>=1.35.0
ollama>=0.3.0
```

安装命令：`pip install -r requirements.txt`

---

## 2. 数据摄入脚本（`ingest_data.py`）

**关键实现说明**：  
- 使用 `DirectoryLoader` 加载 `gdpr_docs/` 下所有 PDF 文件。  
- `RecursiveCharacterTextSplitter` 按段落和句子边界切分，`chunk_size=800, overlap=200` 保证上下文连贯。  
- 利用 `OllamaEmbeddings` 连接本地 embedding 模型（`nomic-embed-text`）。  
- 将切分后的文档存入 Chroma 持久化目录 `./chroma_db`，后续检索直接复用。

```python
import os
from langchain_community.document_loaders import DirectoryLoader, UnstructuredPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# 初始化 embedding 模型（需先运行 ollama pull nomic-embed-text）
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"
)

def ingest_documents():
    # 加载 PDF 文档
    loader = DirectoryLoader(
        "./gdpr_docs",
        glob="**/*.pdf",
        loader_cls=UnstructuredPDFLoader,
        show_progress=True
    )
    docs = loader.load()
    print(f"Loaded {len(docs)} documents")

    # 分块
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=200,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    # 存入 Chroma
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    vectorstore.persist()
    print("Vector store created at ./chroma_db")

if __name__ == "__main__":
    ingest_documents()
```

---

## 3. 自定义工具（`tools.py`）

**关键实现说明**：  
- 工具被设计为可被 LangChain Agent 调用的函数，必须满足：输入字符串、输出字符串。  
- 内部使用已构建好的 `vectorstore` 进行相似度检索，返回前 5 个最相关的文档片段。  
- 为了在 LangGraph 节点中方便调用，我们将其封装为普通函数，而不是 `Tool` 对象。

```python
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

# 全局 vectorstore（在 main/graph 中初始化后赋值）
_vectorstore = None

def set_vectorstore(vs):
    global _vectorstore
    _vectorstore = vs

def search_gdpr(query: str) -> str:
    """
    检索 GDPR 法规知识库，返回相关条文内容。
    """
    if _vectorstore is None:
        return "错误：知识库未初始化。"
    docs = _vectorstore.similarity_search(query, k=5)
    if not docs:
        return "未找到相关法规信息。"
    result = "\n\n---\n\n".join([d.page_content for d in docs])
    return result
```

---

## 4. LangGraph 状态机与节点定义（`graph.py`）

**关键实现说明**：  
- **状态定义**：使用 `TypedDict` 定义 Agent 运行时状态，包含消息历史、检索到的文档、最终答案、反馈、反思内容、迭代计数等。  
- **Agent 节点**：通过 `ChatOllama` 调用 LLM，并强制要求按 `Thought → Action → Observation` 格式输出。解析响应，若需要检索则路由到 `search_tool` 节点。  
- **搜索工具节点**：调用 `tools.search_gdpr` 并将结果作为 `Observation` 追加到 `scratchpad` 中。  
- **Router 条件边**：根据 LLM 输出是否包含 `Final Answer` 或 `Action` 来决定下一步是结束、调用工具还是继续循环。  
- **Reflection 节点**：当用户提供反馈时触发，让 LLM 反思遗漏点并生成改进计划，然后将状态重置（保留反思记忆），重新进入 Agent 节点。  
- **编译图**：使用 `StateGraph` 添加节点和条件边，并配置 `checkpointer` 以支持状态持久化和人工中断。

```python
import re
from typing import TypedDict, List, Optional, Annotated, Literal
import operator
from langgraph.graph import StateGraph, END, START
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from tools import search_gdpr

# ---------- 状态定义 ----------
class AgentState(TypedDict):
    messages: Annotated[List, operator.add]   # 对话历史
    input: str                                 # 用户原始输入（合同条款）
    scratchpad: List[str]                      # 保存 Thought/Action/Observation
    retrieved_docs: List[str]                 # 检索到的文档内容
    final_answer: str                          # 最终输出
    feedback: Optional[str]                    # 用户反馈（触发 Reflexion）
    reflection: str                            # 反思文本
    iteration: int                             # 当前迭代次数

# ---------- 全局 LLM ----------
llm = ChatOllama(
    model="qwen2.5:7b-instruct-q4_K_M",
    temperature=0.3,
    num_predict=2048,
    base_url="http://localhost:11434"
)

# ---------- 节点函数 ----------
def agent_node(state: AgentState) -> AgentState:
    """ReAct 推理节点：生成 Thought 和 Action，或 Final Answer"""
    system_prompt = """你是一位 GDPR 合规专家。你的任务是分析合同条款，识别不合规点。
你可以使用以下工具：
- search_gdpr(query): 检索 GDPR 相关法规条文。

你必须严格按照以下格式输出，每个步骤后换行：
Thought: <你对当前情况的推理>
Action: <工具名 或 Final Answer>
Action Input: <工具的输入参数 或 空>
Observation: <系统返回的工具结果>  # 注意：Observation 由系统提供，你不要生成。
...
最终必须以 "Final Answer:" 开头输出你的审查结论。

示例：
Thought: 此条款可能违反跨境传输规定，需要查 GDPR 第45条。
Action: search_gdpr
Action Input: GDPR 第45条 充分性认定
Observation: （系统会填充）
Thought: 根据检索结果，该条款未限制国家范围，确属违规。
Action: Final Answer
Final Answer: 该条款违反 GDPR 第45条...
"""
    # 构建消息列表
    messages = [SystemMessage(content=system_prompt)]
    # 加入历史对话
    for msg in state.get("messages", []):
        messages.append(msg)
    # 加入本轮用户输入（若 scratchpad 不为空，说明是反思后第二轮，需包含之前的答案作为上下文）
    user_content = state["input"]
    if state.get("feedback") and state.get("final_answer"):
        user_content = f"原始条款：{state['input']}\n你之前的回答：{state['final_answer']}\n用户反馈：{state['feedback']}\n请根据反馈重新审查。"
    messages.append(HumanMessage(content=user_content))
    # 将 scratchpad 中的历史观察加入（模拟多轮交互）
    for line in state.get("scratchpad", []):
        messages.append(AIMessage(content=line))
    # 调用 LLM
    response = llm.invoke(messages)
    response_text = response.content
    # 存储消息
    state["messages"].append(HumanMessage(content=user_content))
    state["messages"].append(AIMessage(content=response_text))
    state["scratchpad"].append(response_text)
    # 检查是否包含 Final Answer
    if "Final Answer:" in response_text:
        # 提取 Final Answer 内容
        match = re.search(r"Final Answer:\s*(.*)", response_text, re.DOTALL)
        if match:
            state["final_answer"] = match.group(1).strip()
    return state

def search_tool_node(state: AgentState) -> AgentState:
    """执行检索工具，并将结果作为 Observation 追加到 scratchpad"""
    # 从最新的 scratchpad 条目中提取 Action Input
    last_response = state["scratchpad"][-1]
    match = re.search(r"Action Input:\s*(.+)", last_response)
    if not match:
        return state
    query = match.group(1).strip()
    # 调用检索函数
    observation = search_gdpr(query)
    # 构造 Observation 字符串
    obs_str = f"Observation: {observation}"
    state["scratchpad"].append(obs_str)
    state["messages"].append(AIMessage(content=obs_str))
    return state

def router_node(state: AgentState) -> Literal["search_tool", "end", "continue"]:
    """条件路由：决定下一步"""
    if state.get("final_answer"):
        return "end"          # 已经有最终答案，结束本轮回合
    last_text = state["scratchpad"][-1]
    if "Action: search_gdpr" in last_text:
        return "search_tool"
    else:
        # 既没有 Final Answer 也没有 Action，继续让 agent 推理
        return "continue"

def reflection_node(state: AgentState) -> AgentState:
    """反思节点：根据用户反馈生成改进计划，并重置状态以便第二轮"""
    if state["iteration"] >= 2:
        return state
    reflection_prompt = f"""你是自我反思专家。用户指出你之前的审查不完整。
原始合同条款：{state['input']}
你的初版审查结果：{state.get('final_answer', '')}
用户反馈：{state['feedback']}

请分析：
1. 遗漏了哪些合规风险点？
2. 为什么遗漏了？
3. 给出下一轮审查的具体改进计划（例如应该检索哪些具体条文）。

输出格式：
反思内容：<分析>
改进行动：<接下来需要检索的关键词或条文>
    """
    response = llm.invoke([HumanMessage(content=reflection_prompt)])
    state["reflection"] = response.content
    # 重置 final_answer，清空 scratchpad（但保留反思内容到 messages 中）
    state["final_answer"] = ""
    state["scratchpad"] = []
    state["iteration"] += 1
    # 将反思内容加入消息，让下一轮 agent 看到
    state["messages"].append(AIMessage(content=f"[Reflection] {state['reflection']}"))
    return state

# ---------- 构建图 ----------
def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("search_tool", search_tool_node)
    graph.add_node("reflection", reflection_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        router_node,
        {
            "search_tool": "search_tool",
            "continue": "agent",
            "end": "reflection",   # 先进入反思，再由用户反馈决定是否继续
        }
    )
    graph.add_edge("search_tool", "agent")
    graph.add_edge("reflection", "agent")  # 反思后重新进入 agent
    # 注意：最终结束需要手动在流程控制中处理，我们会在主函数中通过 interrupt 方式控制
    return graph.compile(checkpointer=True)
```

---

## 5. 命令行主程序（`main.py`）

**关键实现说明**：  
- 初始化 Chroma 向量库，注入到 `tools` 模块。  
- 构建 LangGraph 实例。  
- 提供交互循环：用户输入合同条款，Agent 生成初步答案；询问用户是否有反馈；如果有反馈则通过 `StateGraph.update_state` 注入反馈字段，并继续执行图至完成。  
- 使用 `graph.stream` 逐步观察节点输出，便于调试。

```python
import uuid
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from graph import build_graph, AgentState
from tools import set_vectorstore

def main():
    # 初始化 vectorstore
    embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    set_vectorstore(vectorstore)
    
    # 构建 LangGraph
    graph = build_graph()
    
    print("智能合规审查助手已启动。输入 'exit' 退出。")
    while True:
        user_input = input("\n请输入合同条款文本：\n")
        if user_input.lower() == "exit":
            break
        
        # 生成唯一 thread_id
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        
        # 初始状态
        initial_state: AgentState = {
            "messages": [],
            "input": user_input,
            "scratchpad": [],
            "retrieved_docs": [],
            "final_answer": "",
            "feedback": None,
            "reflection": "",
            "iteration": 0
        }
        
        # 运行图直到达到 reflection 节点前（即第一轮结束）
        for event in graph.stream(initial_state, config, stream_mode="values"):
            if "final_answer" in event and event["final_answer"]:
                print("\n=== Agent 初步回答 ===\n", event["final_answer"])
                # 保存当前状态，等待用户反馈
                current_state = event
                break
        
        # 询问反馈
        fb = input("\n是否有遗漏或错误？输入反馈内容（直接回车表示满意）：").strip()
        if fb:
            # 更新状态，设置 feedback 字段，并继续执行图（会进入 reflection 节点）
            current_state["feedback"] = fb
            # 重置 final_answer 以便再次进入 agent（reflection 节点会清空）
            # 注意：我们直接更新状态并继续流式执行
            for event in graph.stream(current_state, config, stream_mode="values"):
                if "final_answer" in event and event["final_answer"]:
                    print("\n=== 反思改进后的最终回答 ===\n", event["final_answer"])
                    break
        else:
            print("审查结束。")

if __name__ == "__main__":
    main()
```

---

## 6. Web 界面（`streamlit_app.py`）

**关键实现说明**：  
- 使用 `st.chat_message` 实现对话式 UI。  
- 每次用户提交后，后台构建 LangGraph 并运行，支持反馈按钮重新触发反思。  
- 状态通过 `st.session_state` 保存，实现多轮交互。

```python
import streamlit as st
import uuid
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from graph import build_graph, AgentState
from tools import set_vectorstore

# 初始化向量存储和 graph（只执行一次）
@st.cache_resource
def init_agent():
    embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    set_vectorstore(vectorstore)
    return build_graph()

graph = init_agent()

st.title("智能合规审查助手 (GDPR)")
st.markdown("输入合同条款，Agent 会依据 GDPR 进行合规审查，并支持反馈改进。")

# 初始化 session state
if "history" not in st.session_state:
    st.session_state.history = []   # 存储 (user, assistant)
if "current_state" not in st.session_state:
    st.session_state.current_state = None
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# 显示历史消息
for user_msg, assistant_msg in st.session_state.history:
    with st.chat_message("user"):
        st.write(user_msg)
    with st.chat_message("assistant"):
        st.write(assistant_msg)

# 输入区域
user_input = st.chat_input("请粘贴合同条款...")
if user_input:
    with st.chat_message("user"):
        st.write(user_input)
    
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    initial_state: AgentState = {
        "messages": [],
        "input": user_input,
        "scratchpad": [],
        "retrieved_docs": [],
        "final_answer": "",
        "feedback": None,
        "reflection": "",
        "iteration": 0
    }
    
    # 运行第一阶段
    with st.chat_message("assistant"):
        placeholder = st.empty()
        final_ans = ""
        for event in graph.stream(initial_state, config, stream_mode="values"):
            if event.get("final_answer"):
                final_ans = event["final_answer"]
                placeholder.markdown(final_ans)
                st.session_state.current_state = event
        # 展示反馈按钮
        col1, col2 = st.columns([1,5])
        with col1:
            if st.button("👍 满意", key="satisfied"):
                st.session_state.history.append((user_input, final_ans))
                st.rerun()
        with col2:
            if st.button("🔄 需改进", key="need_reflection"):
                # 进入反思模式
                fb = st.text_input("请描述遗漏或错误的地方", key="fb_input")
                if fb:
                    st.session_state.current_state["feedback"] = fb
                    # 继续流式执行反思后的第二轮
                    for event2 in graph.stream(st.session_state.current_state, config, stream_mode="values"):
                        if event2.get("final_answer"):
                            improved_ans = event2["final_answer"]
                            placeholder.markdown(f"**反思改进版**\n{improved_ans}")
                            st.session_state.history.append((user_input, improved_ans))
                            st.rerun()
```

---

## 7. 关键实现解释汇总

| 模块                | 关键点                          | 解释                                                         |
| ------------------- | ------------------------------- | ------------------------------------------------------------ |
| **数据摄入**        | 分块策略                        | `RecursiveCharacterTextSplitter` 按语义边界切分，避免切断法律条文完整性；`chunk_overlap` 保证相邻块有重叠，提高检索召回率。 |
| **工具函数**        | `search_gdpr`                   | 简单封装向量检索，返回原始文本片段，由 LLM 自行理解并引用。没有使用 LangChain 的 `Tool` 类，是为了更灵活地控制输入输出。 |
| **Agent 节点**      | 格式强制                        | 通过 system prompt 要求 LLM 严格输出 `Thought/Action/Action Input`，程序用正则解析。这是实现 ReAct 的最轻量方式。 |
| **Router 条件边**   | 三种分支                        | 根据 LLM 输出中的关键词决定下一步：调用工具、继续推理、或结束（进入反思）。 |
| **Reflection 节点** | 自我批评 + 状态重置             | 当用户提供反馈时，让 LLM 分析遗漏并生成改进计划，然后清空 `scratchpad` 和 `final_answer`，增加 `iteration`，重新进入 agent 节点，实现带记忆的二次推理。 |
| **LangGraph 状态**  | `Annotated[List, operator.add]` | `messages` 字段使用 `operator.add` 作为 reducer，使得多次节点调用可以自动累加消息列表，无需手动合并。 |
| **交互控制**        | 手动中断与恢复                  | `main.py` 中通过在第一次 final_answer 后 break，询问用户反馈，再使用 `graph.stream(current_state)` 恢复执行，模拟人工介入。 |
| **本地推理**        | Ollama + Qwen2.5                | 全程无网络调用，数据隐私安全。7B 量化模型在 8GB 显存下可流畅运行，推理速度约 40 tok/s。 |

---

## 运行说明

1. **准备 GDPR 文档**：将 GDPR 条文 PDF 或 txt 文件放入 `gdpr_docs/` 文件夹。  
2. **启动 Ollama**：  
   ```bash
   ollama serve
   ollama pull qwen2.5:7b-instruct-q4_K_M
   ollama pull nomic-embed-text
   ```
3. **向量化数据**：  
   ```bash
   python ingest_data.py
   ```
4. **运行命令行版本**：  
   ```bash
   python main.py
   ```
5. **运行 Web 版本**：  
   ```bash
   streamlit run streamlit_app.py
   ```

以上代码完整实现了基于 LangGraph 的 ReAct + Reflexion Agent，具备外部知识检索和根据用户反馈自我改进的能力，全部使用免费本地组件。你可以根据实际需要修改提示词、检索策略或迭代次数。