[TOC]

---

## LangChain实现agent 感知层范式与解析

在 2026 年的 LangChain 与 LangGraph 开发范式中，Agent 的**感知层（Perception Layer）\**绝不仅仅是接收用户的原始输入，它的核心任务是\**利用 LangChain 的 Prompt 核心对象，将现实世界中复杂、非结构化的信息（文本、历史对话、示例、多模态数据），转化为大模型能够精准理解和推理的标准化上下文**。

在 LangGraph 的架构下，感知层不再是孤立的代码片段，而是被封装在**节点（Node）**之中。我们通过 LangGraph 的 `State` 来传递数据，在节点内部利用 LangChain 的 Prompt 组件来构建精密的感知逻辑。

以下我将从基础到进阶，为你详解 LangChain 构建 Agent 感知层的四大核心范式，并结合 LangGraph 提供逐行注释的详细代码实例。

------

### 范式一：基础文本感知（变量注入与格式化）

**核心逻辑**：这是感知层的起点。利用 LangChain 的 `ChatPromptTemplate` 和变量占位符 `{}`，将 State 中的原始文本精准地填入模型预设的指令框架中，完成最基础的任务对齐。

**LangGraph 结合点**：在节点函数内部，从 `State` 提取用户输入，通过 Prompt 模板格式化后传给 LLM。

```python
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from typing import TypedDict

# 初始化大模型
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 1. 定义 LangGraph 的状态（感知层的输入与输出容器）
class BasicState(TypedDict):
    user_input: str       # 用户的原始文本输入
    processed_output: str # 经过感知层处理后的输出

# 2. 定义 LangChain 的感知模板
# 利用变量占位符 {} 构建感知的“模具”，target_lang 是固定指令变量，user_input 是动态感知变量
translation_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的翻译助手，擅长将中文翻译成{target_lang}。"),
    ("human", "{user_input}") 
])

# 3. 定义 LangGraph 的基础文本感知节点
def text_perception_node(state: BasicState):
    # 核心感知动作：将 State 中的数据注入到 LangChain 的 Prompt 模板中，并连接 LLM
    chain = translation_prompt | llm 
    response = chain.invoke({
        "target_lang": "英文",
        "user_input": state["user_input"] # 从 State 中提取当前用户的输入进行感知
    })
    # 将感知并推理后的结果写回 State，供后续节点或最终输出使用
    return {"processed_output": response.content}

# 4. 编排 LangGraph 图
builder = StateGraph(BasicState)
# 将感知逻辑注册为图中的一个节点
builder.add_node("text_perception", text_perception_node)
# 定义流程：从起点直接进入文本感知节点
builder.add_edge(START, "text_perception")
# 感知节点执行完毕后，流程结束
builder.add_edge("text_perception", END)

# 编译成可执行的图应用
graph = builder.compile()

# 测试运行
result = graph.invoke({"user_input": "今天天气真不错，适合去公园野餐。"})
print(result["processed_output"]) 
# 预期输出：The weather is really nice today, perfect for a picnic in the park.
```

------

### 范式二：上下文感知（历史记忆的动态挂载）

**核心逻辑**：从单轮感知进化到多轮感知。Agent 必须“感知”到之前的对话历史，才能理解代词（如“它”、“那个”）和上下文关联。这里的核心是 LangChain 的 `MessagesPlaceholder`，它像一个动态传送门，负责挂载不断增长的对话历史。

**LangGraph 结合点**：利用 LangGraph 的 `add_messages` 来管理 State 中的历史记忆，并在节点中通过 `MessagesPlaceholder` 动态注入。

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, add_messages
from typing import Annotated, List

# 1. 定义带历史记忆的状态
class ContextState(TypedDict):
    # 使用 Annotated 和 add_messages，确保每次节点返回的新消息是追加到列表中，而不是覆盖
    messages: Annotated[List, add_messages] 

# 2. 定义带上下文感知能力的 LangChain 模板
context_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手。请结合我们的对话历史来回答当前问题。"),
    # MessagesPlaceholder 是感知层的核心：它负责在模板中动态挂载历史记忆（messages）
    MessagesPlaceholder(variable_name="messages"),
])

# 3. 定义上下文感知节点
def context_perception_node(state: ContextState):
    # 核心感知动作：将 State 中完整的对话历史（messages）注入到模板中并调用 LLM
    chain = context_prompt | llm
    response = chain.invoke({"messages": state["messages"]})
    
    # 返回新的 AI 消息。LangGraph 会自动通过 add_messages 将其追加到 State 的历史记录中
    return {"messages": [AIMessage(content=response.content)]}

# 4. 编排 LangGraph 图
builder = StateGraph(ContextState)
builder.add_node("chat", context_perception_node)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)
graph = builder.compile()

# 测试运行（模拟多轮对话）
# 第一轮：告诉 Agent 我叫张三
result1 = graph.invoke({"messages": [HumanMessage(content="我叫张三。")]})
print("第一轮回复：", result1["messages"][-1].content) 
# 预期：你好张三！很高兴认识你。

# 第二轮：询问我叫什么（测试 Agent 是否感知到了上一轮的历史）
result2 = graph.invoke({"messages": [HumanMessage(content="我叫什么名字？")]})
print("第二轮回复：", result2["messages"][-1].content) 
# 预期：你叫张三。
```

------

### 范式三：知识感知（少样本提示与示例挂载）

**核心逻辑**：当任务比较复杂或需要遵循特定格式时，光靠系统指令是不够的。感知层需要引入 `FewShotChatMessagePromptTemplate`，自动将预设的“示例（Examples）”展开并插入到主模板中，让模型通过感知这些示例来掌握规律（照猫画虎）。

**LangGraph 结合点**：在节点中组合 `FewShot` 模板与主模板，让模型在处理 State 数据前先“学习”范例。

```python
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

# 1. 准备示例数据（Agent 需要感知的“标准答案”）
examples = [
    {"input": "苹果", "output": "水果"},
    {"input": "胡萝卜", "output": "蔬菜"},
    {"input": "牛肉", "output": "肉类"}
]

# 2. 定义单个示例的格式
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "输入：{input}"),
    ("ai", "输出：{output}")
])

# 3. 构建 LangChain 的少样本感知模板
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples, # 将示例数据注入
)

# 4. 组合主模板
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个分类助手，请将输入归类。"),
    few_shot_prompt,  # 在这里插入示例感知模块，它会自动展开成 Human/AI 对话对
    ("human", "输入：{user_input}\n输出：")
])

# 5. 定义知识感知节点
def fewshot_perception_node(state: BasicState):
    chain = final_prompt | llm
    response = chain.invoke({"user_input": state["user_input"]})
    return {"processed_output": response.content}

# 6. 编排 LangGraph 图
builder = StateGraph(BasicState)
builder.add_node("fewshot", fewshot_perception_node)
builder.add_edge(START, "fewshot")
builder.add_edge("fewshot", END)
graph = builder.compile()

# 测试运行
result = graph.invoke({"user_input": "三文鱼"})
print(result["processed_output"]) 
# 预期输出：鱼类（因为模型通过感知前面的示例，学会了分类规律）
```

------

### ️ 范式四：多模态深度感知（视觉与文本的融合）

**核心逻辑**：感知层突破纯文本限制，开始“看懂”图片。在现代大模型（如 GPT-4o）中，`HumanMessage` 的 `content` 不再只是一个简单的字符串，而是一个可以包含文本、图片 URL、甚至二进制数据的列表。

**LangGraph 结合点**：在节点中构建包含图片 URL 的复杂 `HumanMessage`，并将其存入 State 传递给视觉模型。

```python
from langchain_core.messages import HumanMessage

# 1. 初始化支持视觉的模型
vision_llm = ChatOpenAI(model="gpt-4o")

# 2. 定义多模态状态
class VisionState(TypedDict):
    image_url: str
    image_description: str

# 3. 定义多模态感知节点
def vision_perception_node(state: VisionState):
    # 核心感知动作：构建包含文本和图片的复杂 HumanMessage
    vision_message = [
        HumanMessage(content=[
            {"type": "text", "text": "请详细描述这张图片的内容，并提取出图中所有出现的文字。"},
            # 通过 image_url 字段传递视觉信号，让 Agent 真正具备“眼见为实”的能力
            {"type": "image_url", "image_url": {"url": state["image_url"]}},
        ])
    ]
    
    response = vision_llm.invoke(vision_message)
    return {"image_description": response.content}

# 4. 编排 LangGraph 图
builder = StateGraph(VisionState)
builder.add_node("vision", vision_perception_node)
builder.add_edge(START, "vision")
builder.add_edge("vision", END)
graph = builder.compile()

# 测试运行（假设有一张包含文字的漫画图）
result = graph.invoke({"image_url": "https://example.com/manga_panel.jpg"})
print(result["image_description"])
```

------

### 总结：LangChain Prompt 对象在 LangGraph 感知层中的角色

| 感知范式         | 核心 LangChain 对象                | 在 LangGraph 节点中的作用                     |
| ---------------- | ---------------------------------- | --------------------------------------------- |
| **基础文本感知** | `ChatPromptTemplate`, `{}`         | 在节点内将 State 的文本变量注入指令框架       |
| **上下文感知**   | `MessagesPlaceholder`              | 在节点内动态挂载 State 中的历史消息列表       |
| **知识感知**     | `FewShotChatMessagePromptTemplate` | 在节点内自动展开示例，辅助模型理解 State 数据 |
| **多模态感知**   | `HumanMessage` (复杂 content)      | 在节点内构建图文混合消息，实现跨模态理解      |

通过这种结合，LangChain 的 Prompt 对象负责**“怎么感知”**（构建输入结构），而 LangGraph 负责**“何时感知”**（编排节点流转）和**“感知什么”**（管理 State 数据）。两者相辅相成，构成了 Agent 强大的感知系统。

------



## LangChain实现agent 决策与行动层范式与解析

在 LangChain 与 LangGraph 的架构中，如果说感知层是 Agent 的“眼睛和耳朵”，那么**决策与行动层（Decision & Action Layer）**就是 Agent 的“大脑和手脚”。它的核心任务是：**基于感知到的上下文，通过逻辑推理（决策）调用外部工具或 API（行动），并形成一个能够自我修正和迭代的闭环**。

在 2026 年的开发范式中，决策与行动层已经不再局限于单一的 ReAct 循环，而是向**多工具编排、分层规划执行、动态路由以及人类介入**等复杂范式演进。

以下为你详解 LangChain 构建 Agent 决策与行动层的四大核心范式，并结合 LangGraph 提供逐行注释的详细代码实例。

------

### 范式一：ReAct 决策行动闭环（推理+行动）

**核心逻辑**：这是 Agent 最经典的决策范式。模型在“思考（Thought）”和“行动（Action）”之间反复横跳。它先分析需要做什么，然后调用工具获取观察结果（Observation），再根据观察结果进行下一轮思考，直到得出最终答案。

**LangGraph 结合点**：利用 LangGraph 的**条件边（Conditional Edge）**形成“模型节点 -> 工具节点 -> 模型节点”的自循环。

```python
from typing import Annotated, List
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, add_messages, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# 1. 定义决策与行动的状态（共享内存）
class ReActState(TypedDict):
    # 使用 add_messages 自动管理对话历史（包含工具调用和观察结果）
    messages: Annotated[List[BaseMessage], add_messages]

# 2. 定义 Agent 的“手脚”（工具）
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气情况"""
    # 模拟真实 API 调用
    weather_data = {"北京": "晴天，25度", "上海": "小雨，22度", "广州": "多云，28度"}
    return weather_data.get(city, "抱歉，暂未找到该城市的天气信息。")

tools = [get_weather]
# 将工具绑定到模型上，让模型具备调用工具的能力（决策的基础）
llm = ChatOpenAI(model="gpt-4o").bind_tools(tools)

# 3. 定义决策节点（大脑：负责思考并决定调用哪个工具）
def call_model(state: ReActState):
    # 模型读取当前 State 中的所有消息（包括之前的工具观察结果）进行推理
    response = llm.invoke(state["messages"])
    # 将模型的决策（可能包含 tool_calls 指令）返回并更新到 State
    return {"messages": [response]}

# 4. 定义行动节点（手脚：负责执行工具调用）
# LangGraph 提供了现成的 ToolNode，专门负责执行工具并返回观察结果（Observation）
tool_node = ToolNode(tools)

# 5. 定义条件路由（决策逻辑：判断是继续行动还是结束）
def should_continue(state: ReActState):
    last_message = state['messages'][-1]
    # 决策：如果模型的最后输出包含工具调用请求，就跳转到行动节点
    if last_message.tool_calls:
        return "continue_action"
    # 否则，说明模型已经得出了最终答案，任务结束
    else:
        return END

# 6. 编排图（构建 ReAct 闭环）
builder = StateGraph(ReActState)
builder.add_node("model", call_model)      # 添加决策节点
builder.add_node("action", tool_node)      # 添加行动节点
builder.add_edge(START, "model")           # 流程从决策节点开始

# 添加条件边：根据模型的决策，决定是去行动还是结束
builder.add_conditional_edges("model", should_continue, {"continue_action": "action", END: END})
# 形成闭环：行动（获取观察结果）结束后，必须回到模型节点进行下一轮推理
builder.add_edge("action", "model")

# 编译图并开启短期记忆（Checkpointer）
memory = InMemorySaver()
app = builder.compile(checkpointer=memory)

# 7. 运行决策与行动循环
config = {"configurable": {"thread_id": "user_1"}}
inputs = {"messages": [HumanMessage(content="北京今天天气怎么样？适合穿什么？")]}
for chunk in app.stream(inputs, config, stream_mode="values"):
    chunk["messages"][-1].pretty_print()
```

------

### 范式二：规划-执行范式（Plan-and-Execute）

**核心逻辑**：面对复杂长程任务，直接 ReAct 容易迷失方向。规划-执行范式要求 Agent 先谋后动：先由“规划器”拆解出完整的步骤列表（Plan），再由“执行器”一步步去完成，最后汇总结果。

**LangGraph 结合点**：在 State 中维护 `plan`（计划列表）和 `current_step`（当前进度），利用条件边实现“执行 -> 判断 -> 继续执行”的自循环。

```python
from typing import List
from pydantic import BaseModel, Field

# 1. 定义带进度管理的状态
class PlanState(TypedDict):
    task: str
    plan: List[str] = []      # 规划器生成的步骤列表
    current_step: int = 0     # 当前执行到第几步
    results: List[str] = []   # 每一步的执行结果

# 2. 定义规划器的输出结构
class PlanOutput(BaseModel):
    steps: List[str] = Field(description="完成任务需要的详细步骤列表")

planner_llm = ChatOpenAI(model="gpt-4o").with_structured_output(PlanOutput)

# 3. 定义规划节点（负责拆解任务）
def planner_node(state: PlanState):
    prompt = f"请为以下任务制定详细的执行步骤：{state['task']}"
    plan = planner_llm.invoke(prompt)
    # 更新状态：存入规划好的步骤，并将当前进度 current_step 初始化为 0
    return {"plan": plan.steps, "current_step": 0}

# 4. 定义执行节点（负责一步步干活）
def executor_node(state: PlanState):
    current_step_idx = state["current_step"]
    step_instruction = state["plan"][current_step_idx] # 从计划列表中取出对应的指令
    
    # 模拟执行具体步骤（实际开发中这里会调用各种工具或 LLM）
    print(f"正在执行第 {current_step_idx + 1} 步：{step_instruction}")
    execution_result = f"已完成：{step_instruction}"
    
    # 更新状态：把执行结果追加到 results 列表中，并将进度 current_step 加 1
    updated_results = state["results"] + [execution_result]
    return {"results": updated_results, "current_step": current_step_idx + 1}

# 5. 定义循环判断逻辑（条件边：决定是继续干，还是收工）
def should_continue(state: PlanState):
    # 核心判断：如果当前进度 < 总计划步数，说明还有活没干完
    if state["current_step"] < len(state["plan"]):
        return "continue" # 返回 "continue"，触发循环，回去继续执行
    return "end"          # 否则返回 "end"，跳出循环，结束任务

# 6. 编排图
builder = StateGraph(PlanState)
builder.add_node("planner", planner_node)
builder.add_node("executor", executor_node)

builder.add_edge(START, "planner") # 流程入口：先做规划
builder.add_edge("planner", "executor") # 规划做完，立刻进入执行器

# 核心魔法：在执行器后面加条件边，形成“执行 -> 判断 -> 继续执行”的自循环
builder.add_conditional_edges("executor", should_continue, {
    "continue": "executor", # 如果返回 "continue"，就再次跳转回 "executor" 节点（形成闭环）
    "end": END              # 如果返回 "end"，就跳出循环，走向结束
})

graph = builder.compile()
# 测试运行：graph.invoke({"task": "帮我调研2026年AI行业的发展趋势并写一份简报"})
```

------

### 范式三：动态路由范式（Router Pattern）

**核心逻辑**：根据用户的输入或上下文，动态决定走哪一条业务分支。这就像公司的前台，根据你的需求把你指引到“技术部”、“销售部”或“人事部”。

**LangGraph 结合点**：利用 `add_conditional_edges` 配合一个路由函数，实现基于意图的分支跳转。

```python
from typing import Literal

# 1. 定义路由状态
class RouterState(TypedDict):
    user_input: str
    category: str = ""  # 用于存储路由的分类结果
    final_output: str = ""

# 2. 定义路由模型（使用结构化输出做分类）
class RouteChoice(BaseModel):
    # 使用 Literal 限定分类范围，强制模型只能选其一
    category: Literal["tech_support", "sales", "general"] = Field(description="用户意图分类")

router_llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(RouteChoice)

# 3. 定义路由节点（负责决策“往哪走”）
def router_node(state: RouterState):
    prompt = f"判断以下用户输入属于哪类意图：{state['user_input']}"
    result = router_llm.invoke(prompt)
    # 返回一个字典，更新 State 中的 category 字段
    return {"category": result.category}

# 4. 定义各个业务分支的节点（负责具体的“干活”）
def tech_support(state: RouterState):
    return {"final_output": f"[技术部] 正在处理您的问题：{state['user_input']}"}

def sales(state: RouterState):
    return {"final_output": f"[销售部] 很高兴为您介绍产品：{state['user_input']}"}

def general(state: RouterState):
    return {"final_output": f"[通用客服] 收到您的反馈：{state['user_input']}"}

# 5. 定义路由决策函数（条件边的逻辑）
def route_decision(state: RouterState):
    # 这个函数的返回值，决定了流程下一步去哪个节点
    return state["category"]

# 6. 编排图
builder = StateGraph(RouterState)
builder.add_node("router", router_node)
builder.add_node("tech", tech_support)
builder.add_node("sales", sales)
builder.add_node("general", general)

builder.add_edge(START, "router") # 流程的入口：一开始先进入 router 节点做分类

# 核心魔法：添加条件边。
# 当 "router" 节点执行完后，会调用 route_decision 函数。
# 如果函数返回 "tech_support"，流程就跳转到 "tech" 节点；返回 "sales" 就去 "sales" 节点。
builder.add_conditional_edges("router", route_decision, {
    "tech_support": "tech",
    "sales": "sales",
    "general": "general"
})

builder.add_edge("tech", END)
builder.add_edge("sales", END)
builder.add_edge("general", END)

graph = builder.compile()
```

------

### ️ 范式四：人类介入范式（Human-in-the-loop）

**核心逻辑**：在 Agent 执行高风险操作（如删库、转账、发送邮件）之前，强制暂停程序的执行，等待人类审查并批准（或修改状态）后，再继续运行。

**LangGraph 结合点**：利用 LangGraph 的 `interrupt` 函数强制暂停图流程，并必须传入 `checkpointer` 来保存暂停时的状态，以便后续恢复。

```python
from langgraph.types import interrupt

# 1. 定义一个需要人类审批的敏感行动节点
def sensitive_action_node(state: PlanState):
    # 核心魔法：interrupt 函数。
    # 当代码执行到这一行时，整个图的流程会立刻暂停！
    # 括号里的字符串会作为提示信息，传给外部等待的人类。
    approval = interrupt("️ 检测到高风险操作！请人类确认是否继续执行？(yes/no)")
    
    # 如果人类没有批准（比如输入了 no），则直接返回驳回信息，不执行后续危险操作
    if approval.lower() != "yes":
        return {"results": state["results"] + ["操作已被人类驳回"]}
    
    # 只有当人类输入了 yes，interrupt 函数才会返回 "yes"，代码继续往下走
    return {"results": state["results"] + [" 敏感操作已安全执行"]}

# 2. 编排图
builder = StateGraph(PlanState)
builder.add_node("sensitive_action", sensitive_action_node)
builder.add_edge(START, "sensitive_action")
builder.add_edge("sensitive_action", END)

# 3. 编译图，必须传入 checkpointer（检查点）来保存暂停时的状态
# 如果没有 checkpointer，LangGraph 就无法记住暂停在了哪里，也就无法恢复。
memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

# --- 第一次运行：会触发中断 ---
# 必须传入 config 并指定 thread_id，这样 LangGraph 才知道要把状态存在哪
config = {"configurable": {"thread_id": "secure_thread_1"}}

# 运行到一半，遇到 interrupt 会抛出异常或返回中断信息，提示需要人工介入
try:
    graph.invoke({"task": "删除生产环境数据库"}, config)
except Exception as e:
    print("流程已暂停，等待人工审批...")

# --- 人工审批与恢复执行 ---
# 在实际业务中，这里通常是一个前端界面，人类点击“批准”后，后端调用以下代码：
human_approval = "yes" 

# 方式一：使用 update_state 更新状态（比如把人类的反馈存进去）
graph.update_state(config, {"human_feedback": human_approval})
# 方式二：再次调用 invoke，传入 None 表示“不更新输入，直接从中断的地方继续往下跑”
final_result = graph.invoke(None, config) 
print("最终结果：", final_result["results"])
```

------

### 总结：

### 决策与行动层四大范式场景对比

| 决策行动范式   | 核心 LangGraph 机制              | 适用场景                                             |
| -------------- | -------------------------------- | ---------------------------------------------------- |
| **ReAct 闭环** | `ToolNode` + 条件边自循环        | 需要边想边做、多步推理的通用任务（如查天气并给建议） |
| **规划-执行**  | State 维护进度 + 条件边自循环    | 长程、步骤明确的复杂任务（如写报告、开发功能）       |
| **动态路由**   | `add_conditional_edges` 分支跳转 | 多意图识别、业务分流（如智能客服前台）               |
| **人类介入**   | `interrupt` + `checkpointer`     | 高风险操作、需要人工兜底的场景（如金融审批、运维）   |

通过这四种范式的组合，你的 Agent 就能具备从简单问答到复杂长程任务规划，再到安全可控的全方位决策与行动能力。

---

在 LangGraph 中实现这四大范式时，虽然底层都是基于“节点（Node）+ 边（Edge）+ 状态（State）”的图结构，但它们在**状态管理**、**流转逻辑**以及**核心机制**上有着非常鲜明的区别。

为了让你更直观地把握它们的实现重点，我为你整理了一份核心对比表，随后会逐一拆解它们在 LangGraph 上的实现精髓：

### 📊 四大范式 LangGraph 实现核心对比

| 范式           | 核心图结构特征                            | 状态 (State) 管理重点                                        | 核心机制与关键 API                                     |
| -------------- | ----------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------ |
| **ReAct 闭环** | 双节点自循环 (模型节点 ⇋ 工具节点)        | 依靠 `add_messages` 维护**对话历史**，包含工具调用与观察结果 | `ToolNode` + 基于 `tool_calls` 的**条件边**            |
| **规划-执行**  | 线性规划 + 执行自循环 (规划器 → 执行器 ⇋) | 维护**进度索引** (`current_step`) 和**计划列表** (`plan`)    | 基于进度判断 (`step < len(plan)`) 的**条件边**         |
| **动态路由**   | 单点发散分支 (路由器 → 分支A / 分支B)     | 维护**分类标签** (`category` / `intent`) 用于路由判断        | 基于意图分类结果的**条件边** (`add_conditional_edges`) |
| **人类介入**   | 线性流程中的强制断点 (节点 → ⏸️ → 节点)    | 必须启用**持久化** (`Checkpointer`) 来保存和恢复中断时的状态 | `interrupt()` 函数 + `checkpointer` + `Command` 恢复   |

------

### 🛠️ 各自在 LangGraph 上的实现重点详解

#### 1. ReAct 闭环：动态适应与自循环

- **实现重点**：**“看情况决定下一步”**。

- LangGraph 核心

  ：它的精髓在于**条件边（Conditional Edge）**的判断逻辑。模型节点输出后，路由函数会检查最后一条消息是否包含 

  ```
  tool_calls
  ```

  。

  - 如果有，边指向 `ToolNode`（去行动）；
  - 如果没有，边指向 `END`（任务结束）。

- **关键机制**：`ToolNode` 是 LangGraph 预置的强力组件，它自动解析模型的调用请求并执行工具，将结果作为 `Observation` 塞回状态，形成完美的“思考-行动-观察”闭环。

#### 2. 规划-执行：进度控制与任务拆解

- **实现重点**：**“按计划稳步推进”**。
- **LangGraph 核心**：它的精髓在于**状态（State）中的进度管理**。与 ReAct 的动态适应不同，这里需要在 State 中明确维护一个 `plan`（步骤列表）和一个 `current_step`（当前索引）。
- **关键机制**：执行节点的自循环条件不再是“是否有工具调用”，而是**“当前索引是否小于计划总数”**。这种实现方式让 Agent 在执行长任务时不会迷失方向，且便于追踪任务进度。

#### 3. 动态路由：意图识别与分支跳转

- **实现重点**：**“精准分流”**。
- **LangGraph 核心**：它的精髓在于**单点发散的条件边**。通常第一个节点是“路由器（Router）”，它不执行具体业务，只负责通过 LLM 识别意图并更新 State 中的 `category` 字段。
- **关键机制**：路由函数根据 `category` 的返回值，将流程精准地导向不同的业务节点（如 `tech_support`、`sales` 等）。这种模式在 LangGraph 中非常轻量，常用于复杂系统的前置分发层。

#### 4. 人类介入：状态持久化与断点恢复

- **实现重点**：**“随时暂停，随时恢复”**。
- **LangGraph 核心**：它的精髓在于**持久化（Checkpointer）**。这是唯一一个在编译图（`builder.compile()`）时**必须**传入 `checkpointer` 的范式。因为没有持久化，LangGraph 就无法记住流程暂停在了哪里，也就无法在人类审批后恢复上下文。
- **关键机制**：`interrupt()` 函数是核心触发器。当代码执行到该函数时会强制挂起，抛出中断信号。恢复时，需要通过 `thread_id` 找到对应的状态快照，并使用 `Command(resume="...")` 或 `update_state` 将人类的决策注入并继续执行。

**总结建议：**
如果你在 LangGraph 中调试这些范式，可以重点关注：

- **ReAct** 看条件边的判断逻辑是否准确识别了工具调用；
- **规划-执行** 看 State 里的 `current_step` 索引是否在每次循环中正确递增；
- **动态路由** 看路由器节点输出的分类标签是否准确映射到了对应的边；
- **人类介入** 检查是否配置了 `checkpointer`，否则中断功能将直接报错。

------

> 提示：提示ai出一道综合练习题，把四种范式组合起来，实战感受一下它们是如何协同工作的？

---



## LangChain 实现agent记忆层 范式与解析

在 LangChain 与 LangGraph 的架构中，如果说感知层是“眼睛和耳朵”，决策与行动层是“大脑和手脚”，那么**记忆层（Memory Layer）**就是 Agent 的“灵魂”。它决定了 Agent 是像金鱼一样只有 7 秒记忆，还是能够像一位专业的私人助理，既记得住当下的上下文，又记得住你的长期偏好与历史习惯。

在 2026 年的开发范式中，Agent 的记忆层被清晰地划分为**短期记忆（Short-term Memory）\**和\**长期记忆（Long-term Memory）**。前者依靠 LangGraph 的 `Checkpointer` 实现跨轮次的状态持久化，后者则通过集成向量数据库（如 FAISS、Milvus）或专业的记忆库（如 Mem0）来实现语义检索与事实沉淀。

以下为你详解 LangChain 构建 Agent 记忆层的四大核心范式，并结合 LangGraph 与第三方持久化层提供逐行注释的详细代码实例。

------

### 范式一：短期记忆（基于 Checkpointer 的会话持久化）

**核心逻辑**：短期记忆是 Agent 在**当前会话（Session/Thread）**中的“便签纸”。它让 Agent 记住上一轮对话说了什么。在 LangGraph 中，这通过 `Checkpointer` 实现，它会在每一步执行后将 `State` 自动保存到数据库（内存或 Postgres 等）。

**第三方持久化层**：开发阶段使用 `InMemorySaver`（内存存储），生产环境通常替换为 `PostgresSaver`（PostgreSQL 数据库）。

```python
from typing import Annotated, List
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver # 内存版 Checkpointer
# from langgraph.checkpoint.postgres import PostgresSaver # 生产环境使用的 Postgres 版
from langchain_core.messages import BaseMessage, add_messages, HumanMessage
from langchain_openai import ChatOpenAI

# 1. 定义状态（短期记忆的载体）
class ShortTermState(TypedDict):
    # add_messages 确保每次对话历史是追加而不是覆盖
    messages: Annotated[List[BaseMessage], add_messages]

# 2. 定义简单的对话节点
llm = ChatOpenAI(model="gpt-4o-mini")
def chat_node(state: ShortTermState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# 3. 编排图
builder = StateGraph(ShortTermState)
builder.add_node("chat", chat_node)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)

# 4. 核心重点：编译时传入 Checkpointer（开启短期记忆）
# 如果没有这个 checkpointer，Agent 每次 invoke 都是全新的，记不住上一句话
memory = InMemorySaver() 
# 生产环境中，你会这样连接真实的数据库：
# checkpointer = PostgresSaver.from_conn_string("postgresql://user:pass@localhost:5432/db")
app = builder.compile(checkpointer=memory)

# 5. 运行测试（通过 thread_id 隔离不同用户的短期记忆）
config = {"configurable": {"thread_id": "user_session_001"}}

# 第一轮对话
app.invoke({"messages": [HumanMessage(content="我叫张三，我喜欢吃川菜。")]}, config)
# 第二轮对话（Agent 能记住上一轮的信息，因为 State 被 Checkpointer 持久化了）
result = app.invoke({"messages": [HumanMessage(content="我叫什么名字？我喜欢吃什么？")]}, config)
print(result["messages"][-1].content) 
# 预期输出：你叫张三，你喜欢吃川菜。
```

------

### 范式二：长期记忆（基于向量数据库的 RAG 检索）

**核心逻辑**：当对话历史过长或需要跨会话复用知识时，短期记忆就不够用了。长期记忆将重要的文档、经验存入**向量数据库（Vector DB）**。Agent 在回答前，先根据用户问题在向量库中进行语义检索（Similarity Search），把相关知识“捞”出来作为上下文。

**第三方持久化层**：向量数据库（如 FAISS、Milvus、Chroma、Zilliz 等）。

```python
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS # 轻量级向量数据库

# 1. 初始化第三方持久化层：向量数据库（作为长期记忆库）
embeddings = OpenAIEmbeddings()
# 预存一些长期记忆（实际场景中这些是动态写入的）
initial_docs = ["用户张三对花生过敏。", "公司的报销流程需要找财务李四审批。"]
vectorstore = FAISS.from_texts(initial_docs, embeddings)

# 2. 将向量库封装成检索工具（Tool），供 Agent 自主决定何时调用
@tool
def search_long_term_memory(query: str) -> str:
    """当需要回忆用户偏好、公司规定或历史事实时，调用此工具搜索长期记忆。"""
    docs = vectorstore.similarity_search(query, k=2) # 语义检索最相关的2条
    return "\n".join([doc.page_content for doc in docs])

tools = [search_long_term_memory]
llm = ChatOpenAI(model="gpt-4o").bind_tools(tools)

# 3. 定义带记忆检索的 Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的助手。请结合工具检索到的长期记忆来回答用户问题。"),
    MessagesPlaceholder(variable_name="messages"),
])

# 4. 定义 LangGraph 节点
def rag_memory_node(state):
    # 将检索工具作为上下文的一部分交给模型
    chain = prompt | llm
    response = chain.invoke({"messages": state["messages"]})
    return {"messages": [response]}

# 5. 编排并运行（此处省略了 ToolNode 和条件边的完整 ReAct 闭环代码，聚焦记忆逻辑）
# 当用户问“我有什么饮食禁忌吗？”时，LLM 会自动调用 search_long_term_memory 工具
# 从 FAISS 向量库中检索到“用户张三对花生过敏”，并据此回答。
```

------

### 范式三：语义记忆沉淀（基于专业记忆库 Mem0）

**核心逻辑**：单纯的 RAG 检索只是“查书”，真正的智能体需要像人一样“沉淀事实”。**Mem0** 是一个专门用于 Agent 的语义记忆层，它能自动从杂乱的对话中提取出结构化的用户偏好（如“喜欢披萨”），并支持跨会话的增、删、改。

**第三方持久化层**：Mem0（底层通常也依赖向量数据库，但提供了更高级的记忆管理 API）。

```python
from langgraph.graph import StateGraph, START, END
# 假设已安装并配置好 Mem0
from mem0 import Memory 

# 1. 初始化 Mem0 长期记忆层
mem0 = Memory() 
USER_ID = "user_zhangsan"

# 2. 定义 LangGraph 状态
class Mem0State(TypedDict):
    messages: list
    user_id: str

# 3. 定义记忆感知与沉淀节点
def mem0_node(state: Mem0State):
    user_input = state["messages"][-1].content
    user_id = state["user_id"]

    # 【记忆检索】：在回答前，先从 Mem0 中捞取该用户相关的历史事实
    memories = mem0.search(user_input, user_id=user_id)
    memory_context = "\n".join([m["memory"] for m in memories.get('results', [])])
    
    # 构建带记忆的提示词并调用 LLM
    system_prompt = f"你是一个专业助手。已知关于该用户的信息：{memory_context}"
    response = llm.invoke([{"role": "system", "content": system_prompt}] + state["messages"])
    
    # 【记忆沉淀】：异步将本轮对话中产生的新事实存入 Mem0（如用户说“我搬家了”）
    # Mem0 会自动去重、更新，而不是简单堆砌
    mem0.add(state["messages"], user_id=user_id)
    
    return {"messages": [response]}

# 4. 编排图
builder = StateGraph(Mem0State)
builder.add_node("mem0_agent", mem0_node)
builder.add_edge(START, "mem0_agent")
builder.add_edge("mem0_agent", END)
graph = builder.compile()

# 测试：先告诉它“我不喜欢吃香菜”，下次问“推荐个菜”，它就能结合长期记忆避开香菜。
```

------

### ️ 范式四：自定义状态扩展（结构化长期记忆）

**核心逻辑**：并非所有长期记忆都需要存入向量数据库。对于一些关键的结构化信息（如用户的 VIP 等级、主题偏好、访问次数），直接在 LangGraph 的 `State` 中扩展字段，并配合 `Checkpointer` 持久化到数据库是最高效的方式。

**第三方持久化层**：PostgreSQL / Redis（通过 LangGraph 的 Checkpointer 自动管理）。

```python
from typing import Annotated, List
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, add_messages, HumanMessage

# 1. 定义扩展了长期记忆字段的状态
class CustomMemoryState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages] # 短期记忆
    # 下面是自定义的长期记忆字段，Checkpointer 也会自动保存它们
    user_id: str
    theme_preference: str  # 用户的主题偏好（如 dark/light）
    visit_count: int       # 用户的访问次数

# 2. 定义节点：读取并更新长期记忆
def personalized_node(state: CustomMemoryState):
    # 读取长期记忆
    theme = state.get("theme_preference", "浅色")
    count = state.get("visit_count", 0)
    
    # 模拟业务逻辑：访问次数加 1
    new_count = count + 1
    
    response_content = f"欢迎回来！这是你第 {new_count} 次访问。当前系统已为你切换为{theme}模式。"
    
    # 返回更新后的状态（LangGraph 会自动把新次数存回数据库）
    return {
        "messages": [HumanMessage(content=response_content)], # 实际应为 AIMessage
        "visit_count": new_count 
    }

# 3. 编排图并开启持久化
builder = StateGraph(CustomMemoryState)
builder.add_node("personalized", personalized_node)
builder.add_edge(START, "personalized")
builder.add_edge("personalized", END)

# 使用 Checkpointer 确保自定义的 visit_count 等字段也能跨会话保存
memory = InMemorySaver()
app = builder.compile(checkpointer=memory)

# 运行测试
config = {"configurable": {"thread_id": "user_123"}}
# 第一次运行
app.invoke({"messages": [], "user_id": "user_123", "theme_preference": "深色", "visit_count": 0}, config)
# 第二次运行（不传 visit_count，它会从 Checkpointer 中读取上次的 1，并更新为 2）
result = app.invoke({"messages": []}, config)
```

------

### 总结：记忆层四大范式对比

| 记忆范式           | 核心机制                           | 第三方持久化层          | 适用场景                                               |
| ------------------ | ---------------------------------- | ----------------------- | ------------------------------------------------------ |
| **短期记忆**       | `Checkpointer` 持久化 State        | 内存 / PostgreSQL       | 维持当前会话的多轮对话上下文（“刚才说了什么”）         |
| **长期记忆 (RAG)** | 向量检索 (`Similarity Search`)     | FAISS / Milvus / Chroma | 跨会话检索海量非结构化知识、文档、历史经验（“查资料”） |
| **语义记忆沉淀**   | 事实提取与更新 (`Add/Search`)      | Mem0 / Zep              | 动态记录并更新用户偏好、习惯、事实（“记住用户是谁”）   |
| **自定义状态扩展** | 扩展 `State` 字段 + `Checkpointer` | PostgreSQL / Redis      | 存储高频访问的结构化业务数据（如积分、等级、配置）     |

**总结建议**：
在构建 2026 年的企业级 Agent 时，通常是**组合使用**这些范式：
用 **Checkpointer（短期记忆）** 兜底基础对话流；用 **向量数据库（RAG）** 挂载企业知识库；用 **Mem0 或自定义 State** 来维护用户的个性化画像。这样你的 Agent 就能真正做到“既有记性，又有脑子”。

------

