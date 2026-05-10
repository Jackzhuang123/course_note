[TOC]



---

## Pydantic 对象详解：从数据校验到 LLM 结构化输出的桥梁

在 LangChain 和现代 Python 工程中，Pydantic 已经不仅仅是一个数据校验库，它更像是**Python 世界与外部世界（无论是 API 还是大语言模型）之间的通用契约**。

如果说 JSON Schema 是微服务之间交换数据的标准格式，那么 **Pydantic 就是 Python 代码中“带逻辑的 JSON Schema”**。它不仅定义了数据长什么样，还负责确保数据是对的，甚至能自动生成文档给 AI 看。

本文将通过一个完整的 `PlanStep` 实例，深度解析 Pydantic 对象的定义、校验、序列化以及它在 Agent 规划中的核心作用。

------

#### ️ 第一部分：定义“契约”——类与字段

在 LangChain 的规划模式中，我们需要让 LLM 输出结构化的步骤。这第一步，就是用 Pydantic 画出“蓝图”。

```python
from pydantic import BaseModel, Field
from typing import List

class PlanStep(BaseModel):
    step: int = Field(..., description="步骤序号，从1开始")
    action: str = Field(..., min_length=3, description="具体执行动作")
    depends_on: List[int] = Field(default_factory=list, description="依赖的前置步骤序号")
```

这段代码看似简单，实则包含三个层级的工程智慧：

**1. `class PlanStep(BaseModel)`：继承即契约**
当你让一个类继承 `BaseModel` 时，Pydantic 会自动接管这个类的初始化过程。

- **作用**：这相当于在微服务架构中定义了一个 `CreateOrderRequest` 接口。它告诉 LLM：“如果你想告诉我一个计划步骤，必须严格遵守这个格式”。

**2. `Field(...)`：必填项与元数据**

- **`...` (Ellipsis)**：这是 Python 的特殊符号，在这里代表**“必填”**。如果 LLM 返回的 JSON 里漏掉了 `step` 字段，Pydantic 会直接报错，阻止无效数据进入系统。
- **`description`**：**这是给 LLM 看的提示词！** 这一点至关重要。当你把 Pydantic 模型传给 LangChain 时，这些描述会被提取出来，放进 Prompt 里。LLM 正是读了 `"步骤序号，从1开始"` 这句话，才知道该怎么填。

**3. `default_factory=list`：防御性编程**
对于 `depends_on` 这种列表字段，如果不设置默认值，它可能是 `None`。这会导致后续代码遍历时抛出 `TypeError`。使用 `default_factory=list` 确保了即使 LLM 没传这个字段，对象里也会有一个空列表 `[]`，保证了代码的健壮性。

------

#### ️ 第二部分：注入逻辑——自定义校验器

普通的类型检查（如 `int` 或 `str`）往往不够用，我们需要业务逻辑层面的校验。这时就需要用到 `validator`。

```python
from pydantic import validator

# ... 接上面的类定义 ...

    # 自定义校验逻辑
    @validator('step')
    def step_must_be_positive(cls, v):
        if v <= 0: raise ValueError("步骤序号必须为正整数")
        return v
```

**逐行解析：**

1. **`@validator('step')`**：这是一个装饰器，它像一个“监听器”，专门监听 `step` 字段的赋值操作。每当有数据试图写入 `step`，这个函数就会被触发。

2. `def step_must_be_positive(cls, v)`

   ：

   - `v` 代表传入的值（即 LLM 生成的值）。
   - **逻辑**：这里我们强制规定步骤必须大于 0。虽然 `Field(gt=0)` 也能做类似的事，但使用函数可以让你编写极其复杂的逻辑（比如“步骤序号不能重复”）。

3. **`raise ValueError(...)`**：一旦校验失败，抛出异常。在 LangChain 中，这会触发重试机制——系统会告诉 LLM：“你刚才生成的格式不对，请修正后重试”。

------

#### ️ 第三部分：实战演练——从实例化到 Schema 生成

定义好类之后，我们来看看它在实际运行中是如何工作的。

**1️⃣ 创建对象（自动清洗与组装）**

```python
# 1️⃣ 创建对象（自动校验）
step1 = PlanStep(step=1, action="收集需求文档")
print(step1.action)  # 输出: 收集需求文档
```

**发生了什么？**
当你执行这行代码时，Pydantic 在后台完成了一次“安检”：

- **类型转换**：如果你传了字符串 `"1"`，它会自动转成整数 `1`。
- **默认值填充**：你没传 `depends_on`，它自动补上了 `[]`。
- **逻辑校验**：它运行了 `@validator`，确认 `step` 大于 0。
- **结果**：你得到了一个绝对安全、干净的 Python 对象。

**2️⃣ 序列化（Python → JSON）**

```python
# 2️⃣ 序列化
print(step1.model_dump_json())
# 输出: {"step":1, "action":"收集需求文档", "depends_on":[]}
```

注意：在 Pydantic V2 版本中，推荐使用 `.model_dump_json()`（旧版是 `.json()`）。这一步将对象还原为标准的 JSON 字符串，方便存入数据库或通过网络传输。

**3️⃣ 生成 JSON Schema（核心魔法）**

这是 Pydantic 在 Agent 开发中最强大的功能。

```python
# 3️⃣ 生成 JSON Schema（LLM 工具/结构化输出的核心）
import json
print(json.dumps(step1.model_json_schema(), indent=2))
```

**输出结果：**

```json
{
  "title": "PlanStep",
  "type": "object",
  "properties": {
    "step": {
      "title": "Step",
      "description": "步骤序号，从1开始",
      "type": "integer"
    },
    "action": {
      "title": "Action",
      "description": "具体执行动作",
      "minLength": 3,
      "type": "string"
    },
    "depends_on": {
      "title": "Depends On",
      "description": "依赖的前置步骤序号",
      "type": "array",
      "items": {
        "type": "integer"
      }
    }
  },
  "required": [
    "step",
    "action"
  ]
}
```

**为什么这很重要？**
LangChain 不会直接把你的 Python 代码发给 LLM。它会调用 `.model_json_schema()`，把上面这段 JSON 发送给 GPT-4。

- GPT-4 看到 `"type": "integer"`，就知道要返回数字。
- GPT-4 看到 `"description": "..."`，就理解了业务含义。
- GPT-4 看到 `"required"`，就知道哪些字段不能省。

------

#### 总结：Pydantic 在 Agent 中的角色

通过上面的代码和解释，我们可以清晰地看到 Pydantic 对象在 LangChain 系统中的三重身份：

| 阶段       | Pydantic 的角色 | 关键方法/特性                             |
| ---------- | --------------- | ----------------------------------------- |
| **开发期** | **数据契约**    | 定义字段类型、必填项 (`Field(...)`)       |
| **运行期** | **安全网关**    | 自动类型转换、自定义校验 (`validator`)    |
| **交互期** | **翻译官**      | 生成 JSON Schema (`.model_json_schema()`) |

在构建复杂的 Agent 规划系统时，**写好 Pydantic 模型就等于写好了一半的代码**。因为它不仅约束了 Python 代码的逻辑，更通过 Schema 精确地控制了 LLM 的输出行为。

---



## Runnable: LangChain 核心接口详解

LangChain 最核心、最本质的抽象。如果把 Agent 比作一个机器人，那么 **`Runnable` 就是它的“神经系统”和“标准接口”**。

在早期的 LangChain 版本中，组件五花八门，有的叫 `.run()`，有的叫 `.call()`，组合起来非常混乱。为了解决这个问题，LangChain 推出了 `Runnable` 协议（也是 LCEL - LangChain Expression Language 的基础）。

简单来说，**`Runnable` 是一个统一的接口标准**。在 LangChain 的世界里，无论是大模型、提示词、工具，还是你自己写的一个普通函数，只要实现了这个接口，它们就可以像乐高积木一样通过 `|` 符号随意拼接。

下面我将从**核心定义、标准方法、常用实现、以及组合操作符**四个维度为你详解。

------

### 🧬 核心定义：什么是 Runnable？

从代码层面看，`Runnable` 是一个抽象基类（ABC）。它规定了一个“可运行对象”必须具备的能力。

```python
# 简化的 Runnable 接口定义逻辑
class Runnable(Generic[Input, Output], ABC):
    
    @abstractmethod
    def invoke(self, input: Input, config: Optional[RunnableConfig] = None) -> Output:
        """同步执行：接收输入，返回输出"""
        pass

    # ... 还有其他异步、流式等方法
```

**它的核心价值在于“统一”**：

- **Prompt** 是 Runnable：输入字典 `{"topic": "AI"}` → 输出消息列表。
- **Model** 是 Runnable：输入消息列表 → 输出 AI 消息。
- **Parser** 是 Runnable：输入 AI 消息 → 输出字符串/JSON。
- **你的函数** 也可以是 Runnable。

------

### 🛠️ 标准方法：Runnable 的“六脉神剑”

任何一个 `Runnable` 对象（比如 `chain`），都天然支持以下 6 种标准调用方式。这是你在开发中最常打交道的部分。

| 方法类别     | 方法名            | 描述                                     | 典型场景                                 |
| ------------ | ----------------- | ---------------------------------------- | ---------------------------------------- |
| **同步单次** | `.invoke(input)`  | 阻塞式调用，等待结果返回。               | 脚本运行、简单的后端接口。               |
| **异步单次** | `.ainvoke(input)` | 非阻塞调用，基于 `asyncio`。             | 高并发的 Web 服务 (FastAPI)。            |
| **同步批量** | `.batch(inputs)`  | 一次性处理多个输入，内部会自动并行优化。 | 批量处理 Excel 数据、离线评估。          |
| **异步批量** | `.abatch(inputs)` | 异步版本的批量处理。                     | 高性能批量数据处理。                     |
| **同步流式** | `.stream(input)`  | 逐步返回结果（生成器）。                 | **聊天界面**，让用户看到字一个个蹦出来。 |
| **异步流式** | `.astream(input)` | 异步版本的流式输出。                     | 异步框架下的实时聊天。                   |

**代码示例：**

```python
# 假设 chain 是一个 runnable 对象
response = chain.invoke({"question": "你好"})      # 1. 同步调用
chunks = chain.stream({"question": "你好"})        # 2. 流式调用 (用于打字机效果)
results = chain.batch([{"q": "A"}, {"q": "B"}])    # 3. 批量调用
```

------

### 🧩 常用实现：万物皆可 Runnable

除了标准的模型和提示词，LangChain 提供了几个特殊的 `Runnable` 类，用来解决特定的工程问题。

#### 1. RunnableLambda：把普通函数变成积木

这是最常用的技巧。当你想在链中间插入一段自定义逻辑（比如数据清洗、打印日志、简单的数学计算）时，用它。

```python
from langchain_core.runnables import RunnableLambda

def normalize_text(s):
    return s.strip().lower()

# 将普通函数包装成 Runnable
normalizer = RunnableLambda(normalize_text)

# 现在它可以接入管道了
chain = normalizer | llm
```

#### 2. RunnableParallel：并行处理（扇出）

如果你需要同时做两件事（比如既要做情感分析，又要做关键词提取），或者在 RAG 中同时检索多个向量库，用它。

```python
from langchain_core.runnables import RunnableParallel

# 定义两个分支
branch_a = prompt_a | llm
branch_b = prompt_b | llm

# 并行执行
parallel_chain = RunnableParallel({
    "summary": branch_a,
    "keywords": branch_b
})

# 结果是一个字典：{"summary": "...", "keywords": "..."}
result = parallel_chain.invoke(data)
```

#### 3. RunnablePassthrough：透传与赋值

当你需要保留原始输入，或者给输入“贴标签”时使用。常见于 RAG 场景，把用户问题和检索到的文档拼在一起。

```python
from langchain_core.runnables import RunnablePassthrough

# 场景：RAG
# 检索器 retriever 接收问题，返回文档
# RunnablePassthrough() 接收问题，原样返回问题
inputs = {
    "context": retriever, 
    "question": RunnablePassthrough()
}

# 最终 Prompt 会收到一个字典：{"context": "文档内容...", "question": "用户问题..."}
rag_chain = inputs | prompt | llm
```

#### 4. RunnableBranch：条件路由

相当于代码中的 `if-else`。根据输入的内容，决定走哪条路。

```python
from langchain_core.runnables import RunnableBranch

branch = RunnableBranch(
    (lambda x: "代码" in x, code_assistant_chain), # 如果输入包含"代码"，走这条路
    (lambda x: "写作" in x, writer_assistant_chain), # 如果包含"写作"，走这条路
    general_assistant_chain # 默认路径
)
```

------

### ⚡️ 组合操作符：LCEL 的灵魂 `|`

这是 LangChain 最优雅的语法糖。使用管道符 `|` 可以将多个 `Runnable` 串联起来。

**公式：** `chain = A | B | C`

**执行流程：**

1. 调用 `chain.invoke(input)`
2. 数据流向：`input` → **A** → `output_A` → **B** → `output_B` → **C** → `final_output`

**实际案例：构建一个简单的问答链**

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 定义组件 (所有组件都是 Runnable)
prompt = ChatPromptTemplate.from_template("讲个关于{topic}的笑话")
model = ChatOpenAI(model="gpt-4o")
parser = StrOutputParser() # 把 AIMessage 转为纯文本

# 2. 组装管道
chain = prompt | model | parser

# 3. 执行
# 数据流：{"topic": "程序员"} -> Prompt(格式化) -> Model(生成) -> Parser(去壳) -> "为什么程序员总是分不清万圣节和圣诞节？因为 Oct 31 == Dec 25"
result = chain.invoke({"topic": "程序员"})
print(result)
```

### 📌 总结

**Runnable** 不仅仅是一个接口，它是 LangChain 的**骨架**。

- **对于开发者**：你只需要记住 `.invoke()` 和 `|` 操作符，就能搞定 90% 的工作。
- **对于架构**：它让 LangChain 具备了极强的扩展性。你可以把一个复杂的 Agent 看作一个巨大的 `Runnable`，也可以把一个简单的函数包装成一个 `Runnable`，它们在系统中是平等的。

---



## langchain LCEL 详解与实例

LCEL（LangChain Expression Language）是 LangChain 的灵魂，也是你在 2026 年开发 AI 应用必须掌握的核心范式。

简单来说，**LCEL 是一种声明式的编程语言风格**。它允许你像搭积木一样，通过管道符 `|` 将各种组件（Prompt、Model、Parser、Tools）连接起来，而无需关心底层的调用细节。

在 LCEL 出现之前，我们需要写层层嵌套的代码（回调地狱）；而在 LCEL 时代，我们只需要画一条“流水线”。

------

### 🚀 为什么你需要 LCEL？

在深入代码之前，先看一个对比，你就能明白为什么 LCEL 是必选项：

- **❌ 传统写法 (命令式/嵌套地狱):**

  ```python
  # 难以阅读，难以调试，数据流向不直观
  prompt_val = prompt.invoke({"topic": "AI"})
  llm_response = llm.invoke(prompt_val)
  result = parser.invoke(llm_response)
  ```

- **✅ LCEL 写法 (声明式/管道流):**

  ```python
  # 清晰直观，类似 Unix 管道，自动支持流式/异步/批量
  chain = prompt | llm | parser
  result = chain.invoke({"topic": "AI"})
  ```

------

### 🛠️ LCEL 核心组件详解

LCEL 的基石是 **`Runnable` 接口**。任何实现了该接口的对象（包括 Prompt、Model、甚至普通函数）都可以放入管道中。

#### 1. 基础三件套

这是最标准的流水线：

- **Input -> Prompt:** 接收字典输入，输出格式化后的 Prompt。
- **Prompt -> Model:** 接收 Prompt，输出 `AIMessage`。
- **Model -> Parser:** 接收 `AIMessage`，输出 Python 原生对象（String, JSON, Dict）。

#### 2. 进阶操作符 (逻辑控制)

LCEL 提供了特殊的 Runnable 类来处理复杂逻辑：

- `RunnableParallel` (并行处理)

  :

  - **作用**：同时执行多个任务（扇出），或者在 RAG 中同时获取“检索结果”和“原始问题”。
  - **场景**：RAG 组装上下文、多路召回。

- `RunnableLambda` (自定义函数)

  :

  - **作用**：将你写的普通 Python 函数包装成 Runnable，使其能接入管道。
  - **场景**：数据清洗、格式转换、简单的业务逻辑判断。

- `RunnableBranch` (条件路由)

  :

  - **作用**：相当于 `if-else`。根据输入内容决定走哪条支路。
  - **场景**：意图识别后分流（如：查天气走 A 路，写代码走 B 路）。

- `RunnablePassthrough` (透传)

  :

  - **作用**：原封不动地传递数据。
  - **场景**：常与 `RunnableParallel` 配合，保留原始输入供后续使用。

------

### 💻 实战实例详解

为了让你彻底掌握，我准备了三个从入门到进阶的完整代码示例。

#### 实例 1：基础流水线 (RAG 的核心模式)

这个例子展示了如何使用 `RunnableParallel` 来组装 RAG 的上下文。这是生产环境中最常见的写法。

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# 1. 模拟一个简单的检索器 (Retriever)
# 实际场景中这里会连接向量数据库
def mock_retriever(query):
    return f"关于 {query} 的相关文档片段..."

# 2. 定义组件
prompt = ChatPromptTemplate.from_template("""
基于以下信息回答问题:
{context}

问题: {question}
""")
model = ChatOpenAI(model="gpt-4o", temperature=0)
parser = StrOutputParser()

# 3. 构建 LCEL 链 (核心部分)
# 这里的逻辑是：
# 输入 {"question": "..."} 
# -> 并行执行: 检索 context, 并透传 question
# -> 填入 Prompt
# -> 发送给 Model
# -> 解析为字符串
rag_chain = (
    RunnableParallel({
        "context": mock_retriever,      # 键值对形式：key 是变量名，value 是 Runnable
        "question": RunnablePassthrough() # 保持原始问题不变
    })
    | prompt
    | model
    | parser
)

# 4. 调用
response = rag_chain.invoke("量子力学是什么？")
print(response)
```

**逐行解析：**

- `RunnableParallel({...})`: 这是一个字典映射。它接收输入（比如 `"量子力学是什么？"`），然后同时执行里面的任务。
- `"context": mock_retriever`: 把输入传给检索器，得到的结果赋值给变量 `context`。
- `"question": RunnablePassthrough()`: 把输入原样返回，赋值给变量 `question`。
- `| prompt`: 此时，数据已经变成了 `{"context": "...", "question": "..."}`，正好匹配 Prompt 模板需要的变量。

#### 实例 2：集成自定义逻辑 (RunnableLambda)

当你需要对模型输出做二次处理（比如提取关键词、计算分数）时，不需要跳出链条。

```python
from langchain_core.runnables import RunnableLambda

# 1. 定义一个普通函数
def count_words(text):
    # 假设我们要统计字数并附加到结果后面
    word_count = len(text.split())
    return f"{text}\n\n(字数统计: {word_count})"

# 2. 包装成 Lambda
counter = RunnableLambda(count_words)

# 3. 接入链条
chain = prompt | model | StrOutputParser() | counter

result = chain.invoke({"topic": "苹果"})
print(result)
```

**逐行解析：**

- `RunnableLambda(count_words)`: 将普通的 Python 函数适配为 LCEL 组件。
- `| counter`: 放在 `StrOutputParser()` 之后，意味着它接收的是纯文本，处理后继续向下传递。

#### 实例 3：流式输出 (Stream) —— 提升用户体验的关键

LCEL 最大的优势之一是**开箱即用的流式支持**。你不需要重写任何逻辑，只需改变调用方式。

```python
# 沿用上面的 rag_chain 或任意 chain

# 使用 .stream() 方法
for chunk in rag_chain.stream("相对论是谁发明的？"):
    # print(chunk, end="", flush=True) # 实时打印每个字符
    print(f"收到片段: {chunk}") 
```

**原理：**
因为 `ChatOpenAI` 底层支持流式传输，LCEL 的管道会自动感知并将这种流式能力传递给整个 `chain`。当你调用 `chain.stream()` 时，数据会像水流一样，产生一点就输送一点，极大地降低了首字延迟。

------

### 📊 总结：LCEL 的方法速查表

在 LCEL 中，所有的链（Chain）本质上都是一个 `Runnable` 对象。你可以对它使用以下标准方法：

| 方法                  | 描述         | 适用场景                        |
| --------------------- | ------------ | ------------------------------- |
| **`.invoke(input)`**  | 同步单次调用 | 脚本、简单的后端请求            |
| **`.batch(inputs)`**  | 同步批量调用 | 离线数据处理，自动并发优化      |
| **`.stream(input)`**  | 同步流式调用 | **聊天机器人界面** (打字机效果) |
| **`.ainvoke(input)`** | 异步单次调用 | FastAPI 等异步 Web 框架         |
| **`.astream(input)`** | 异步流式调用 | 高并发异步聊天服务              |

**一句话总结：**
LCEL 让你从“如何调用 API”的命令式思维，转变为“数据如何流动”的声明式思维。掌握了 `|` 操作符和 `RunnableParallel`，你就掌握了构建复杂 Agent 系统的钥匙。

---



## LangChain 核心对象详解

结合我们之前深入探讨的 Agentic Loop、LangGraph 以及各种规划模式，LangChain 的核心对象可以非常清晰地划分为**基础构建块**和**Agent 编排层**两大板块。

这里是一份极简的核心对象速览表，帮你快速串联起整个知识体系：

### 🧱 基础构建块（积木零件）

| 核心对象               | 核心作用         | 关键说明                                                     |
| ---------------------- | ---------------- | ------------------------------------------------------------ |
| **ChatModel**          | 统一的推理引擎   | 封装了 GPT-4o、Claude 等各种模型，提供统一的 `invoke` / `stream` 调用接口。 |
| **ChatPromptTemplate** | 提示词模板       | 负责把系统指令、用户输入、历史消息组装成模型能理解的标准化消息列表。 |
| **Messages**           | 上下文的标准容器 | 包含 `SystemMessage`（系统设定）、`HumanMessage`（用户输入）、`AIMessage`（AI回复），是 Agent 的“短期记忆”载体。 |
| **Tool**               | 扩展行动能力     | 被包装好的 Python 函数或 API。通过 `@tool` 装饰器定义，让 Agent 能调用外部世界（如搜索、查天气）。 |
| **LCEL (`              | `)**             | 管道操作符                                                   |

### 🤖 Agent 编排层（LangGraph 核心）

| 核心对象         | 核心作用       | 关键说明                                                     |
| ---------------- | -------------- | ------------------------------------------------------------ |
| **State**        | 全局共享内存   | 一个 TypedDict 字典，定义了 Agent 运行时的所有状态（如对话历史、任务进度）。所有节点都只能读取和修改它。 |
| **StateGraph**   | 编排画布       | Agent 的骨架。负责把各个节点（Nodes）和流转规则（Edges）组装成一张可执行的流程图。 |
| **Node**         | 干活的单元     | 一个普通的 Python 函数（如 `call_model` 或 `tool_node`），负责执行具体的推理或行动逻辑。 |
| **Edge**         | 流转的规则     | 决定流程怎么走。分为**普通边**（A做完必做B）和**条件边**（根据结果决定做B还是做C）。 |
| **Checkpointer** | 记忆与暂停系统 | 负责把 `State` 存进数据库。它让 Agent 拥有了跨轮次的**短期记忆**，也是实现**人类介入（Interrupt）**的基础。 |

### 💡 它们是如何协作的？

如果把开发一个 Agent 比作**拍一部电影**：

- **ChatModel** 是**主演**（负责思考和表演）。
- **Tool** 是**道具**（主演需要用到外部物品）。
- **ChatPromptTemplate** 和 **Messages** 是**剧本**（告诉主演该说什么、记得之前的剧情）。
- **StateGraph** 是**导演**，它通过 **Nodes**（具体场景）和 **Edges**（转场逻辑）来指挥整部戏的流程。
- **Checkpointer** 是**场记**，负责记录每一场戏的进度，确保随时可以喊“卡”（中断）并在之后完美接戏（恢复）。

掌握了这 10 个核心对象，你就已经具备了在 2026 年驾驭 LangChain 和 LangGraph 开发复杂 Agent 应用的完整能力。

------

## 模型层（Model Layer核心对象解析

模型层（Model Layer）是 LangChain 架构的基石，也是你与各种大语言模型（LLM）交互的统一接口。

在 2026 年的开发实践中，我们强烈推荐使用 **Chat Model**，因为它支持多轮对话和角色区分（System/User/Assistant），完美契合现代 Agent 的需求。相比之下，传统的纯文本补全模型（Text Completion / Legacy LLM）已逐渐退出历史舞台。

下面我将从**核心概念、初始化方式、调用方法、以及实战代码**四个维度为你详解。

------

### 🧠 核心概念：为什么是 Chat Model？

LangChain 将模型抽象为两大基类，理解它们的区别至关重要：

| 特性         | **Chat Model (推荐)**               | **Legacy LLM (不推荐)**           |
| ------------ | ----------------------------------- | --------------------------------- |
| **输入格式** | **消息列表** (`[System, User, AI]`) | **纯字符串** (`"你好..."`)        |
| **核心能力** | 理解上下文、角色扮演、多轮对话      | 简单的文本接龙（填空题）          |
| **代表模型** | GPT-4o, Claude 3.5, Gemini 1.5      | GPT-3 (Davinci), 早期文风迁移模型 |
| **适用场景** | **所有现代 Agent、对话系统、RAG**   | 遗留系统维护、极简单的单步任务    |

**结论**：除非你有特殊需求，否则请始终使用 `BaseChatModel` 及其子类。

------

### 🛠️ 核心对象与初始化

在 LangChain v1.0+ 中，初始化模型有了统一且优雅的方式。

#### 1. 统一初始化：`init_chat_model`

这是官方推荐的“万能钥匙”。它屏蔽了不同厂商（OpenAI, Anthropic, Google）的差异，让你用一套参数跑遍全球模型。

```python
from langchain.chat_models import init_chat_model

# 基础用法：自动识别提供商
llm = init_chat_model("gpt-4o") 

# 指定提供商（更稳健）
llm = init_chat_model(
    "claude-sonnet-4", 
    model_provider="anthropic",
    temperature=0.7,      # 控制随机性
    max_tokens=1000,      # 输出长度限制
    timeout=30            # 超时设置
)
```

#### 2. 专用类初始化

如果你需要特定厂商的高级功能（如 OpenAI 的视觉能力或 JSON Mode），可以直接使用专用类：

- `ChatOpenAI`: 适配 OpenAI API（兼容 Azure, DeepSeek 等）。
- `ChatAnthropic`: 适配 Anthropic Claude 系列。
- `ChatGoogleGenerativeAI`: 适配 Google Gemini 系列。
- `ChatOllama`: 适配本地部署的 Ollama 模型。

------

### ⚙️ 核心调用方法

所有的 Chat Model 都继承了 `Runnable` 接口，因此它们天然支持以下标准方法：

- **`.invoke(messages)`**: 同步单次调用，返回 `AIMessage`。
- **`.stream(messages)`**: 流式调用，逐步返回 Token（用于打字机效果）。
- **`.batch(messages_list)`**: 批量处理，内部自动并发优化。
- **`.ainvoke(messages)`**: 异步调用，用于高并发 Web 服务。

------

### 💻 实战实例详解

以下代码展示了从基础对话到高级特性的完整流程。

#### 实例 1：基础对话与消息类型

这是最基础的用法，展示了如何构建符合人类直觉的对话结构。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# 1. 初始化模型
model = init_chat_model("gpt-4o-mini")

# 2. 构建消息列表 (模拟多轮对话)
messages = [
    SystemMessage("你是一个乐于助人的数学助手。"), # 设定人设
    HumanMessage("1 + 1 等于几？"),              # 用户提问
    AIMessage("1 + 1 等于 2。"),                 # (可选) 预设的历史回答
    HumanMessage("那 2 + 2 呢？")                # 追问
]

# 3. 调用模型
response = model.invoke(messages)

# 4. 获取内容
print(response.content) 
# 输出: "2 + 2 等于 4。"
```

**逐行解析：**

- `SystemMessage`: 这里的指令会被模型视为“最高宪法”，决定了它的行为模式。
- `HumanMessage`: 用户的真实输入。
- `model.invoke()`: 将整个对话历史发给模型，模型基于上下文生成回复。

#### 实例 2：流式调用 (Stream)

为了提升用户体验，我们必须让 AI 的回答像打字一样实时显示。

```python
# 假设 model 已经初始化
question = "写一首关于春天的短诗。"

print(f"🤖 AI: ", end="", flush=True)

# 核心代码：.stream()
for chunk in model.stream(question):
    # chunk 是一个 AIMessageChunk 对象
    print(chunk.content, end="", flush=True)

print("\n\n✨ 生成完毕。")
```

**关键点：** `model.stream()` 接收字符串时会自动将其视为单轮 HumanMessage。如果是多轮对话，请传入消息列表。

#### 实例 3：结构化输出 (Structured Output)

这是 2026 年开发中最常用的技巧之一。通过 Pydantic，强制模型输出 JSON 格式的数据，而不是自由文本。

```python
from pydantic import BaseModel, Field

# 1. 定义输出结构
class PersonInfo(BaseModel):
    name: str = Field(description="人物姓名")
    age: int = Field(description="人物年龄")
    city: str = Field(description="居住城市")

# 2. 包装模型
# with_structured_output 会自动处理 Prompt 工程和结果解析
structured_model = model.with_structured_output(PersonInfo)

# 3. 调用
result = structured_model.invoke("我叫张三，今年25岁，住在上海。")

# 4. 直接使用 Python 对象
print(type(result))       # <class '__main__.PersonInfo'>
print(result.name)        # "张三"
print(result.age + 1)     # 26 (直接进行数学运算)
```

**核心价值：** 这一步彻底解决了“模型输出不可控”的问题，让你能像调用传统 API 一样调用大模型。

#### 实例 4：工具绑定 (Bind Tools)

这是构建 Agent 的第一步。我们将外部函数“挂载”到模型上，让模型知道它可以使用这些工具。

```python
from langchain_core.tools import tool

# 1. 定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气"""
    return f"{city} 现在是晴天，25度。"

# 2. 绑定工具到模型
# 注意：这里不是直接执行，而是告诉模型“你有这个能力”
model_with_tools = model.bind_tools([get_weather])

# 3. 触发决策
response = model_with_tools.invoke("北京今天天气怎么样？")

# 4. 检查意图
if response.tool_calls:
    print("🛠️ 模型决定调用工具:")
    for tc in response.tool_calls:
        print(f"工具名: {tc['name']}")  # get_weather
        print(f"参数: {tc['args']}")   # {'city': '北京'}
else:
    print("💬 模型直接回答了:", response.content)
```

**关键点：** `bind_tools` 只是赋予了模型“思考是否调用工具”的能力，真正的执行逻辑（即拿到结果后怎么办）通常需要配合 LangGraph 或 AgentExecutor 来完成。

------

### 📌 总结：模型层速查表

| 核心对象                     | 作用                    | 关键方法/属性                                |
| ---------------------------- | ----------------------- | -------------------------------------------- |
| **`ChatModel`**              | 统一的对话模型接口      | `.invoke()`, `.stream()`                     |
| **`init_chat_model`**        | 跨厂商的模型工厂        | `model="gpt-4o"`, `temperature=0.7`          |
| **`with_structured_output`** | 强制 JSON/Pydantic 输出 | 返回强类型 Python 对象                       |
| **`bind_tools`**             | 赋予模型使用工具的能力  | 返回包含 `tool_calls` 的 `AIMessage`         |
| **`Messages`**               | 对话数据的载体          | `SystemMessage`, `HumanMessage`, `AIMessage` |

掌握了模型层，你就拥有了与 Intelligence 对话的能力。接下来，你需要做的就是通过 Prompt 层去引导它，通过工具层去扩展它。

---



## 提示词层（Prompt Layer）核心对象解析

提示词层（Prompt Layer）是 LangChain 架构中承上启下的关键环节。它的作用是将**用户的原始输入**、**系统的预设指令**以及**上下文信息**，组装成模型能够理解的标准化格式。

在 2026 年的开发实践中，我们几乎只使用 **`ChatPromptTemplate`**，因为现代大模型（如 GPT-4o, Claude 3.5）都是基于对话训练的。传统的 `PromptTemplate`（纯文本模板）仅用于极少数特殊场景。

下面我将从**核心对象**、**关键组件**、**实战实例**三个维度为你详解。

------

### 🧠 核心概念：为什么是 Chat Prompt？

LangChain 将提示词抽象为两大基类，理解它们的区别至关重要：

| 特性         | **ChatPromptTemplate (推荐)**           | **PromptTemplate (不推荐)** |
| ------------ | --------------------------------------- | --------------------------- |
| **输出格式** | **消息列表** (`[System, User, AI]`)     | **纯字符串** (`"你好..."`)  |
| **核心能力** | 支持多轮对话、角色区分、历史记忆        | 简单的字符串拼接/格式化     |
| **适用模型** | **所有现代 Chat Model** (GPT-4, Claude) | 早期 Text Completion 模型   |
| **适用场景** | **Agent、RAG、对话系统**                | 简单的文本摘要、旧版兼容    |

**结论**：除非你在处理遗留代码，否则请始终使用 `ChatPromptTemplate`。

------

### 🛠️ 核心对象与组件

#### 1. `ChatPromptTemplate`

这是提示词层的“总指挥”。它定义了一个消息列表的模板，决定了模型会看到什么样的对话结构。

- **作用**：将变量填充到特定的消息角色中。
- **常用方法**：`.from_messages([...])`。

#### 2. 消息占位符与类型

在 `ChatPromptTemplate` 内部，我们通常混合使用以下几种元素：

- **`("system", "...")`**: 系统指令。设定 AI 的人设、行为准则和任务目标。这是 Prompt 的灵魂。
- **`("human", "...")`**: 用户输入。包含动态变量，如 `{question}`。
- **`MessagesPlaceholder`**: **这是 Agent 的核心**。它是一个“坑”，用于在固定的模板中动态插入不断增长的对话历史（`chat_history`）或工具调用的中间结果（`agent_scratchpad`）。

------

### 💻 实战实例详解

以下代码展示了从基础模板到高级动态上下文的完整流程。

#### 实例 1：基础对话模板

这是最标准的用法，展示了如何将用户输入包装进系统指令中。

```python
from langchain_core.prompts import ChatPromptTemplate

# 1. 定义模板
# 使用 from_messages 方法，接收一个元组列表
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的翻译助手，擅长将中文翻译成{target_lang}。"),
    ("human", "请翻译以下内容：{user_input}")
])

# 2. 填充变量 (Invoke)
# 这里的字典键名必须与模板中的 {变量名} 对应
messages = prompt.invoke({
    "target_lang": "英文", 
    "user_input": "今天天气真不错，适合去公园野餐。"
})

# 3. 查看生成的消息列表
print(messages.to_messages())
# 输出:
# [SystemMessage(content='...翻译成英文。'), 
#  HumanMessage(content='请翻译以下内容：今天天气真不错...')]
```

**逐行解析：**

- `("system", ...)`: 这里定义了 AI 的基调。注意 `{target_lang}` 是一个变量，可以在每次调用时改变。
- `.invoke({...})`: 这一步执行了“格式化”操作，将字典中的值填入模板，生成了真正的消息对象列表。

#### 实例 2：带历史记忆的对话 (MessagesPlaceholder)

这是构建多轮对话 Agent 的关键。我们需要让模型“记得”之前说过什么。

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# 1. 定义带占位符的模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的助手。请记住我们的对话历史。"),
    # 这里是关键：预留一个位置给历史消息
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# 2. 模拟历史对话
history = [
    HumanMessage("我叫张三。"),
    AIMessage("你好张三！很高兴认识你。"),
    HumanMessage("我喜欢吃川菜。"),
    AIMessage("好的，我记住了你喜欢川菜。")
]

# 3. 生成最终 Prompt
# 注意：chat_history 的值必须是消息列表
messages = prompt.invoke({
    "chat_history": history,
    "input": "我叫什么名字？我喜欢吃什么？"
})

# 4. 查看结果
# 此时 messages 包含了：系统指令 + 4条历史记录 + 当前问题
print(messages.to_messages())
```

**核心价值：**
`MessagesPlaceholder` 就像一个“传送门”。无论你的 `history` 列表有多长，它都会被原封不动地塞进系统指令和当前问题之间，保证了上下文的连贯性。

#### 实例 3：Few-Shot Prompting (少样本提示)

当任务比较复杂时，光靠指令（System Message）可能不够，你需要给模型几个“示例”（Examples），让它照猫画虎。

```python
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

# 1. 准备示例数据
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

# 3. 定义少样本模板
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 4. 组合主模板
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个分类助手，请将输入归类。"),
    few_shot_prompt,  # 在这里插入示例
    ("human", "输入：{input}\n输出：")
])

# 5. 调用
messages = final_prompt.invoke({"input": "三文鱼"})
print(messages.to_string())
```

**输出效果：**

```text
System: 你是一个分类助手...
Human: 输入：苹果
AI: 输出：水果
Human: 输入：胡萝卜
AI: 输出：蔬菜
...
Human: 输入：三文鱼
Output:
```

**关键点：**
Few-Shot 模板会自动把 `examples` 列表里的内容展开，插入到主模板中。这比手动拼接字符串要优雅得多，也更容易维护。

------

### 📌 总结：提示词层速查表

| 核心对象                               | 作用                       | 关键参数/方法                          |
| -------------------------------------- | -------------------------- | -------------------------------------- |
| **`ChatPromptTemplate`**               | 定义对话结构的主模板       | `.from_messages([...])`                |
| **`MessagesPlaceholder`**              | 动态插入历史消息或中间状态 | `variable_name="chat_history"`         |
| **`FewShotChatMessagePromptTemplate`** | 自动插入示例，引导模型     | `examples=[...]`, `example_prompt=...` |
| **`System/Human/AIMessage`**           | 具体的消息载体             | `content="..."`                        |

掌握了提示词层，你就掌握了如何“调教”大模型。一个好的 Prompt 模板，能让模型的表现从“人工智障”瞬间提升到“行业专家”。

---



## 工具层（Tool Layer）核心对象解析

工具层（Tool Layer）是 LangChain 赋予大模型“手脚”的关键环节。如果说 Prompt 是大脑的思维方式，Model 是大脑本身，那么 **Tools 就是大脑与外部世界交互的接口**。

通过工具层，Agent 不再局限于文本生成，而是可以**搜索网络、查询数据库、执行代码、调用 API**。

在 2026 年的开发实践中，工具的定义已经非常标准化。下面我将从**核心对象**、**定义方式**、**高级配置**以及**实战实例**四个维度为你详解。

------

### 🧠 核心概念：什么是 Tool？

在 LangChain 中，一个 `Tool` 本质上是一个被包装过的 **Python 函数**。

它不仅仅包含可执行的代码，还包含了**元数据**（Metadata），这些元数据是给 LLM 看的“说明书”，告诉模型：

1. **我是谁**（Name）：我的名字是什么？
2. **我能干什么**（Description）：我什么时候应该被调用？
3. **怎么使用我**（Args Schema）：你需要提供什么参数？

------

### 🛠️ 核心对象与定义方式

#### 1. `@tool` 装饰器 (最推荐)

这是最简单、最常用的定义方式。你只需要写一个标准的 Python 函数，加上类型注解和文档字符串（Docstring），LangChain 会自动将其转换为工具。

- 关键点

  ：

  - **Type Hints (类型注解)**：必须写！例如 `city: str`。LLM 依赖它来生成参数 Schema。
  - **Docstring (文档字符串)**：必须写！这是 LLM 理解工具用途的唯一依据。

#### 2. `BaseTool` 类 (进阶)

如果你需要定义一个有状态的类（比如需要维护数据库连接池），或者需要自定义复杂的逻辑，可以继承 `BaseTool` 类并实现 `_run` 方法。

------

### 💻 实战实例详解

以下代码展示了从基础工具到复杂参数工具的完整流程。

#### 实例 1：基础工具 (`@tool`)

这是最常见的场景：定义一个简单的查询或计算工具。

```python
from langchain_core.tools import tool

# 1. 定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的实时天气信息。
    
    Args:
        city: 城市名称，例如 '北京', 'Shanghai'。
        
    Returns:
        包含天气状况的字符串。
    """
    # 模拟 API 调用
    weather_data = {
        "北京": "晴，25°C",
        "上海": "多云，28°C",
        "伦敦": "小雨，15°C"
    }
    return weather_data.get(city, f"未找到 {city} 的天气数据")

# 2. 查看工具的元数据 (给 LLM 看的部分)
print(f"工具名称: {get_weather.name}")
print(f"工具描述: {get_weather.description}")
print(f"参数结构: {get_weather.args}")

# 3. 直接调用 (测试用)
result = get_weather.invoke("北京")
print(f"执行结果: {result}")
```

**输出解析：**

- `name`: 自动从函数名提取为 `get_weather`。
- `description`: 自动从 Docstring 提取。**注意**：一定要在描述里写清楚“何时使用此工具”。
- `args`: 自动根据 `city: str` 生成为 `{'city': {'title': 'City', 'type': 'string'}}`。

#### 实例 2：自定义名称与描述

有时候函数名不符合命名规范（比如想用 `search-web`），或者默认的描述不够清晰，你可以手动覆盖。

```python
from langchain_core.tools import tool

@tool("web_search", return_direct=True)
def search_the_internet(query: str) -> str:
    """在互联网上搜索最新信息。
    
    当用户询问新闻、时事、或者模型知识库之外的信息时使用此工具。
    """
    return f"搜索结果：关于 '{query}' 的最新资讯..."

# 关键点解析
# 1. "web_search": 强制指定工具名为 web_search，即使函数名叫 search_the_internet
# 2. return_direct=True: 这是一个高级选项。
#    设为 True 后，工具返回的结果会直接作为最终答案返回给用户，不再经过 LLM 二次处理。
#    适用于简单的计算器、时间查询等确定性极高的工具。
```

#### 实例 3：复杂参数工具 (Pydantic)

当你的工具需要多个参数，或者参数有复杂的约束（比如枚举值、必填项）时，单纯靠函数签名可能不够，这时需要引入 Pydantic。

```python
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Literal

# 1. 定义参数结构
class WeatherInput(BaseModel):
    location: str = Field(description="城市名称，如 'Beijing', 'New York'")
    unit: Literal["celsius", "fahrenheit"] = Field(
        default="celsius", 
        description="温度单位：'celsius' 表示摄氏度，'fahrenheit' 表示华氏度"
    )

# 2. 将结构绑定到工具
@tool(args_schema=WeatherInput)
def get_detailed_weather(location: str, unit: str = "celsius") -> str:
    """获取详细的天气数据，包括温度、湿度和风速。"""
    return f"{location} 的天气：20°{unit[0].upper()}, 湿度 45%, 风速 10km/h"

# 测试调用
# LLM 会根据 WeatherInput 的定义，准确地传递两个参数
result = get_detailed_weather.invoke({"location": "Tokyo", "unit": "celsius"})
print(result)
```

**核心价值：**
使用 Pydantic 可以让 LLM 极其精准地理解参数格式，特别是当参数是布尔值、枚举类型（Literal）或者嵌套对象时，这是生产环境的标准做法。

#### 实例 4：将工具集成到 Agent

定义了工具只是第一步，关键在于让 Agent 能够使用它。

```python
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

# 1. 准备工具列表
tools = [get_weather, get_detailed_weather]

# 2. 初始化模型并绑定工具
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 3. 创建 Agent (使用 LangGraph 的预构建 React Agent)
# 这一步实际上是将工具的 Schema 注入到了 System Prompt 中
agent_executor = create_react_agent(llm, tools)

# 4. 测试 Agent
# 用户提问
response = agent_executor.invoke({"messages": })

# Agent 的思考过程（简略版）：
# 1. 思考：用户问北京的天气，我需要调用 get_weather。
# 2. 行动：调用 get_weather(city="北京")。
# 3. 观察：收到结果 "晴，25°C"。
# 4. 思考：根据 25°C 的天气，建议穿薄衬衫。
# 5. 回答：北京现在是晴天，25°C，建议穿着舒适的薄衬衫。
print(response["messages"][-1].content)
```

------

### 📌 总结：工具层速查表

| 核心对象            | 作用                 | 关键要素                            |
| ------------------- | -------------------- | ----------------------------------- |
| **`@tool`**         | 快速将函数转换为工具 | **Type Hints**, **Docstring**       |
| **`BaseTool`**      | 自定义类级别的工具   | 继承并实现 `_run`                   |
| **`Pydantic`**      | 定义复杂的参数结构   | `Field`, `BaseModel`, `Literal`     |
| **`name`**          | 工具的唯一标识       | 建议使用 snake_case，如 `search_db` |
| **`description`**   | 指导 LLM 何时调用    | 必须详细说明使用场景                |
| **`return_direct`** | 控制是否直接返回结果 | `True` 跳过 LLM 后处理，节省 Token  |

掌握了工具层，你就赋予了 AI 改变现实的能力。记住，**工具的 Docstring 写得越好，Agent 调用的准确率就越高**。

---



## langchain 编排层解析 - **有向图（Graph）**和**状态机（State Machine）**，短期记忆层 

这是 LangChain 架构中最“硬核”的部分，也是从简单的脚本迈向复杂 Agent 系统的分水岭。

在 2026 年的开发语境下，**编排层（Orchestration Layer）**的核心就是 **LangGraph**。它不再使用线性的 Chain（链），而是采用 **有向图（Graph）**和**状态机（State Machine）**的思想。

同时，我们将深入剖析**短期记忆（Short-term Memory）**。在 LangGraph 中，短期记忆不再是外挂的组件，而是内建于图的 `State` 之中。

下面我将结合**理论概念**与**代码实战**为你详解。

------

### 🧠 核心概念：状态与状态机

#### 1. 什么是 State (状态)？

想象你在玩电子游戏，**State 就是你的“存档”**。它记录了当前关卡的所有关键信息：

- **消息列表**：你和 AI 说了什么（对话历史）。
- **变量**：当前的任务进度、用户偏好等。
- **元数据**：重试次数、当前步骤等。

在 LangGraph 中，State 是一个**全局共享的记忆本**，所有节点（Node）都只能读取和修改这个 State，而不能直接互相传值。

#### 2. 什么是 State Graph (状态图)？

这是编排层的骨架。它定义了工作的流程：

- **Nodes (节点)**：干活的单元（如：调用 LLM、调用工具、人工审核）。

- Edges (边)

  ：流转的规则。

  - **普通边**：A 做完一定做 B。
  - **条件边**：A 做完后，根据结果决定是做 B 还是做 C（路由）。

#### 3. Checkpointer (检查点/持久化)

这是短期记忆的**物理载体**。它负责把 `State` 存进数据库（SQLite, Postgres, Redis）。

- **作用**：当你传入 `thread_id` 时，Checkpointer 会自动加载上次的 State，让 Agent “记起”之前的对话。这就是**短期记忆**的实现原理。

------

### 🛠️ 核心对象详解

| 核心对象                | 作用                               | 类比                                          |
| ----------------------- | ---------------------------------- | --------------------------------------------- |
| **`State` (TypedDict)** | 定义数据结构，所有节点共享         | **游戏存档**                                  |
| **`StateGraph`**        | 定义工作流的拓扑结构               | **游戏地图**                                  |
| **`Node`**              | 执行具体逻辑的函数                 | **关卡/任务点**                               |
| **`Edge`**              | 定义节点间的跳转逻辑               | **道路/传送门**                               |
| **`Checkpointer`**      | 负责状态的读写与持久化             | **自动存档系统**                              |
| **`Reducer`**           | 定义状态如何更新（如追加 vs 覆盖） | **存档规则** (是“追加新剧情”还是“覆盖旧存档”) |

------

### 💻 实战实例：构建带短期记忆的 ReAct Agent

我们将用 LangGraph 从零手写一个最简单的 Agent 循环：**思考 -> 行动 -> 观察 -> 回答**。这个过程天然包含了短期记忆（维护消息历史）。

#### 第一步：定义 State (短期记忆的容器)

```python
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage, add_messages

# 定义 State 的结构
class AgentState(TypedDict):
    # messages 是一个消息列表
    # Annotated[..., add_messages] 是关键！它是一个 Reducer
    # 意思是：当节点返回新的 messages 时，不要覆盖旧的，而是追加进去
    messages: Annotated[List[BaseMessage], add_messages]
```

**解析**：
这里的 `add_messages` 就是短期记忆的核心机制。它保证了无论经过多少个节点，所有的对话历史都会被完整地保存在 `State['messages']` 中。

#### 第二步：定义节点 (Nodes)

我们需要两个核心节点：一个是“大脑”（决策），一个是“手脚”（执行）。

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

# 1. 初始化工具
@tool
def get_weather(city: str):
    """获取天气"""
    return f"{city} 是晴天"

tools = [get_weather]

# 2. 初始化模型
llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm_with_tools = llm.bind_tools(tools)

# 3. 定义决策节点 (大脑)
def call_model(state: AgentState):
    # 读取 State 中的历史消息
    messages = state['messages']
    # 调用模型
    response = llm_with_tools.invoke(messages)
    # 返回更新后的消息（这一步会触发 Reducer 追加消息）
    return {"messages": [response]}

# 4. 定义行动节点 (手脚)
# LangGraph 提供了现成的 ToolNode，专门用来执行工具调用
action_node = ToolNode(tools)
```

#### 第三步：构建图 (Graph) 与 路由

这里我们定义流程：先问模型，如果模型想调工具，就去执行；执行完再回来问模型。

```python
from langgraph.graph import StateGraph, START, END

# 1. 初始化图
builder = StateGraph(AgentState)

# 2. 添加节点
builder.add_node("model", call_model)
builder.add_node("action", action_node)

# 3. 设置入口
builder.add_edge(START, "model")

# 4. 定义条件路由 (大脑的决策逻辑)
def should_continue(state: AgentState):
    last_message = state['messages'][-1]
    # 如果最后一条消息包含工具调用请求
    if last_message.tool_calls:
        return "continue_action" # 去执行工具
    else:
        return END # 否则结束对话

# 5. 添加条件边
builder.add_conditional_edges(
    "model", 
    should_continue, 
    {
        "continue_action": "action", # 去往 action 节点
        END: END                     # 结束
    }
)

# 6. 形成闭环：行动结束后，必须回到模型节点（让模型根据工具结果生成最终回答）
builder.add_edge("action", "model")

# 7. 编译图
# 关键点：传入 checkpointer 开启短期记忆！
from langgraph.checkpoint.memory import InMemorySaver
memory = InMemorySaver()

graph = builder.compile(checkpointer=memory)
```

#### 第四步：运行与验证短期记忆

现在，我们来运行这个 Agent，并验证它是否拥有短期记忆。

```python
# 配置线程 ID，这是短期记忆的钥匙
config = {"configurable": {"thread_id": "user_123"}}

# --- 第一轮对话 ---
print("用户: 北京天气怎么样？")
result1 = graph.invoke({"messages": }, config)
print("AI:", result1['messages'][-1].content)

# --- 第二轮对话 (验证短期记忆) ---
# 注意：我们没有把上一轮的对话传给 invoke，
# 但因为用了同一个 thread_id 和 checkpointer，Agent 自动记住了上下文。
print("\n用户: 那上海呢？")
result2 = graph.invoke({"messages": }, config)
print("AI:", result2['messages'][-1].content)
```

**预期输出分析**：

1. **第一轮**：Agent 调用 `get_weather("北京")`，然后回答“北京是晴天”。

2. 第二轮

   ：

   - Checkpointer 自动加载了第一轮的对话历史。
   - Agent 看到用户问“那上海呢？”，结合上下文知道是在问天气。
   - Agent 调用 `get_weather("上海")` 并回答。

------

### 📌 总结：编排层与短期记忆的关系

在 LangChain/LangGraph 架构中，这两者是合二为一的：

1. **短期记忆 = State + Checkpointer**
   - **State** 提供了内存中的存储结构（`messages` 列表）。
   - **Reducer (`add_messages`)** 保证了记忆是累积的，而不是覆盖的。
   - **Checkpointer** 保证了记忆是持久的（跨步骤、跨重启），通过 `thread_id` 隔离不同用户的会话。
2. **编排 = StateGraph**
   - 利用 State 在各节点间传递数据。
   - 利用条件边实现复杂的逻辑判断（ReAct 循环）。

**一句话总结**：
你不再需要像旧版 LangChain 那样单独配置 `ConversationBufferMemory`，在 LangGraph 中，**只要定义了带 `add_messages` 的 State 并开启了 `Checkpointer`，你就天然拥有了完美的短期记忆能力。**