# MoE 反向传播 (Backpropagation) 全景详解

基于我们之前的深入探讨，本文将**系统性地梳理 MoE 层的完整反向传播过程**。我们将重点关注**梯度数据流**、**张量维度**、**缓存需求**以及**关键数学公式**。

---

## 1. 符号与维度定义 (Notation & Dimensions)

为了描述清晰，我们统一以下符号（基于之前的 $T=8, D=4, N=4, K=2$ 示例）：

| 符号          | 含义                | 正向形状 (Shape) | 反向梯度形状 (Grad Shape)                            |
| :------------ | :------------------ | :--------------- | :--------------------------------------------------- |
| $T$           | Token 总数          | 标量             | -                                                    |
| $D$           | 隐藏层维度          | 标量             | -                                                    |
| $N$           | 专家数量            | 标量             | -                                                    |
| $K$           | Top-K 选择数        | 标量             | -                                                    |
| $C$           | 专家容量 (Capacity) | 标量             | -                                                    |
| $X$           | MoE 输入            | $[T, D]$         | $\frac{\partial L}{\partial X} \in [T, D]$           |
| $Y$           | MoE 输出            | $[T, D]$         | $\frac{\partial L}{\partial Y} \in [T, D]$           |
| $W_g$         | 路由器权重          | $[D, N]$         | $\frac{\partial L}{\partial W_g} \in [D, N]$         |
| $G$           | 门控概率 (Dense)    | $[T, N]$         | $\frac{\partial L}{\partial G} \in [T, N]$           |
| $S$           | 选中概率 (Sparse)   | $[T, K]$         | $\frac{\partial L}{\partial S} \in [T, K]$           |
| $I$           | 专家索引 (Indices)  | $[T, K]$ (Int)   | **无梯度 (离散)**                                    |
| $\tilde{X}_i$ | 专家 $i$ 输入       | $[C, D]$         | $\frac{\partial L}{\partial \tilde{X}_i} \in [C, D]$ |
| $\tilde{Y}_i$ | 专家 $i$ 输出       | $[C, D]$         | $\frac{\partial L}{\partial \tilde{Y}_i} \in [C, D]$ |
| $\theta_i$    | 专家 $i$ 参数       | 取决于 FFN       | $\frac{\partial L}{\partial \theta_i}$ (同参数形状)  |

---

## 2. 正向传播缓存 (Forward Pass Cache)

反向传播需要依赖正向传播的中间结果。为了节省显存，通常只缓存必要的张量。

| 缓存名称     | 变量符号      | 维度             | 用途                                                         |
| :----------- | :------------ | :--------------- | :----------------------------------------------------------- |
| **输入数据** | $X$           | $[T, D]$         | 计算路由器梯度 $\frac{\partial L}{\partial W_g} = X^T \cdot \dots$ |
| **门控概率** | $G$           | $[T, N]$         | 计算 Aux Loss 梯度及 Softmax 反向                            |
| **选中权重** | $S$           | $[T, K]$         | Combine 反向时的加权系数                                     |
| **专家索引** | $I$           | $[T, K]$         | 决定梯度分发的目标位置 (Dispatch/Combine 索引)               |
| **专家输入** | $\tilde{X}_i$ | $[N, C, D]$      | 专家内部反向传播 (如计算 GELU 导数)                          |
| **专家激活** | $A_i$         | $[N, C, D_{ff}]$ | 专家 FFN 中间层激活值 (用于计算 $W_1, W_2$ 梯度)             |
| **丢弃掩码** | $M_{drop}$    | $[T, K]$ (Bool)  | 标记哪些路由路径被容量限制丢弃 (梯度置 0)                    |

---

## 3. 梯度数据流图 (Gradient Data Flow Diagram)

下图展示了梯度如何从 Loss 流向各个参数。注意**任务路径**与**辅助损失路径**的分离与汇合。

```mermaid
graph TD
    Loss[总损失 L_total] --> dY[dY: dL/dY<br/>T x D]
    
    subgraph Combine_Bwd
        direction TB
        dY -->|乘以 S 散射 | dExpertOut[dExpertOut: dL/dY_expert<br/>N x C x D]
    end
    
    subgraph Expert_Bwd
        direction TB
        dExpertOut -->|FFN 反向 | dExpertParams[dExpertParams: dL/dW_expert]
        dExpertOut -->|FFN 反向 | dExpertIn[dExpertIn: dL/dX_expert<br/>N x C x D]
    end
    
    subgraph Dispatch_Bwd
        direction TB
        dExpertIn -->|根据 I 累加 | dX[dX: dL/dX<br/>T x D]
    end
    
    subgraph Router_Bwd
        direction TB
        dY -->|任务路径 1| dS[dS: dL/dS<br/>T x K]
        dExpertOut -.->|任务路径 2| dS
        dS -->|TopK 回填 | dG_Task[dG_Task: dL_task/dG<br/>T x N]
        
        G_Cache[G_Cache: G<br/>T x N] -->|Aux Loss| dG_Aux[dG_Aux: dL_aux/dG<br/>T x N]
        
        dG_Task --> dG_Sum[dG_Sum: dL/dG 合并]
        dG_Aux --> dG_Sum
        
        dG_Sum -->|Softmax 反向 | dH[dH: dL/dH<br/>T x N]
        dH -->|X 转置乘 dH| dWg[dWg: dL/dWg<br/>D x N]
    end

    style Loss fill:#f9f,stroke:#333,stroke-width:2px
    style dWg fill:#9f9,stroke:#333,stroke-width:2px
    style dX fill:#9f9,stroke:#333,stroke-width:2px
    style dExpertParams fill:#9f9,stroke:#333,stroke-width:2px
    style dG_Sum fill:#ff9,stroke:#333,stroke-width:2px
```

---

## 4. 反向传播详细步骤与公式

### 步骤 1: Combine 反向 (散射梯度)
**目的：** 将输出梯度 $\frac{\partial L}{\partial Y}$ 分配给各个专家。
**逻辑：** 正向是加权求和，反向是加权散射。

*   **公式：**
    对于每个 Token $t$ 和选中的第 $k$ 个专家 $i = I_{t,k}$：
    $$ \frac{\partial L}{\partial \tilde{Y}_{i, \text{slot}}} = \frac{\partial L}{\partial Y_t} \cdot S_{t,k} \cdot \mathbb{I}_{t,k} $$
    *   $\mathbb{I}_{t,k}$: 丢弃掩码 (1=保留，0=丢弃)。如果正向被丢弃，梯度为 0。
*   **维度变换：** $[T, D] \xrightarrow{\text{Scatter}} [N, C, D]$
*   **操作：** 根据 $I$ 将 $\frac{\partial L}{\partial Y}$ 的行复制到对应专家的槽位，并乘以 $S$。

### 步骤 2: 专家内部反向 (Expert Backward)
**目的：** 计算专家参数梯度及输入梯度。
**逻辑：** 标准的 FFN 反向传播（链式法则）。

*   **输入：** $\frac{\partial L}{\partial \tilde{Y}_i}$ (来自步骤 1), 缓存 $\tilde{X}_i, A_i$。
*   **公式 (以 Linear-GELU-Linear 为例):**
    1.  **第二层权重梯度：** $\frac{\partial L}{\partial W_{i,2}} = \tilde{X}_{i, \text{act}}^T \cdot \frac{\partial L}{\partial \tilde{Y}_i}$
    2.  **激活层梯度：** $\frac{\partial L}{\partial A_i} = \frac{\partial L}{\partial \tilde{Y}_i} \cdot W_{i,2}^T$
    3.  **激活函数导数：** $\frac{\partial L}{\partial H_i} = \frac{\partial L}{\partial A_i} \odot \text{GELU}'(H_i)$
    4.  **第一层权重梯度：** $\frac{\partial L}{\partial W_{i,1}} = \tilde{X}_i^T \cdot \frac{\partial L}{\partial H_i}$
    5.  **专家输入梯度：** $\frac{\partial L}{\partial \tilde{X}_i} = \frac{\partial L}{\partial H_i} \cdot W_{i,1}^T$
*   **维度变换：** $[N, C, D] \xrightarrow{\text{FFN Bwd}} [N, C, D]$ (输入梯度)
*   **稀疏性：** 未被选中的专家（或槽位为 Padding），其梯度全为 0。

### 步骤 3: Dispatch 反向 (汇聚梯度)
**目的：** 将专家输入梯度还原回原始 Token 梯度。
**逻辑：** 正向是分发 (Scatter)，反向是汇聚 (Gather/Add)。

*   **公式：**
    $$ \frac{\partial L}{\partial X_t} = \sum_{k=1}^{K} \frac{\partial L}{\partial \tilde{X}_{I_{t,k}, \text{slot}(t,k)}} $$
*   **维度变换：** $[N, C, D] \xrightarrow{\text{Gather}} [T, D]$
*   **操作：** 根据 $I$ 将 $\frac{\partial L}{\partial \tilde{X}}$ 的行累加回 $\frac{\partial L}{\partial X}$ 的对应位置。
*   **注意：** 如果一个 Token 被多个专家选中，它的梯度是这些专家输入梯度的**和**。

### 步骤 4: 路由器反向 (Router Backward)
**目的：** 更新路由器权重 $W_g$。
**逻辑：** 接收**任务损失**和**辅助损失**两路梯度。

#### 4.1 任务损失路径 (Task Loss Path)
*   **梯度来源：** $\frac{\partial L}{\partial S}$ (来自 Combine 反向的隐式依赖)。
    $$ \frac{\partial L}{\partial S_{t,k}} = \frac{\partial L}{\partial Y_t} \cdot \tilde{Y}_{I_{t,k}, \text{slot}} $$
    *(注意：这里 $\tilde{Y}$ 是正向缓存的专家输出值)*
*   **Top-K 回填：** 将 $\frac{\partial L}{\partial S} \in [T, K]$ 回填到 $\frac{\partial L}{\partial G} \in [T, N]$ 的对应位置，其余位置补 0。
*   **Softmax 反向：**
    $$ \frac{\partial L}{\partial H_{task}} = G \odot \left( \frac{\partial L}{\partial G} - \sum_{j} (G_j \cdot \frac{\partial L}{\partial G_j}) \right) $$
*   **维度：** $[T, N]$

#### 4.2 辅助损失路径 (Aux Loss Path)
*   **梯度来源：** $L_{aux} = N \sum (f_i \cdot P_i)$
*   **计算：** 直接对 $G$ 求导 (见文： Aux Loss 详解)。
    $$ \frac{\partial L_{aux}}{\partial G} \in [T, N] $$
*   **Softmax 反向：** 同上，得到 $\frac{\partial L_{aux}}{\partial H} \in [T, N]$。



> ## 数学推导：Aux Loss 梯度是如何计算的？
>
> 虽然框架自动处理，但理解 Aux Loss 梯度本身的计算过程很重要。它是如何从 $L_{aux}$ 算出 $\frac{\partial L_{aux}}{\partial W_{router}}$ 的？
>
> ### 1 Aux Loss 公式回顾
>
> $$ L_{aux} = N \cdot \sum_{i=1}^{N} (f_i \cdot P_i) $$
>
> *   $f_i$: 专家 $i$ 的负载率 (依赖 Top-K 索引，不可导，但在 Straight-Through 或软负载计算中视为常数或近似可导)。
> *   $P_i$: 专家 $i$ 的平均概率 (依赖 $G$，可导)。
>     $$ P_i = \frac{1}{T} \sum_{t=1}^{T} G_{t,i} $$
>
> ### 2 第一步：对门控概率 $G$ 求导
>
> 我们首先计算 $L_{aux}$ 对每个 Token 的门控概率 $G_{t,i}$ 的梯度。
>
> $$ \frac{\partial L_{aux}}{\partial G_{t,i}} = N \cdot \left( \frac{f_i}{T} + \frac{P_i}{T} \cdot \mathbb{I}(t \text{ selected } i) \right) $$
>
> *   **第一项 $\frac{f_i}{T}$:** 来自 $P_i$ 对 $G$ 的导数。表示“如果增加任何 Token 对专家 $i$ 的概率，平均概率 $P_i$ 都会增加”。
> *   **第二项 $\frac{P_i}{T} \cdot \mathbb{I}$:** 来自 $f_i$ 对 $G$ 的导数（近似）。表示“如果 Token $t$ 选中了专家 $i$，增加其概率会增加负载 $f_i$"。
>
> **关键点：** 这个梯度 $\frac{\partial L_{aux}}{\partial G}$ 是一个形状为 $[T, N]$ 的张量，它与 Task Loss 产生的梯度 $\frac{\partial L_{task}}{\partial G}$ 形状完全相同。
>
> ### 3 第二步：通过 Softmax 反向传播
>
> 得到 $\frac{\partial L_{aux}}{\partial G}$ 后，需要通过 Softmax 层传回 Logits $H$。
>
> $$ \frac{\partial L_{aux}}{\partial H} = \text{SoftmaxBackward}\left(G, \frac{\partial L_{aux}}{\partial G}\right) $$
>
> ### 4 第三步：计算路由器权重梯度
>
> 最后，通过线性层传回权重 $W_g$。
>
> $$ \frac{\partial L_{aux}}{\partial W_g} = X^T \cdot \frac{\partial L_{aux}}{\partial H} $$
>
> ### 5 第四步：与 Task Loss 合并
>
> 在框架内部，这一步是自动累加的：
> $$ \text{Router.grad} = \underbrace{\frac{\partial L_{task}}{\partial W_g}}_{\text{来自任务}} + \lambda \cdot \underbrace{\frac{\partial L_{aux}}{\partial W_g}}_{\text{来自辅助}} $$



#### 4.3 路由器权重更新

*   **合并梯度：** $\frac{\partial L}{\partial H} = \frac{\partial L_{task}}{\partial H} + \lambda \frac{\partial L_{aux}}{\partial H}$
*   **权重梯度：**
    $$ \frac{\partial L}{\partial W_g} = X^T \cdot \frac{\partial L}{\partial H} $$
*   **维度：** $[D, N] \times [T, N] \rightarrow [D, N]$ (需转置处理，实际为 $X^T [D, T] \times \frac{\partial L}{\partial H} [T, N]$)

---

## 5. 全量梯度与中间导数清单

下表列出了反向传播中涉及的所有梯度张量及其维度。

| 阶段         | 梯度名称        | 符号                                      | 维度          | 计算公式/来源                                                |
| :----------- | :-------------- | :---------------------------------------- | :------------ | :----------------------------------------------------------- |
| **输出**     | 输出梯度        | $\frac{\partial L}{\partial Y}$           | $[T, D]$      | 来自上层 Transformer Block                                   |
| **Combine**  | 路由权重梯度    | $\frac{\partial L}{\partial S}$           | $[T, K]$      | $\frac{\partial L}{\partial Y_t} \cdot \tilde{Y}_{t,k}$      |
| **Combine**  | 专家输出梯度    | $\frac{\partial L}{\partial \tilde{Y}_i}$ | $[N, C, D]$   | $\text{Scatter}(\frac{\partial L}{\partial Y} \cdot S)$      |
| **Expert**   | 专家参数梯度    | $\frac{\partial L}{\partial \theta_i}$    | 同 $\theta_i$ | 标准 FFN 反向 (仅选中专家非零)                               |
| **Expert**   | 专家输入梯度    | $\frac{\partial L}{\partial \tilde{X}_i}$ | $[N, C, D]$   | 标准 FFN 反向                                                |
| **Dispatch** | 输入梯度        | $\frac{\partial L}{\partial X}$           | $[T, D]$      | $\text{Gather}(\sum \frac{\partial L}{\partial \tilde{X}_i})$ |
| **Router**   | 门控梯度 (任务) | $\frac{\partial L_{task}}{\partial G}$    | $[T, N]$      | TopK 回填 $\frac{\partial L}{\partial S}$                    |
| **Router**   | 门控梯度 (辅助) | $\frac{\partial L_{aux}}{\partial G}$     | $[T, N]$      | Aux Loss 公式求导                                            |
| **Router**   | Logits 梯度     | $\frac{\partial L}{\partial H}$           | $[T, N]$      | Softmax 反向 ($\frac{\partial L}{\partial G} \to \frac{\partial L}{\partial H}$) |
| **Router**   | 路由器权重梯度  | $\frac{\partial L}{\partial W_g}$         | $[D, N]$      | $X^T \cdot \frac{\partial L}{\partial H}$                    |

---

## 6. 关键细节与注意事项

### 6.1 稀疏性 (Sparsity)
*   **专家梯度：** 只有被 Top-K 选中的专家，其 $\frac{\partial L}{\partial \theta_i}$ 才非零。未选中专家的参数在本次 Step 中**完全冻结**。
*   **路由器梯度：** 是**稠密 (Dense)** 的。所有 Token 对所有专家的梯度都会计算（通过 $G$ 和 Aux Loss），因为路由器需要感知全局负载。

### 6.2 丢弃处理 (Dropping)
*   如果 Token $t$ 的第 $k$ 个选择因容量限制被丢弃 ($\mathbb{I}_{t,k}=0$)：
    *   **专家侧：** $\frac{\partial L}{\partial \tilde{Y}} = 0$，专家不更新。
    *   **路由器侧 (任务)：** $\frac{\partial L}{\partial S_{t,k}} = 0$，任务损失不指导路由器。
    *   **路由器侧 (辅助)：** $\frac{\partial L_{aux}}{\partial G_{t,k}} \neq 0$，辅助损失仍会指导路由器（通常鼓励降低该路由分数以减轻负载）。

### 6.3 显存优化 (Memory Optimization)
*   **重计算 (Recomputation):** 专家内部的激活值 $A_i$ 占用大量显存。可使用 Activation Checkpointing，在反向时重新计算前向的 $A_i$，以时间换空间。
*   **梯度累积:** 在专家并行场景下，$\frac{\partial L}{\partial W_g}$ 需要在所有卡上 **All-Reduce** 累加，因为每个卡只持有部分 Token 的路由信息。

### 6.4 通信开销 (Communication)
*   **Dispatch/Dispatch Bwd:** 涉及 `All-to-All` 通信。
    *   正向：发送 Input $X$。
    *   反向：发送 Input Grad $\frac{\partial L}{\partial X}$。
*   **Router Bwd:** 涉及 `All-Reduce` 通信。
    *   因为 $W_g$ 通常在所有卡上复制 (Data Parallel)，所以 $\frac{\partial L}{\partial W_g}$ 需要全局累加。

---

## 7. 总结

MoE 的反向传播是正向传播的**严格镜像**，但增加了**路由器的双重梯度流**。

1.  **数据流：** $Y \to \text{Experts} \to X$ (主路径)。
2.  **参数流：**
    *   **专家参数：** 仅由选中的 Token 通过任务损失更新 (稀疏)。
    *   **路由器参数：** 由所有 Token 通过任务损失 + 辅助损失更新 (稠密)。
3.  **核心缓存：** $X, G, S, I, \text{Expert Activations}$。
4.  **核心挑战：** 确保梯度在 Dispatch/Combine 的索引变换中正确对齐，以及处理 Aux Loss 带来的额外计算图。

理解了这个流程，你就掌握了 MoE 训练引擎的“心脏”部分。