# NN.Module, torch.autograd.Frunction, Optimizer



[TOC]

---

- **`nn.Module`**：是神经网络的“骨架”和“容器”，负责组织层次结构、管理参数、定义前向计算。
- **`torch.autograd.Function`**：是自动求导的“扩展点”，允许用户自定义操作的前向和反向传播逻辑，从而无缝融入 autograd 系统。
- **`optimizer`**：是参数更新的“执行者”，利用 autograd 计算的梯度来调整模型参数，实现优化算法。

三者通过 **参数（`nn.Parameter`）**、**梯度（`.grad`）** 和 **计算图（autograd）** 紧密耦合，共同构成了 PyTorch 动态计算图框架下模型定义与训练的核心流程。理解它们的关系有助于深入掌握 PyTorch 的工作原理，并灵活实现自定义网络和训练逻辑。

---

## 三者之间的关系与相互操作

这三个组件在训练流程中紧密协作，共同完成神经网络的构建、前向/反向传播和参数优化。

#### 1. **模型定义与参数管理（`nn.Module` + `optimizer`）**

- `nn.Module` 内部通过 `nn.Parameter` 包装张量，这些张量默认 `requires_grad=True`，因此会被 autograd 引擎跟踪。
- 优化器在初始化时接收 `model.parameters()`，从而持有对所有可训练参数的引用。后续 `step()` 时，优化器读取这些参数的 `grad` 属性并更新其 `data`。

#### 2. **前向传播中的自定义操作（`nn.Module` + `Function`）**

- 在 `nn.Module` 的 `forward` 方法中，可以调用任何 PyTorch 内置操作（如 `torch.matmul`），也可以调用自定义的 `Function.apply`。
- 自定义 `Function` 的 `forward` 执行时，autograd 会记录其与输入的连接，并为后续反向传播保存必要信息（通过 `ctx`）。
- 模块可以封装自定义操作，例如将 `MyReLU.apply` 包装成一个 `nn.Module` 子类，使其像普通层一样使用。

#### 3. **反向传播与梯度计算（`Function` + autograd）**

- 当调用 `loss.backward()` 时，autograd 引擎从损失张量开始，沿着计算图反向传播。
- 对于图中的每个操作，如果是内置操作，autograd 会自动调用其预定义的梯度公式；如果是自定义 `Function`，则会调用该 `Function` 的 `backward` 方法，并将计算得到的梯度传递给前一层的输入。
- 最终，每个叶子节点（通常是模型参数）的 `grad` 属性被累加上计算出的梯度。

#### 4. **参数更新（`optimizer`）**

- 反向传播完成后，每个参数的 `grad` 包含了损失对该参数的梯度。
- 调用 `optimizer.step()` 时，优化器遍历其管理的参数组，根据当前梯度（可能结合动量、自适应学习率等）更新参数的值（`param.data`）。
- 随后调用 `optimizer.zero_grad()` 将参数的梯度清零，为下一轮迭代做准备（防止梯度累积）。



## 关键属性和函数

---

以下是 `nn.Module`、`torch.autograd.Function` 和优化器（以 `torch.optim.Optimizer` 为基类）的关键属性和函数的中文说明。

---

#### 1. `nn.Module`

**关键属性（通常通过实例访问）**  
- `training` : 布尔值，表示模块处于训练模式还是评估模式（由 `.train()` / `.eval()` 设置）。  
- `parameters` : 通过 `.parameters()` 方法返回所有可学习参数的迭代器。  
- `named_parameters` : 返回参数名和参数张量的迭代器。  
- `modules` / `children` : 返回子模块的迭代器（`modules()` 递归，`children()` 仅直接子模块）。  
- `state_dict` : 包含所有参数和持久化缓冲区的字典。

**关键方法**  
- `forward(*input)` : 定义每次调用时执行的计算。子类必须重写此方法。  
- `parameters(recurse=True)` : 返回模块参数的迭代器。  
- `named_parameters(prefix='', recurse=True)` : 返回参数名和参数的迭代器。  
- `children()` / `named_children()` : 返回直接子模块的迭代器。  
- `modules()` / `named_modules()` : 返回所有子模块（递归）的迭代器。  
- `train(mode=True)` / `eval()` : 将模块设置为训练模式或评估模式。  
- `to(device, dtype, ...)` : 将参数和缓冲区移动到指定设备/数据类型。  
- `state_dict(destination=None, prefix='', keep_vars=False)` : 返回包含模块完整状态的字典。  
- `load_state_dict(state_dict, strict=True)` : 从 `state_dict` 加载参数和缓冲区。  
- `register_parameter(name, param)` : 向模块添加一个参数。  
- `register_buffer(name, tensor, persistent=True)` : 向模块添加一个非参数的缓冲区（如 running mean）。  
- `add_module(name, module)` : 添加一个子模块。  
- `apply(fn)` : 递归地将函数 `fn` 应用于每个子模块。  
- `zero_grad(set_to_none=False)` : 将所有参数的梯度清零。

---

#### 2. `torch.autograd.Function`

**关键概念（无实例属性，所有逻辑在静态方法中）**  
- `ctx` （上下文对象） : 在 `forward` 和 `backward` 中用于保存/获取反向传播所需的数据。  
  - `ctx.save_for_backward(*tensors)` : 保存张量供 `backward` 使用。  
  - `ctx.save_for_forward(*tensors)` : 保存张量供可能的二阶前向使用（很少用）。  
  - `ctx.mark_dirty(*args)` : 标记被原地修改的张量（用于 autograd 正确性）。  
  - `ctx.mark_non_differentiable(*args)` : 标记输出为不可微。  
  - `ctx.set_materialize_grads(value)` : 控制是否将未定义的梯度具体化为零。

**关键静态方法（必须在子类中定义）**  
- `forward(ctx, *args)` :  
  - 执行前向操作。  
  - 可通过 `ctx.save_for_backward` 保存反向所需张量。  
  - 返回输出张量。  
- `backward(ctx, *grad_outputs)` :  
  - 计算损失关于每个前向输入的梯度。  
  - 接收输出的梯度 `grad_outputs`。  
  - 返回值数量必须与 `forward` 的输入数量相同（不可微输入返回 `None`）。

**调用方式**  
- 使用 `MyFunction.apply(*input)` 执行自定义函数。

---

#### 3. 优化器（以 `torch.optim.Optimizer` 及其具体优化器为例）

**关键属性**  
- `param_groups` : 列表，每个元素是一个字典，包含一组参数及其对应的超参数（如 `'lr'`、`'weight_decay'`）。  
- `defaults` : 字典，包含所有参数组的默认超参数。  
- `state` : 字典，保存每个参数的当前优化器状态（例如动量缓冲区）。

**关键方法**  
- `step(closure=None)` : 执行一次优化步骤（参数更新）。  
  - 对于某些优化器（如 LBFGS），需要传入一个重新计算模型并返回损失的闭包。  
- `zero_grad(set_to_none=False)` : 将所有优化参数的梯度清零。  
- `state_dict()` : 返回优化器的状态字典（用于保存/加载）。  
- `load_state_dict(state_dict)` : 加载优化器状态。  
- `add_param_group(param_group)` : 向优化器添加一个新的参数组。

**典型超参数（不同优化器有差异）**  
- `lr` （学习率）  
- `momentum` （SGD 动量）  
- `betas` （Adam 的指数衰减率）  
- `weight_decay` （权重衰减）  
- `eps` （Adam 中防止除零的小常数）  
- `amsgrad` （Adam 变体标志）

**使用模式**  
```python
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---



## autograd 的 DAG 有向无环图

`torch.autograd` 的核心是**动态构建**的有向无环图（DAG），它记录了从输入（叶子张量）到输出（损失标量）的所有张量操作。这个 DAG 不仅描述了数据如何流动，还存储了如何计算梯度（即反向传播的路径）。下面我们从构建、节点、边、反向传播、内存管理等方面深入讲解。

---

#### 1. 什么是 autograd 的 DAG？

DAG 是一个图，由 **节点** 和 **有向边** 组成，且图中不存在环。在 autograd 中：

- **节点** 有两种：
  1. **张量节点（Tensor）**：代表数据（如 `x`, `y`, `z`）。每个张量有一个 `.grad_fn` 属性，指向生成它的 `Function` 节点（如果是用户创建的叶子张量，则 `.grad_fn = None`）。
  2. **函数节点（Function）**：代表一个操作（如加法、矩阵乘法、自定义 `Function`）。每个 `Function` 节点知道如何计算其输入的梯度（通过 `backward` 方法）。

- **有向边**：
  - **正向边**：从输入张量指向 `Function` 节点，再从 `Function` 节点指向输出张量，表示数据流向。
  - **反向边**：实际并不显式存储，但反向传播时会沿着正向边的反方向，从输出张量回溯到输入张量。

整个图是**有向无环**的，保证了梯度可以从输出逐层回传到输入，不会出现循环依赖。

---

#### 2. DAG 的构建（正向传播时）

当执行一个带有 `requires_grad=True` 的张量操作时，PyTorch 自动创建 `Function` 节点并加入 DAG。

##### 示例代码
```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)   # 叶子节点，grad_fn=None
y = x ** 2          # 操作：PowBackward0 节点
z = y.sum()         # 操作：SumBackward0 节点
```

正向传播后，DAG 结构如下（文字描述）：

```
叶子张量 x (requires_grad=True, grad_fn=None)
    |
    | 正向边
    v
PowBackward0 节点 (记录 y = x**2)
    |
    | 正向边
    v
张量 y (grad_fn=PowBackward0)
    |
    | 正向边
    v
SumBackward0 节点 (记录 z = y.sum())
    |
    | 正向边
    v
张量 z (grad_fn=SumBackward0)
```

- `z.grad_fn` 指向 `SumBackward0`，`SumBackward0` 的输入是 `y`，`y.grad_fn` 指向 `PowBackward0`，`PowBackward0` 的输入是 `x`。
- 每个 `Function` 节点内部保存了必要信息，如输入张量、输出张量、以及可选的额外上下文（如 `ctx.save_for_backward` 保存的张量）。

---

#### 3. DAG 的节点详解

##### 3.1 张量节点（Tensor）

每个张量都有以下重要属性：

- `.requires_grad`：布尔值，表示是否需要追踪该张量的操作。只有 `requires_grad=True` 的张量才会出现在 DAG 中。
- `.grad_fn`：指向生成该张量的 `Function` 节点。如果是叶子张量（即用户直接创建且不是某个操作的结果），则 `.grad_fn = None`。
- `.is_leaf`：判断是否为叶子节点。叶子节点通常是模型参数或用户手动创建的输入张量。
- `.grad`：存储梯度。反向传播后，叶子节点的梯度会累积到这里；非叶子节点的梯度通常会被释放以节省内存（除非通过 `retain_grad()` 保留）。

##### 3.2 函数节点（Function）

每个 `Function` 节点是 `torch.autograd.Function` 的实例（或子类）。它包含：

- `next_functions`：指向生成其输入张量的 `Function` 节点（即前驱节点），用于反向传播。
- `saved_tensors`：通过 `ctx.save_for_backward` 保存的张量，供 `backward` 使用。
- `backward` 方法：接收来自上一层的梯度，计算对输入的梯度并返回。

内置操作（如 `torch.add`）的 `Function` 是 PyTorch C++ 实现的，但逻辑上完全相同。

---

#### 4. 反向传播（backward）

调用 `loss.backward()` 时，autograd 引擎从 `loss` 张量（通常是一个标量）开始，沿着 DAG 的反方向进行**拓扑排序**，依次调用每个 `Function` 节点的 `backward` 方法。

##### 反向传播步骤
1. **起始**：`loss.backward()` 将梯度初始化为 `1.0`（因为 `loss` 对自身的梯度为 1）。
2. **遍历**：从 `loss.grad_fn`（即最后一个 `Function` 节点）开始，调用它的 `backward` 方法，传入 `grad_output`。
3. **递归**：每个 `Function.backward` 计算出对输入的梯度，并将这些梯度传递给前一个 `Function` 节点（通过 `next_functions`）。
4. **累积**：最终梯度会累积到叶子张量的 `.grad` 属性中。

##### 示例反向传播
接上文示例：
```python
loss = z
loss.backward()
```
- 引擎从 `z.grad_fn`（即 `SumBackward0`）开始，调用 `SumBackward0.backward(grad_output=1)`。
- `SumBackward0` 知道对 `y` 的梯度是 `1`（因为 `sum` 对每个元素的梯度是 1），于是将梯度 `grad_y = 1` 传给 `y.grad_fn`（即 `PowBackward0`）。
- `PowBackward0` 根据公式 `dy/dx = 2*x`，计算出 `grad_x = 2*x * grad_y`，然后将 `grad_x` 传到 `x.grad` 中。
- 最终 `x.grad` 被填充为 `[4.0, 6.0]`。

---

#### 5. 动态图的特性

PyTorch 的 DAG 是**动态构建**的，每次正向传播都会重新构建图。这与静态图框架（如 TensorFlow 1.x）不同，优势在于：

- 允许条件分支、循环、可变长度输入等。
- 每次 `forward` 后，中间结果可以被释放，节省内存。
- 适合动态网络结构。

每次调用 `model.forward()` 都会生成一个新的 DAG，之前的图会被丢弃（除非你通过 `retain_graph=True` 保留，用于多次反向传播）。

---

#### 6. 内存管理与保留机制

##### 6.1 中间变量释放
默认情况下，非叶子节点的梯度在反向传播后会被立即释放，以节省内存。如果需要在反向传播后访问非叶子节点的梯度，可以调用 `.retain_grad()`。

```python
y = x ** 2
y.retain_grad()
z = y.sum()
z.backward()
print(y.grad)   # 现在可以访问
```

##### 6.2 `retain_graph`
默认情况下，反向传播完成后，计算图会被释放。如果需要对同一个 loss 进行多次反向传播（如某些强化学习场景），需要在 `backward` 时设置 `retain_graph=True`。

```python
loss.backward(retain_graph=True)
# 可以再次调用 loss.backward()
```

但要注意，保留图会占用内存，应谨慎使用。

##### 6.3 `create_graph`
若需要计算高阶梯度（如梯度惩罚），可以在 `backward` 时设置 `create_graph=True`，这样反向传播过程中也会构建计算图，以便后续再次求导。

```python
grads = torch.autograd.grad(loss, x, create_graph=True)
# 可以继续对 grads 求导
```

---

#### 7. 自定义 `Function` 如何融入 DAG

当调用自定义 `Function` 时（如 `MyFunction.apply(*inputs)`），PyTorch 会创建该 `Function` 的一个实例，并插入到 DAG 中：

- 正向：`forward` 执行后，返回的输出张量的 `.grad_fn` 指向该实例。
- 反向：当梯度传播到该节点时，autograd 会调用 `MyFunction.backward`。

自定义 `Function` 可以完全控制梯度的计算，因此能实现非标准操作或优化性能。

---

#### 8. 总结

| 概念           | 说明                                                         |
| -------------- | ------------------------------------------------------------ |
| **DAG**        | 有向无环图，记录数据流和操作，用于自动求导。                 |
| **正向构建**   | 每次 `forward` 动态生成 DAG，所有 `requires_grad=True` 的张量参与。 |
| **节点**       | 张量（数据）和 Function（操作）。                            |
| **反向传播**   | 从根节点（loss）沿反向边调用 `Function.backward`，累积梯度。 |
| **内存管理**   | 非叶子梯度默认释放；可用 `retain_grad()` 保留；`retain_graph` 控制图释放。 |
| **动态图优势** | 灵活支持变长、控制流，易于调试。                             |

理解 autograd 的 DAG 机制，不仅能帮助写出正确的训练代码，还能在需要自定义梯度、优化内存时做出明智的选择。