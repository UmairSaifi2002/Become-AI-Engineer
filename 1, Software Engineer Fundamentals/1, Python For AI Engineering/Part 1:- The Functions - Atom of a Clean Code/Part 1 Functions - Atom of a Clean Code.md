🧱 PART 1 — Functions: The Atom of Clean Code

We'll do **Part 1 today**, and I'll go *deep*. When you're ready for Part 2, just say **"next"**.

---

## Why start here?

In AI engineering, **everything is a function**:

```python
def preprocess(text): ...
def compute_loss(logits, labels): ...
def train_step(model, batch, optimizer): ...
def evaluate(model, dataloader): ...
```

If you can write **clean functions**, you're already 40% of the way to clean code. If you can't, no amount of fancy tooling will save you.

We'll cover 7 sub-concepts in Part 1:

1. What makes a function "clean" (single responsibility, naming, size)
2. Docstrings — the contract
3. Type hints — self-documenting code
4. Default arguments — and the **mutable default trap** ⚠️
5. `args` and `*kwargs` — flexible signatures
6. Positional-only and keyword-only arguments (the underrated hero)
7. Return early — the guard clause pattern

---

## 1.1 What makes a function "clean"?

A clean function obeys **five rules**:

### Rule 1: It does **one thing** (Single Responsibility)

```python
# ❌ BAD — does too much, hard to test, hard to reuse
 def process_and_train_and_save(data_path, model, out_path):
    df = pd.read_csv(data_path)
    df = df.dropna()
    df["x"] = df["x"] / df["x"].max()
    model.fit(df[["x"]], df["y"])
    joblib.dump(model, out_path)
    print("done")

# ✅ GOOD — three focused functions, each testable in isolation
def load_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).dropna()
    df["x"] = df["x"] / df["x"].max()
    return df

def train(model, df: pd.DataFrame) -> None:
    model.fit(df[["x"]], df["y"])

def save(model, path: str) -> None:
    joblib.dump(model, path)
```

**Test:** Can you describe the function in one sentence *without* using "and"?

### Rule 2: It's **small** (aim for < 20 lines)

If a function doesn't fit on one screen, it's probably doing too much. Extract pieces.

### Rule 3: The **name is a verb phrase that says what it does**

```python
# ❌ BAD
def data(x): ...
def handle(x): ...
def run(x): ...

# ✅ GOOD
def normalize_features(x): ...
def compute_attention_mask(x): ...
def load_config(path): ...
```

> **Naming test:** If you can't find a clear verb + noun, the function is doing something you haven't articulated yet. That's a smell.
> 

### Rule 4: **No hidden side effects**

A function called `compute_loss` should *not* also append to a global list, write to a file, or modify its input. If it does, its name is a lie.

```python
# ❌ BAD — caller doesn't expect the input to be mutated
def normalize(values: list[float]) -> list[float]:
    for i in range(len(values)):
        values[i] /= max(values)   # mutates caller's list!
    return values

# ✅ GOOD — pure, predictable
def normalize(values: list[float]) -> list[float]:
    m = max(values)
    return [v / m for v in values]
```

### Rule 5: **Levels of abstraction stay consistent**

Don't mix "high-level" and "low-level" inside one function.

```python
# ❌ BAD — jumps between abstraction levels
def train_epoch(model, loader):
    for batch in loader:
        x, y = batch
        x = x.to("cuda")
        y = y.to("cuda")
        logits = model(x)
        loss = F.cross_entropy(logits, y)   # suddenly low-level
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(f"loss={loss.item():.4f}")    # suddenly "UI" level
```

Each line either belongs to a "step" or to "epoch orchestration" — don't mix.

---

## 1.2 Docstrings — the function's contract

A docstring is **not** decoration. It's the **contract** between you and every future caller (including future-you).

### The structure (Google style — most common in AI)

```python
def compute_bleu(predictions: list[str], references: list[str], max_n: int = 4) -> float:
    """Compute BLEU score for a batch of predictions.

    BLEU measures n-gram overlap between predictions and references,
    with brevity penalty. See Papineni et al. (2002).

    Args:
        predictions: Model outputs, one string per example.
        references:  Ground-truth strings, aligned with `predictions`.
        max_n:       Maximum n-gram order (default 4, as in the paper).

    Returns:
        Corpus-level BLEU score in [0, 1].

    Raises:
        ValueError: If `predictions` and `references` have different lengths.

    Example:
        >>> compute_bleu(["the cat sat"], ["the cat sat"])
        1.0
    """
```

### When you need a docstring

- **Always** for public functions (functions used outside the file).
- **Always** for anything non-obvious.
- **Skip** for trivially obvious helpers (`def add(a, b): return a + b`).

### The one-line rule

If the function is short, a **one-line** doc string is perfect:

```python
def is_positive(x: float) -> bool:
    """Return True if x is strictly greater than zero."""
    return x > 0
```

> **Anti-pattern:** Writing a *redundant* docstring like `"""This function computes the BLEU score."""` for `compute_bleu`. It says nothing new. Use the space to explain **why**, **how**, or **edge cases**.
> 

### 💡 In AI code, docstrings should document the **shape contract**

```python
def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Scaled dot-product attention.

    Args:
        q: Query tensor of shape (B, H, T_q, D).
        k: Key tensor   of shape (B, H, T_k, D).
        v: Value tensor of shape (B, H, T_k, D).

    Returns:
        Attention output of shape (B, H, T_q, D).
    """
```

Tensor shapes in docstrings are gold — they save hours of debugging.

---

## 1.3 Type hints — self-documenting code

Type hints don't change runtime behavior (Python ignores them). They do three things:

1. **Document intent** (readability).
2. **Enable editors/ IDE’s** to autocomplete & flag errors.
3. **Enable tools** like `mypy` to catch bugs before runtime.

### Basic syntax

```python
def greet(name: str) -> str:
    return f"Hello, {name}"

def average(values: list[float]) -> float:
    return sum(values) / len(values)
```

### Common types you'll use in AI code

```python
from typing import Optional, Union, Callable, Any
from pathlib import Path
import numpy as np
import torch

def load_config(path: str | Path) -> dict: ...           # str or Path
def train(model, lr: float, epochs: int = 10) -> None: ...
def find_gpu() -> Optional[str]: ...                     # str or None
def apply(fn: Callable[[int], int], x: int) -> int: ...
def tensorize(x: list[float]) -> np.ndarray: ...
```

### The `Optional` trap

`Optional[str]` does **not** mean "this argument is optional". It means "this is `str` **or `None`**".

```python
# ❌ confusing
def find_user(id: int, cache: Optional[dict] = None) -> Optional[User]: ...

# ✅ clearer
def find_user(id: int, cache: dict | None = None) -> User | None:
    """Return the user, or None if not found. `cache` is optional."""
```

### When to use type hints

- **Always** for public functions.
- **Always** for function signatures that touch data (shapes/types matter in AI).
- **Skip** for quick throwaway scripts.

### The best combo

Type hints + good names + doc-string = **a function that documents itself**.

```python
def split_train_val(
    dataset: list[dict],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Shuffle and split a dataset into train/val sets.

    Args:
        dataset:   List of examples (each a dict).
        val_ratio: Fraction of examples reserved for validation.
        seed:      Random seed for reproducibility.

    Returns:
        (train_set, val_set) — disjoint, together equal to `dataset`.
    """
```

Now a caller doesn't even need to open the body. That's the goal.

---

## 1.4 Default arguments — and the **mutable default trap** ⚠️

### The basic idea

```python
def train(model, lr: float = 1e-3, epochs: int = 10):
    ...
```

Defaults make the common case short: `train(model)`. Great.

### ⚠️ The trap that bites *everyone* (yes, even senior engineers)

```python
# ❌ CATASTROPHIC BUG — but it looks innocent
def add_experiment(name: str, log: list = []):
    log.append(name)
    return log

print(add_experiment("A"))   # ['A']
print(add_experiment("B"))   # ['A', 'B']   ← 😱 what?!
print(add_experiment("C"))   # ['A', 'B', 'C']
```

**Why?** The default `[]` is created **once**, when the function is *defined* — not on each call. Every call shares the **same list object**.

### The fix: use `None` as a sentinel

```python
# ✅ CORRECT
def add_experiment(name: str, log: list[str] | None = None) -> list[str]:
    if log is None:
        log = []
    log.append(name)
    return log
```

The rule:

> **Never use a mutable object (`list`, `dict`, `set`, custom objects) as a default argument.** Use `None` + build the default inside.
> 

Why this matters for AI code: configs, caches, device lists, batch buffers — **all** get bitten by this if you're not careful. This bug can silently corrupt results across a whole experiment.

### Immutable defaults are fine

```python
def train(lr: float = 1e-3, name: str = "model"):  # ✅ fine
    ...
```

### When defaults are evaluated

```python
import time

def log(msg: str, t: float = time.time()):   # ⚠️ BUG: t fixed at import time
    print(f"[{t:.0f}] {msg}")
```

`time.time()` is called **once**, at function definition. Use `None` + compute inside if you need a "fresh" default.

```python
def log(msg: str, t: float | None = None) -> None:
    t = t if t is not None else time.time()
    print(f"[{t:.0f}] {msg}")
```

---

## 1.5 `args` and `*kwargs` — flexible signatures

### `args` — variadic positional arguments

```python
def average(*values: float) -> float:
    return sum(values) / len(values)

average(1, 2, 3)      # 2.0
average(1, 2, 3, 4)   # 2.5
```

Inside the function, `values` is a **tuple**. The `*` is only for the *call site*.

### `*kwargs` — variadic keyword arguments

```python
def build_model(name: str, **config) -> object:
    print(name, config)

build_model("resnet", depth=50, width=64, activation="relu")
# resnet {'depth': 50, 'width': 64, 'activation': 'relu'}
```

Inside, `config` is a **dict**.

### The forward-compat pattern (very common in AI wrappers)

```python
def make_optimizer(model, **kwargs):
    """Wrap torch.optim.Adam, forwarding any extras."""
    return torch.optim.Adam(model.parameters(), **kwargs)

make_optimizer(model, lr=1e-4, weight_decay=1e-5)
```

### When **not** to use `*kwargs`

- `*kwargs` is a footgun when used for **public APIs** — the caller can't see the parameters, editors can't autocomplete, and typos go undetected.

```python
# ❌ caller has no idea what params exist; typos slip through
def train(**kwargs): ...

# ✅ explicit — autocomplete works, typos become errors
def train(model, lr: float = 1e-3, epochs: int = 10): ...
```

> **Rule of thumb:** Use `**kwargs` only to **forward** to another function (wrappers, decorators), never as the *primary* API of your own function.
> 

---

## 1.6 Keyword-only and positional-only arguments (the underrated hero)

Python lets you **force** arguments to be positional or keyword. This is a huge API-cleanliness tool.

### Keyword-only:  in the signature

```python
def train(model, *, lr: float, epochs: int) -> None:
    ...

train(model, lr=1e-3, epochs=5)   # ✅
train(model, 1e-3, 5)             # ❌ TypeError
```

**Why this is great:** `lr` and `epochs` are *semantic* parameters — a caller *should* name them. Forcing keywords prevents `train(model, 5, 1e-3)` mistakes (swapping lr and epochs — silent disaster).

### Positional-only: `/` in the signature

```python
def isclose(a, b, /, *, rel_tol=1e-9) -> bool:
    return abs(a - b) <= rel_tol

isclose(1.0, 1.0000000001)             # ✅
isclose(a=1.0, b=1.0000000001)         # ❌ TypeError — positional only
```

Use `/` when the *name* of the parameter is an internal detail and you want to keep the freedom to rename it later without breaking callers.

### Practical AI pattern

```python
def forward(
    self,
    input_ids,           # positional — obvious
    attention_mask,      # positional — obvious
    *,
    use_cache: bool = False,   # keyword — meaning matters
    output_attentions: bool = False,  # keyword — meaning matters
): ...
```

**Rule of thumb:** Boolean flags and "semantic" options should be **keyword-only**. Booleans especially — `f(x, True, False, True)` is unreadable; `f(x, use_cache=True, output_attentions=False)` is clear.

---

## 1.7 Return early — the guard clause pattern

This is a **transformational** habit. Instead of nesting your logic inside `if` pyramids, *reject* bad cases early and let the happy path flow straight down.

### The pyramid of doom

```python
# ❌ BAD — cognitive load grows with each nesting
def process(x):
    if x is not None:
        if x.size > 0:
            if x.is_valid():
                result = compute(x)
                if result is not None:
                    return result
    return None
```

### The guard clause

```python
# ✅ GOOD — read top-to-bottom, no nesting
def process(x):
    if x is None:
        return None
    if x.size == 0:
        return None
    if not x.is_valid():
        return None

    result = compute(x)
    return result
```

Each guard is a "contract check". If it fails, bail out immediately. The reader's brain doesn't have to hold a stack of nested conditions.

### In AI code specifically

```python
def train_step(model, batch, optimizer):
    if batch is None:
        return None
    if not model.training:
        model.train()

    inputs, targets = batch
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError(f"Batch mismatch: {inputs.shape} vs {targets.shape}")

    logits = model(inputs)
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return loss.item()
```

The "real work" is flat and readable. The guards handle everything weird.

### Should I `return` or `raise`?

- **`raise`** when the caller's input is *invalid* and continuing would be wrong. (Bugs)
- **`return`** (or `return None`) when *"nothing to do"* is a valid outcome. (Empty list, no match, etc.)

> **Don't silently swallow.** `except Exception: pass` is the #1 cause of "my model trains but loss is nan" mysteries. We'll cover exceptions in Part 3.
> 

---

## 🧪 Practice problems (do these before moving on)

Do these on paper or in a file. Solutions are in the next reply if you want them.

**1.** Refactor this into clean functions:

```python
def do_it(csv_path, lr, epochs):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df = df[df["x"] > 0]
    df["x"] = (df["x"] - df["x"].mean()) / df["x"].std()
    X = df[["x"]].values
    y = df["y"].values
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression()
    m.fit(X, y)
    return m
```

```python
import pandas as pd
from sklearn.linear_model import LogisticRegression

def load_features_and_labels(csv_path: str) -> tuple:
    """Load, filter, and normalize a CSV; return (X, y) arrays."""
    df = pd.read_csv(csv_path)
    df = df[df["x"] > 0].copy()                       # .copy() — important
    df["x"] = (df["x"] - df["x"].mean()) / df["x"].std()
    return df[["x"]].values, df["y"].values

def train_logistic_regression(X, y) -> LogisticRegression:
    """Fit and return a LogisticRegression model."""
    model = LogisticRegression()
    model.fit(X, y)
    return model

def train_from_csv(csv_path: str) -> LogisticRegression:
    """End-to-end: load a CSV and return a trained classifier."""
    X, y = load_features_and_labels(csv_path)
    return train_logistic_regression(X, y)
```

- **.** What's wrong here, and why?

```python
def append_batch(batch: list, buffer: list = []) -> list:
    buffer.append(batch)
    return buffer
```

```python
def append_batch(batch, buffer: list | None = None) -> list:
    if buffer is None:
        buffer = []
    buffer.append(batch)
    return buffer
    
# Every call now gets a fresh list. 
# (If the caller wants to share a buffer, they pass one explicitly — which makes their intent visible.)

# Rule: If the function mutates its default argument, use None as a sentinel. 
# If it never mutates it, the mutable default is still risky — use None anyway, it's a habit.
```

**3.** Write a function `split_dataset(items, ratios)` that:

- Takes a list of items and a dict like `{"train": 0.8, "val": 0.2}`
- Returns a dict of the same keys mapping to disjoint slices
- Forces `seed` to be **keyword-only**
- Has type hints, a docstring, and at least one guard clause

```python
import random

def split_dataset(
    items: list,
    ratios: dict[str, float],
    *,
    seed: int = 42,
) -> dict[str, list]:
    """Split `items` into disjoint subsets according to `ratios`.

    The list is shuffled with a seeded RNG so the split is reproducible.
    Slices are disjoint and together equal `items` (no items lost to
    rounding).

    Args:
        items:  List of items to split.
        ratios: Mapping of subset-name → fraction. Must sum to 1.0.
        seed:   RNG seed for reproducible shuffling.

    Returns:
        Mapping of the same keys → subsets of `items` whose lengths
        are approximately `ratios[key] * len(items)`.

    Raises:
        ValueError: If `items` is empty, `ratios` is empty, or ratios
            do not sum to 1.0.

    Example:
        >>> split_dataset(list(range(10)), {"train": 0.8, "val": 0.2})
        {'train': [...8 items...], 'val': [...2 items...]}
    """
    if not items:
        raise ValueError("items must not be empty")
    if not ratios:
        raise ValueError("ratios must not be empty")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {sum(ratios.values())}")

    shuffled = items.copy()
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    keys = list(ratios.keys())
    result: dict[str, list] = {}
    start = 0
    for i, key in enumerate(keys):
        end = n if i == len(keys) - 1 else start + round(ratios[key] * n)
        result[key] = shuffled[start:end] ratios: Mapping of subset-name → fraction. Must sum to 1.0
        start = end
    return result
```

**4.** Rewrite this using guard clauses:

```python
def grade(x):
    if x is not None:
        if isinstance(x, (int, float)):
            if 0 <= x <= 100:
                if x >= 60:
                    return "pass"
                else:
                    return "fail"
    return "invalid"
```

```python
def grade(x):
    if x is None:
        return "invalid"
    if not isinstance(x, (int, float)):
        return "invalid"
    if not (0 <= x <= 100):
        return "invalid"
    if x >= 60:
        return "pass"
    return "fail"
```

---

## 🧠 Key takeaways from Part 1

| Principle | One-liner |
| --- | --- |
| Single responsibility | One function = one verb |
| Small | If it doesn't fit on a screen, split it |
| Name = verb phrase | `normalize_features`, not `process` |
| No hidden side effects | Inputs shouldn't mutate unless the name says so |
| Docstrings | Document the *contract*, especially tensor **shapes** |
| Type hints | Self-document + IDE superpowers + mypy |
| Mutable defaults | **Always** `None` + build inside |
| `*` (keyword-only) | Force callers to name semantic params |
| `/` (positional-only) | Hide internal parameter names |
| Guard clauses | Reject early, flat happy path |

---

## 📍 Where you are

- **Level 0** → Module 1: Python for AI Engineer → Topic 1: Clean, idiomatic Python → **Part 1 of 9 done** ✅

---

## ⏭️ Next up (Part 2)

**Comprehensions & generators** — the Pythonic way to transform data. We'll cover:

- List, dict, and set comprehensions
- Generator expressions and `yield` (the fuel of data loaders)
- When comprehensions *hurt* readability
- Real AI use cases: batching, tokenizing, streaming datasets

**Say "next"** when you're ready, or ask me any follow-up on Part 1 (including the practice problems — I can give you solutions or feedback on your attempts).