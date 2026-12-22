🎓 PART 2 — Comprehensions & Generators

## Why this matters in AI

Every data pipeline you'll ever write is a **transformation**: take a list of examples, filter the bad ones, normalize the good ones, batch them, feed them to the model. That's the entire shape of training code.

Comprehensions and generators are **the Pythonic way to do transformations**. They appear in:

- Tokenizers (`[tok(text) for text in batch]`)
- Dataset maps (`(preprocess(x) for x in dataset)`)
- Batch collation (`{k: torch.stack([d[k] for d in batch]) for k in keys}`)
- Data loaders (`yield`based streaming)
- Metric calculation (`sum(1 for p, t in zip(preds, targets) if p == t)`)

If you write ugly `for`-loops with `append` everywhere, your pipelines will be **3x longer and 2x buggier**. If you master comprehensions and generators, your code reads like a data pipeline should: one clear line per transformation.

We'll cover 7 sub-concepts:

1. List comprehensions — the mental model
2. Filter vs transform (conditional expressions)
3. Dict and set comprehensions
4. Nested comprehensions (and when they become a trap)
5. Generator expressions — lazy evaluation
6. Generator functions with `yield` — the fuel of data loaders
7. When comprehensions **hurt** (the anti-patterns)

Then we finish with **real AI patterns** and practice.

---

## 1.1 List comprehensions — the mental model

### The formula

```python
[<expression> for <item> in <iterable>]
```

Read it as: **"give me `expression`, for each `item` in `iterable`."**

### The mental model (this is the key insight)

Every list comprehension replaces this pattern:

```python
# ❌ Verbose — the "append loop"
result = []
for x in items:
    result.append(transform(x))
```

with this:

```python
# ✅ Idiomatic — the comprehension
result = [transform(x) for x in items]
```

**Rule:** If you see `result = []` followed by `for ... : result.append(...)` — that's a comprehension waiting to happen.

### Basic examples

```python
numbers = [1, 2, 3, 4, 5]

# Square each number
squares = [x ** 2 for x in numbers]           # [1, 4, 9, 16, 25]

# Convert to strings
strings = [str(x) for x in numbers]           # ['1', '2', '3', '4', '5']

# Apply a function
def double(x): return x * 2
doubled = [double(x) for x in numbers]        # [2, 4, 6, 8, 10]
```

### Real AI example: tokenization

```python
# Tokenize a batch of texts with a Hugging Face tokenizer
tokenized = [tokenizer(text)["input_ids"] for text in texts]
```

Compare to the verbose version — the comprehension wins on both **length** and **clarity**.

### The order of reading (IMPORTANT)

Comprehensions read **back-to-front** compared to English. Compare:

```python
[x * 2 for x in numbers]
# reads: "x * 2, for x in numbers"
# English: "twice x, for each x in numbers"
```

Most learners misread it as "for each x in numbers, do x * 2" — which is **the same result**, but knowing the actual reading order matters for **nested** comprehensions and **generators** later.

### The performance note (small but real)

Comprehensions are **slightly faster** than append loops because CPython optimizes them internally (no `LIST_APPEND` method lookup, no loop-variable setup). The difference is ~20–30% on tight loops — not huge, but free.

> **But speed is not the main reason.** The main reason is **readability**. A comprehension *announces* "I'm building a list" in one glance; a loop makes the reader trace through append logic.
> 

---

## 1.2 Filter vs transform (conditional expressions)

Two different things get conflated a lot. Learn the distinction clearly:

### **Filter** — "only include items that pass a test"

Syntax: `if` at the **end**

```python
numbers = [1, 2, 3, 4, 5, 6]
evens = [x for x in numbers if x % 2 == 0]     # [2, 4, 6]
```

Reads as: "give me `x`, for each `x`, **if** `x` is even."

### **Transform** — "map each item through a function"

Syntax: just the expression

```python
squares = [x ** 2 for x in numbers]             # [1, 4, 9, 16, 25, 36]
```

### **Both** — "map, but only the ones that pass"

```python
even_squares = [x ** 2 for x in numbers if x % 2 == 0]   # [4, 16, 36]
```

### The OTHER kind of conditional — the "ternary" inside the expression

This is where beginners get confused. There are **two places** an `if` can appear:

```python
[x if x >= 0 else 0 for x in numbers]
# ^^^^^^^^^^^^^^^^^^^
# this is an EXPRESSION (ternary / conditional expression)
# "include every x, but replace negatives with 0"
```

vs

```python
[x for x in numbers if x >= 0]
#                     ^^^^^^^^
# this is a FILTER (only include positive x's)
```

**They produce different results:**

```python
numbers = [-2, -1, 0, 1, 2]

[x if x >= 0 else 0 for x in numbers]   # [0, 0, 0, 1, 2]   — length 5, negatives clamped
[x for x in numbers if x >= 0]           # [0, 1, 2]         — length 3, negatives dropped
```

### Summary table

| Syntax | Purpose | Length changes? |
| --- | --- | --- |
| `[f(x) for x in xs]` | transform | same |
| `[x for x in xs if cond(x)]` | filter | shorter or same |
| `[f(x) if cond(x) else g(x) for x in xs]` | conditional transform | same |
| `[f(x) for x in xs if cond(x)]` | filter + transform | shorter or same |

> **Rule of thumb:** If the `if` comes *after* the iterable → it's a **filter**. If it comes *before* → it's a **conditional expression** (ternary).
> 

### Real AI example

```python
# Filter out empty or None tokenizations
valid = [t for t in tokenized if t is not None and len(t) > 0]

# Replace short sequences with a pad token (conditional transform)
padded = [t if len(t) >= 4 else [PAD] * 4 for t in tokenized]
```

---

## 1.3 Dict and set comprehensions

Same pattern, different container. Both are **massively** used in AI code.

### Dict comprehension

```python
{<key_expr>: <value_expr> for <item> in <iterable>}
```

```python
names = ["alice", "bob", "carol"]
ages = [30, 25, 40]

# Map name → age
name_to_age = {name: age for name, age in zip(names, ages)}
# {'alice': 30, 'bob': 25, 'carol': 40}
```

### Set comprehension

```python
{<expr> for <item> in <iterable>}
```

```python
words = ["cat", "dog", "cat", "fish"]
unique = {w for w in words}              # {'cat', 'dog', 'fish'}

# Length of unique words only
lengths = {len(w) for w in words}        # {3, 4}
```

### Real AI use: the collate function pattern

One of the most common dict comprehensions in AI code — **collating a batch**:

```python
def collate(batch: list[dict]) -> dict[str, list]:
    """Turn a list of {field: value} dicts into a dict of lists."""
    keys = batch[0].keys()
    return {k: [example[k] for example in batch] for k in keys}

batch = [
    {"input_ids": [1, 2, 3], "label": 0},
    {"input_ids": [4, 5, 6], "label": 1},
]

collate(batch)
# {'input_ids': [[1, 2, 3], [4, 5, 6]], 'label': [0, 1]}
```

That one-line `return` is a dict comprehension containing a list comprehension. Read it back-to-front: "for each key, build a list of that key's values across the batch." You'll write this pattern constantly.

### Real AI use: building a vocabulary

```python
texts = ["the cat sat", "the dog ran", "the cat ran"]

vocab = {word for text in texts for word in text.split()}
# {'the', 'cat', 'sat', 'dog', 'ran'}
```

Note the **double `for`** — that's the nested comprehension pattern we'll cover next.

### Real AI use: hyperparameter sweeps

```python
configs = [
    {"lr": lr, "batch": bs}
    for lr in [1e-3, 1e-4]
    for bs in [16, 32]
]
# [
#   {'lr': 0.001, 'batch': 16},
#   {'lr': 0.001, 'batch': 32},
#   {'lr': 0.0001, 'batch': 16},
#   {'lr': 0.0001, 'batch': 32},
# ]
```

That's **the Cartesian product**, expressed idiomatically. Uses nested `for` inside one comprehension — see next section.

---

## 1.4 Nested comprehensions (and when they become a trap)

### The two kinds of "nested"

This is where people get lost. There are **two** different things people call "nested comprehension":

**(A) Multiple `for` clauses in one comprehension** (a flat list):

```python
pairs = [(x, y) for x in [1, 2] for y in [3, 4]]
# [(1, 3), (1, 4), (2, 3), (2, 4)]
```

Read it as: "give me `(x, y)`, for each `x` in `[1, 2]`, for each `y` in `[3, 4]`." The **leftmost `for` is the outer loop** — exactly like nested `for` loops:

```python
# Equivalent loop
pairs = []
for x in [1, 2]:
    for y in [3, 4]:
        pairs.append((x, y))
```

**(B) A comprehension *inside* another comprehension** (a list of lists):

```python
matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
squared = [[x ** 2 for x in row] for row in matrix]
# [[1, 4, 9], [16, 25, 36], [49, 64, 81]]
```

Here the **inner** comprehension produces each row of the output.

### The flattening pattern (very common in AI)

To flatten a list of lists into one list, use **two `for` clauses** in one comprehension (kind A):

```python
matrix = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
flat = [x for row in matrix for x in row]
# [1, 2, 3, 4, 5, 6, 7, 8, 9]
```

Read: "give me `x`, for each `row` in `matrix`, for each `x` in `row`."

This is a classic interview question ("flatten a list of lists") — memorize the shape.

### Real AI use: flatten a batch of token sequences

```python
batch_tokens = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
flat = [t for seq in batch_tokens for t in seq]
# [1, 2, 3, 4, 5, 6, 7, 8, 9]
```

Used for token-counting, building a global vocab, computing global stats.

### ⚠️ The trap: three levels of nesting

Three nested comprehensions *can* be written, but they become unreadable:

```python
# Don't do this
result = [[[f(x, y, z) for z in zs] for y in ys] for x in xs]
```

**Rule:** More than **two** `for` clauses, or more than **two** levels of nesting → **switch to explicit loops**. Comprehensions are for clarity, not for showing off.

I'll give you a hard rule at the end of the section.

### Real AI use: flattening + filtering together

```python
# Get all tokens of length > 0 from a batch of batches
tokens = [[1, 2], [], [3], [4, 5, 6]]
non_empty = [t for batch in tokens for t in batch if t > 0]
# [1, 2, 3, 4, 5, 6]
```

Notice the `if` is at the **innermost** level — it filters individual `t`, not `batch`. This is where reading back-to-front saves you.

---

## 1.5 Generator expressions — lazy evaluation

This is the **most important** idea in Part 2. Pay close attention.

### The syntax

A generator expression looks like a list comprehension but uses **parentheses** instead of brackets:

```python
# List comprehension — eager (builds the whole list NOW)
squares_list = [x ** 2 for x in range(1_000_000)]

# Generator expression — lazy (builds nothing until you ask)
squares_gen = (x ** 2 for x in range(1_000_000))
```

### What "lazy" means

- **List comprehension**: builds all 1,000,000 values **immediately**, holds them in memory.
- **Generator expression**: produces values **one at a time, on demand**, uses **constant memory** (O(1) regardless of size).

```python
>>> squares_list = [x ** 2 for x in range(1_000_000)]
>>> squares_gen = (x ** 2 for x in range(1_000_000))
>>> import sys
>>> sys.getsizeof(squares_list)
8000056            # ~8 MB — because a million ints are stored
>>> sys.getsizeof(squares_gen)
200                # 200 bytes — REGARDLESS of how many items it would produce
```

### How you consume a generator

A generator is **iterable** but not **indexable**:

```python
gen = (x ** 2 for x in range(5))

# ✅ You can iterate over it
for v in gen:
    print(v)          # 0, 1, 4, 9, 16

# ✅ You can convert it to a list (this materializes it)
list(gen)             # [0, 1, 4, 9, 16]   ← but ONLY the first time!

# ❌ You CANNOT index it
gen[0]                # TypeError: 'generator' object is not subscriptable

# ❌ And you can't iterate twice — it's EXHAUSTED after one pass
list(gen)             # []   ← empty! It's already been consumed
```

**This is the biggest gotcha with generators.** They're like a **stream** that flows once. Once you've consumed it, it's gone.

> **Analogy:** A list is a **filing cabinet** — you can open it, read any drawer, read all drawers, come back tomorrow, read again. A generator is a **water pipe** — the water flows once through; once it's gone, it's gone.
> 

### When generators shine (AI use cases)

**Streaming a dataset**: you don't want to load 1M examples into RAM just to iterate over them.

```python
def read_dataset(path):
    """Stream examples from a large file, one at a time."""
    with open(path) as f:
        for line in f:
            yield json.loads(line)

for example in read_dataset("huge.jsonl"):
    process(example)   # only one example in memory at a time
```

**Chained transformations**: even without `yield`, generator expressions chain lazily:

```python
# Nothing computed yet — everything is lazy
numbers = (x for x in range(10_000_000))
squares = (x ** 2 for x in numbers)
evens = (x for x in squares if x % 2 == 0)

# This triggers the whole pipeline, computing one value at a time
total = sum(evens)
```

The whole pipeline uses ~**200 bytes** of memory, regardless of whether it's 10 or 10 billion numbers.

**Feeding to `sum` / `max` / `any` / `all`**: these consume generators lazily and never build a list.

```python
# Count how many predictions match targets — no list built
correct = sum(1 for p, t in zip(preds, targets) if p == t)

# Is any prediction None?
has_none = any(p is None for p in preds)

# Are all predictions positive?
all_pos = all(p > 0 for p in preds)
```

**Notice**: I used `sum(1 for ...)` instead of `sum([1 for ...])`. **Drop the brackets** when passing a generator to a function — it's always more memory-efficient and often more readable.

### `sum(1 for ...)` — the counting idiom

```python
# ❌ Wasteful — builds a list of 1's
count = sum([1 for x in xs if cond(x)])

# ✅ Efficient — streams a 1 at a time
count = sum(1 for x in xs if cond(x))
```

Both are valid; the second is more idiomatic.

### ⚠️ The other gotcha: late binding

Generators capture variables **by reference**, not by value. This bites in loops:

```python
# ⚠️ BUG
funcs = [(lambda: x) for x in range(3)]
[f() for f in funcs]   # [2, 2, 2]  ← all three look up the FINAL x = 2

# ✅ FIX — bind x as a default
funcs = [(lambda x=x: x) for x in range(3)]
[f() for f in funcs]   # [0, 1, 2]
```

The generator (or lambda) sees `x` — not the *value* of `x` at creation time — but the *variable*, which by the end holds `2`. Same bug exists in list comprehensions.

> **Rule:** If a generator or lambda captures a loop variable and you're storing it for later, bind it as a default (`lambda x=x: ...`) or use a helper function.
> 

---

## 1.6 Generator functions with `yield` — the fuel of data loaders

`yield` is the **statement** that turns an ordinary function into a generator. You'll see it everywhere in AI code because **that's how data loaders work**.

### The mental model

```python
def my_generator():
    yield 1
    yield 2
    yield 3
```

**What happens when you call it?**

```python
>>> g = my_generator()
>>> g
<generator object my_generator at 0x...>    # nothing has run yet!
>>> next(g)
1                                             # runs up to first yield, then PAUSES
>>> next(g)
2                                             # resumes, runs to second yield
>>> next(g)
3
>>> next(g)
StopIteration                                 # function finished
```

**The critical insight:** calling a generator function **does not run any code**. It returns a **generator object** that runs the code lazily, pausing at each `yield`.

### The two big ideas

1. **Pause and resume:** `yield` returns a value and *freezes* the function's state (local variables, position) until the next `next()` call.
2. **Infinite streams are possible:** since it computes one value per `next()`, the generator can be infinite.

```python
def naturals():
    """All natural numbers — infinite!"""
    n = 0
    while True:
        yield n
        n += 1

# Take the first 5 — only 5 are ever computed
from itertools import islice
list(islice(naturals(), 5))   # [0, 1, 2, 3, 4]
```

### Real AI use: batch generator

This is a **ubiquitous** pattern. Training data is infinite (or huge), but the model wants **batches**:

```python
def batches(items, batch_size):
    """Yield lists of `batch_size` items from `items`."""
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]

for batch in batches(range(10), 3):
    print(batch)
# [0, 1, 2]
# [3, 4, 5]
# [6, 7, 8]
# [9]          ← the last, smaller batch
```

### Real AI use: streaming training loop

Putting it together — streaming a huge dataset through a model **without ever loading it all**:

```python
def iter_examples(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)

def batches(iterator, batch_size):
    batch = []
    for example in iterator:
        batch.append(example)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch

def train(model, path, batch_size):
    for batch in batches(iter_examples(path), batch_size):
        loss = train_step(model, batch)
        print(f"loss = {loss:.4f}")
```

The whole file never needs to fit in RAM. This is **exactly** how `torch.utils.data.DataLoader` works internally.

### `yield` vs `return`

```python
def return_version():
    return [1, 2, 3]        # builds the whole list, returns it once

def yield_version():
    yield 1
    yield 2
    yield 3                 # produces values one at a time, can be called again
```

- `return` **ends** the function (once).
- `yield` **pauses** the function (can happen many times).

### ⚠️ `return` inside a generator

You *can* `return` inside a generator — it **stops** the generator (signals `StopIteration`). The return value is (mostly) ignored, unless someone calls `.value` on the `StopIteration` exception. In 99% of cases, just use `return` with no value to mean "stop here."

```python
def take_until_negative(numbers):
    for n in numbers:
        if n < 0:
            return       # stop — no more yields
        yield n

list(take_until_negative([1, 2, 3, -1, 4]))   # [1, 2, 3]
```

### The `yield from` shortcut

To yield everything from another iterable, use `yield from` — it's **faster** than a `for` loop with `yield`, and shorter:

```python
# ❌ More verbose
def all_tokens(sequences):
    for seq in sequences:
        for tok in seq:
            yield tok

# ✅ Same thing, cleaner
def all_tokens(sequences):
    for seq in sequences:
        yield from seq
```

Used to chain generators — think of it as "**delegate** yielding to a sub-generator."

### Generator memory in one sentence

> A generator holds **one item in memory at a time**, plus the state needed to compute the next one. That's it. This is why they scale to terabytes.
> 

---

## 1.7 When comprehensions **hurt** (the anti-patterns)

Comprehensions are great tools — but **tools have limits**. Learn them, or you'll write unreadable code.

### Anti-pattern 1: The too-long comprehension

```python
# ❌ WHAT does this do?
result = [f(x, y) if cond(x, y) else g(x) for x, y in pairs if x is not None and y > 0 for _ in range(repeats)]
```

Anything longer than **~80 characters**, or with more than **one `if`**, or more than **two `for` clauses** → **switch to a loop**.

```python
# ✅ Clear
result = []
for x, y in pairs:
    if x is None or y <= 0:
        continue
    for _ in range(repeats):
        result.append(f(x, y) if cond(x, y) else g(x))
```

**Rule of thumb:** If you'd have to explain the comprehension in a comment, it's not a comprehension — it's a puzzle.

### Anti-pattern 2: Comprehension for side effects

```python
# ❌ Using a comprehension to call functions for their SIDE EFFECT
[print(x) for x in items]
[log(msg) for msg in messages]
```

**This is wrong.** Comprehensions are for **building a collection**. If you're discarding the result, use a plain loop:

```python
# ✅
for x in items:
    print(x)

for msg in messages:
    log(msg)
```

Why it's wrong:

- It **builds a full list** you throw away (memory waste).
- It misleads readers — they expect a comprehension to *produce* something.
- Linters flag it. (Pylint: "expression is not assigned.")

### Anti-pattern 3: Nested comprehensions that need to be a loop

```python
# ⚠️ Hard to read
result = [[f(x, y) for y in ys if g(x, y)] for x in xs if h(x)]
```

That's **two** comprehensions nested, with filters at **both** levels. It's valid, but a reader needs to parse carefully. Compare to:

```python
# ✅ Clear
result = []
for x in xs:
    if not h(x):
        continue
    row = [f(x, y) for y in ys if g(x, y)]
    result.append(row)
```

The **outer** level becomes a loop, the **inner** stays a comprehension. This is the sweet spot.

### Anti-pattern 4: Using a comprehension when you don't need the result

```python
# ❌ Builds a huge list you don't need
total = sum([x ** 2 for x in range(1_000_000)])

# ✅ Same total, constant memory
total = sum(x ** 2 for x in range(1_000_000))
```

**Rule:** When passing a comprehension to a **reducing function** (`sum`, `max`, `min`, `any`, `all`, `len`, `sorted`, `tuple`, `set`, `dict`), **drop the brackets** — pass the generator directly.

### Anti-pattern 5: The "clever" one-liner

```python
# ❌ Trying to be clever — "look how much I can do in one line"
result = [y for xs in data for x in xs for y in x.split(",") if y and y.isdigit() and int(y) > 0]
```

**Clever code is a debt.** Six months from now, you'll stare at this for 15 minutes before you remember what it does. Break it up.

### The hard rules (memorize these)

| Rule | OK | Not OK |
| --- | --- | --- |
| **`for` clauses** | 1 or 2 | 3+ → use loops |
| **`if` clauses** | 0 or 1 | 2+ → use loops |
| **Nesting depth** | 1 (or 2 for matrices) | 3+ → use loops |
| **Line length** | ≤ 80 chars (PEP 8) | longer → break up |
| **Side effects** | never | never |
| **Reducing functions** | generator expression (no `[]`) | list comp with `[]` |

---

## 1.8 Real AI patterns — putting it together

Let's look at three **realistic** patterns you'll write constantly.

### Pattern A: The pipeline chain

```python
texts = ["Hello world", "Hello", "  Python  ", "", None]

# Clean texts: strip, drop empty/None, lowercase
cleaned = [
    t.strip().lower()
    for t in texts
    if t is not None
]
# ['hello world', 'hello', 'python', '']
# ← oops, '' still there — the filter ran on the ORIGINAL 'texts'
```

Notice the subtle order bug: `t is not None` runs on `t`, not on `t.strip()`. To filter on the **transformed** value, split into two passes:

```python
cleaned = [t.strip().lower() for t in texts if t is not None]
cleaned = [t for t in cleaned if t]   # drop empty strings
```

Or, if you want it in one pass, use a loop:

```python
cleaned = []
for t in texts:
    if t is None:
        continue
    t2 = t.strip().lower()
    if t2:
        cleaned.append(t2)
```

**This is a "when comprehensions hurt" moment**: the loop is clearer because the filter depends on the transform.

### Pattern B: Collate a batch (every DataLoader does this)

```python
def collate(batch: list[dict]) -> dict[str, list]:
    """Turn list-of-dicts into dict-of-lists."""
    return {k: [ex[k] for ex in batch] for k in batch[0]}
```

Read it back-to-front: "give me, for each `k` in the first example's keys, a list of `ex[k]` across all examples." This is the **single most common dict comprehension** in AI code.

### Pattern C: Stream a dataset with a generator

```python
def iter_batches(path, batch_size):
    """Stream batches of examples from a JSONL file."""
    batch = []
    with open(path) as f:
        for line in f:
            batch.append(json.loads(line))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch
```

### Pattern D: Compute metrics (all in one pass)

```python
# How many predictions were correct?
correct = sum(1 for p, t in zip(preds, targets) if p == t)

# How many were None?
missing = sum(1 for p in preds if p is None)

# Are all predictions confident enough?
confident = all(conf >= threshold for conf in confidences)

# First prediction that's wrong
first_wrong = next((i for i, (p, t) in enumerate(zip(preds, targets)) if p != t), None)
```

Notice the last one — `next(gen, default)` is the "**find first match**" idiom:

```python
next((<expr> for <item> in <iterable> if <cond>), default)
```

That's the Pythonic "find first" pattern, and it's **lazy** — stops at the first match.

---

## 🧪 Practice problems

Do these in a file. Don't copy-paste the solutions — type them yourself.

**1.** Convert each loop into a comprehension:

```python
# a)
squares = []
for n in range(10):
    squares.append(n ** 2)

# b)
words = []
for w in ["Hello", "", "World", ""]:
    if w:
        words.append(w.lower())

# c)
lengths = {}
for w in ["cat", "dog", "elephant"]:
    lengths[w] = len(w)
```

```python
a = [n**2 for n in range(10)]
b = [w.lower() for w in ["Hello", "", "World", ""] if w]
c = {w: len(w) for w in ["cat", "dog", "elephant"]}
```

**2.** Flatten this list of lists into one list using a single comprehension:

```python
nested = [[1, 2], [3, 4, 5], [6]]
# → [1, 2, 3, 4, 5, 6]
n = [y for x in nested for y in x]
print(n)
```

**3.** Write a **generator function** `read_lines_with_word(path, word)` that:

- Opens a file
- Yields each line that contains `word` (case-insensitive)
- Doesn't load the whole file into memory
- Uses `yield`

```python
def read_lines_with_word(path: str, word: str) -> "generator of str":
    """Yield each line of `path` containing `word` (case-insensitive)."""
    target = word.lower()
    with open(path) as f:
        for line in f:
            if target in line.lower():
                yield line
```

**4.** What does this print, and why? (Think carefully before running.)

```python
gen = (x * 2 for x in [1, 2, 3])
print(list(gen))
print(list(gen))

# ans
[2, 4, 6]
[]
```

**5.** Explain in one sentence why each is wrong, then fix it:

```python
# a)
[print(x) for x in [1, 2, 3]]

# b)
total = sum([x ** 2 for x in range(10_000_000)])

# c)
values = [x for x in items if x > 0 if x < 10 if x % 2 == 0]
```

```python
# a)
# print(x) is wrong here instead of this it have to
[x for x in [1,2,3]]

# b)
# the wrong part here that the list comprehension which have to be execute 
# first before sum execute and the 10 million list is like a nightmare to create the list
# so we have do it without []
total = sum(x**2 for x in range(10_000_000))

# c)
# we have to remove that much if condtions and make it in a simple way
values = [x for x in items if 0 < x < 10 and x % 2 == 0]
```

**6.** Write a generator `chunks(iterable, size)` that yields lists of at most `size` items — the same as `batches` above, but works on **any iterable** (not just sequences with `len`). **Bonus**: the last chunk may be shorter. Don't use `itertools` for this one — write it manually.

```python
def chunks(iterable, size: int):
    """Yield successive lists of at most `size` items from `iterable`.

    The final chunk may be shorter than `size`. Works on any iterable,
    including generators and file handles.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    chunk: list = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []          # fresh box
    if chunk:                   # ship the leftover, if any
        yield chunk
```

**7. (Challenge)** Given `list_of_dicts = [{"a": 1, "b": 2}, {"a": 3, "b": 4}, {"a": 5, "b": 6}]`, write the comprehension that produces `{"a": [1, 3, 5], "b": [2, 4, 6]}`. (This is the collate pattern — try to write it from memory.)

```python
result = {}
for key in ["a", "b"]:               # ← for each COLUMN
    values = []
    for d in list_of_dicts:          # ← walk down the rows
        values.append(d[key])        # ← grab this row's cell in this column
    result[key] = values             # ← store the finished column

print(result)
# {'a': [1, 3, 5], 'b': [2, 4, 6]}
```

Send me your answers when done, or if you want to check your thinking first, ask me — I can give hints for any of them. Alternatively, say **"next"** to move on to **Part 3: Exceptions & error handling** — but I strongly recommend doing at least Q2, Q3, and Q4 first, because they cover the **core ideas** of the part.

---

## 🧠 Key takeaways from Part 2

| Concept | One-liner |
| --- | --- |
| List comp replaces `append` loops | `[f(x) for x in xs]` |
| Filter vs ternary | `if` *after* iterable = filter; `if` *before* = ternary |
| Dict / set comps | Same syntax, `{}` instead of `[]`, key:value or unique |
| Nested `for` clauses | Outer loop = leftmost `for` |
| Flatten idiom | `[x for row in matrix for x in row]` |
| Generator expressions | `(f(x) for x in xs)` — lazy, constant memory |
| Generators are single-use | Exhausted after one pass — plan accordingly |
| `yield` pauses | Calling a generator fn runs **no code** until `next()` |
| `yield from` | Delegate to a sub-iterable, faster than a loop |
| Drop the brackets | `sum(x for x in xs)` > `sum([x for x in xs])` |
| Cap the complexity | 2 `for` clauses max, 1 `if` max, ≤ 80 chars |
| Side effects | Never use comprehensions for them; use loops |

---

## 📍 Where you are

- **Level 0** → Module 1: Python for AI Engineer → Topic 1: Clean, idiomatic Python → **Part 2 of 9 done** ✅

---

## ⏭️ Next up (Part 3)

**Exceptions & error handling** — how to write pipelines that fail **loudly**, **early**, and **informatively**:

- `try` / `except` / `else` / `finally` — the four-part structure
- **Never** `except Exception: pass` — the cardinal sin
- Custom exceptions — the right way to signal domain errors
- `raise ... from ...` — chaining exceptions for context
- When to **raise** vs **return None** vs **log and continue**
- The "fail-fast" principle in ML pipelines
- `assert` — when to use (and when NOT to)

Say **"next"** when ready. Or send your practice answers first — I can give feedback either way. 🚀