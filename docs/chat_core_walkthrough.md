# Understanding the chat core, one step at a time

This guide explains the Python in the routed chat core. You can read it beside
the source files. The examples are taken from the implementation or are clearly
marked as smaller teaching examples.

Start with sections 1 through 5. Those explain the main workflow. Come back to
the model, retrieval, and testing details after the main function makes sense.

## 1. What the code is doing

For each question, the application does four things:

1. Validate the incoming message and generation settings.
2. Use `RAG` when the request explicitly asks for personal evidence. Ask Qwen
   to choose `RAG` or `DIRECT` for the remaining requests.
3. Add retrieved knowledge when the route is `RAG`.
4. Ask Qwen to produce the final answer in my first-person voice.

There can be two Qwen generation calls, one for the route and one for the
answer. Both use the same loaded model. The routing call temporarily disables
my LoRA adapter. The final answer uses it. On the RAG path, a separate small
embedding model turns the question into a vector for retrieval.

```mermaid
flowchart TD
    Input[Incoming message] --> Validate[Validate ChatRequest]
    Validate --> Route[Check for personal evidence, then classify if needed]
    Route -->|RAG| Retrieve[Retrieve knowledge chunks]
    Retrieve --> Answer[Qwen writes the final answer]
    Route -->|DIRECT| Answer
    Answer --> Response[Return ChatResponse]
```

The files have different jobs:

| File | Job |
| --- | --- |
| [chat.py](../backend/chat.py) | Coordinates validation, routing, prompt selection, and answering. |
| [inference.py](../backend/inference.py) | Loads the model and runs text generation. |
| [rag.py](../backend/rag.py) | Retrieves knowledge and puts it into messages for Qwen. |
| [handler.py](../backend/handler.py) | Accepts a job delivered by RunPod. |
| [app.py](../backend/app.py) | Accepts an HTTP request delivered to FastAPI. |
| [run_eval.py](../scripts/run_eval.py) | Sends evaluation questions through the same workflow and saves results. |

RunPod and FastAPI are alternative ways of entering the workflow. In this
implementation, the FastAPI app runs model inference in its own process; it
does not forward its requests to a RunPod endpoint.

## 2. The basic syntax you will see repeatedly

### Names, values, and function calls

```python
route = "RAG"
```

`=` assigns a value to a name. Here, `route` refers to the string `"RAG"`.

```python
route = route_message(request.message, generate)
```

The parentheses mean “call this function.” Python calls `route_message`, waits
for its returned value, and assigns that value to `route`.

`request.message` means “the `message` attribute belonging to the `request`
object.” An object groups related data and behavior under one value.

Compare these two expressions:

```python
generate_text
generate_text(messages, max_new_tokens=100, temperature=0, top_p=1)
```

The first refers to the function itself. The second calls the function.
This distinction matters because our workflow can accept a function as input.

### Dictionaries and lists

```python
message = {"role": "user", "content": "Hello"}
messages = [message]
```

Curly braces here create a dictionary: named keys associated with values.
Square brackets here create a list: an ordered collection of values.

```python
message["content"]
messages[0]
```

The brackets now access existing values. `message["content"]` gets a dictionary
value by its key. `messages[0]` gets the first list item. Python starts indexing
at zero.

### Type annotations

```python
def route_message(message: str, generate: Callable[..., str]) -> Route:
    supplied_text_task = SUPPLIED_TEXT_TASK.match(message)
    instruction = supplied_text_task.group() if supplied_text_task else message
    if PERSONAL_EVIDENCE.search(instruction):
        return "RAG"

    route = generate(
        [{"role": "system", "content": ROUTER_PROMPT},
         {"role": "user", "content": message}],
        max_new_tokens=ROUTER_MAX_NEW_TOKENS,
        temperature=0,
        top_p=1,
        use_adapter=False,
    )
    label = route.strip().upper() if isinstance(route, str) else ""
    if label == "DIRECT":
        return "DIRECT"
    if label != "RAG":
        logger.warning("Unrecognized chat route. Using RAG.")
    return "RAG"
```

Read the first line as:

> Define a function named `route_message`. It receives a string called
> `message` and a callable called `generate`. It returns a route.

The colon after a parameter introduces its expected type. The `->` introduces
the expected return type. These are type annotations: they help readers and
development tools understand the code. Ordinary Python function annotations do
not automatically validate or convert values at runtime.

The colon at the end of the `def` line starts the function body. Indentation
determines which lines belong to that body. `return` ends the function and
sends a value back to its caller.

## 3. Reading the imports and data definitions in chat.py

### Imports bring existing names into this file

```python
from functools import partial
from backend.inference import generate_text
```

The first imports a helper from Python's standard library. The second imports
a function from this repository: `backend/inference.py`.

Importing `generate_text` makes the function available. It does not call that
function. The heavy model loading happens later, inside `load_model()`.

### Literal describes the allowed route names

```python
Route = Literal["RAG", "DIRECT"]
```

`Route` is a type alias: a name for a type description. `Literal` means the
allowed values are these exact strings. The capitalization matters.

The alias describes the allowed values. `route_message` returns one of those
two strings, and Pydantic validates the route field in `ChatResponse`.

### Capitalized names hold shared settings

```python
ROUTER_MAX_NEW_TOKENS = 8
```

All-capital names conventionally represent constants or shared configuration.
Python does not make them immutable because of their capitalization.

`ROUTER_PROMPT` is a long string enclosed in triple quotes. Triple quotes let a
string span multiple lines. Its contents are instructions for Qwen, rather than
Python instructions.

### ChatRequest is a validated record

```python
class ChatRequest(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True,
        allow_inf_nan=False, validate_default=True,
    )

    message: str = Field(min_length=1)
    max_new_tokens: int = Field(default=DEFAULT_MAX_NEW_TOKENS, ge=1, le=1000)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.9, gt=0, le=1)
```

`class` defines a kind of object. `(BaseModel)` means `ChatRequest` inherits
behavior from Pydantic's `BaseModel`, including validation and conversion to a
dictionary. We describe its fields; Pydantic supplies the machinery for creating
and checking instances.

```python
request = ChatRequest(message="Explain gradient accumulation.")
print(request.message)
print(request.temperature)
```

This creates a `ChatRequest` object. The message comes from the argument; the
temperature is `0.7` because that field has a default.

`Field(...)` adds rules to a field:

| Expression | Meaning |
| --- | --- |
| `message: str` | The message must be a string. |
| `min_length=1` | It must contain at least one character after configured trimming. |
| `default=0.7` | Use 0.7 when the field is omitted. |
| `ge=1` | Greater than or equal to 1. |
| `le=1000` | Less than or equal to 1000. |
| `gt=0` | Greater than zero. |

The `model_config` settings mean:

- `strict=True`: reject incompatible types rather than converting strings such
  as `"100"` into integers.
- `extra="forbid"`: reject fields we have not defined.
- `str_strip_whitespace=True`: trim surrounding whitespace from strings.
- `allow_inf_nan=False`: reject infinite numbers and NaN, which means “not a number.”
- `validate_default=True`: check default values against the field rules too.

A default handles an omitted optional setting. An invalid supplied setting is
still an error. For example, an explicitly supplied `max_new_tokens=5000` is
rejected instead of being reduced to 1000.

### ChatResponse describes the output

```python
class ChatResponse(BaseModel):
    answer: str
    route: Route
    model_name: str
    adapter_dir: str
    deployment_env: str
```

This is another validated record, describing what leaves the workflow. We can
access its fields with `response.answer` and `response.route`, or turn the record
into a dictionary with `response.model_dump()`.

`.model_dump()` returns a Python dictionary. The web framework or RunPod SDK
handles turning that dictionary into JSON for transmission.

## 4. How the routing function works

The function first checks for wording such as “your research” or “what did you
build.” For a rewrite or summary with text supplied after a colon, that check
looks at the instruction. When the evidence check matches, the function returns
`RAG` immediately.

Otherwise, `route_message` sends two messages to `generate`:

- A `system` message containing the classification instructions.
- A `user` message containing the question to classify.

The generation arguments limit the output to eight new tokens, use greedy
decoding through `temperature=0`, and disable the persona adapter.

### Callable means a function-like value

```python
generate: Callable[..., str]
```

This annotation means “something we can call that returns a string.” The `...`
means this annotation does not spell out its parameters. It does not mean there
is missing code to fill in.

Usually `generate` is our real `generate_text` function. In tests, it can be a
fake function that returns predetermined strings. This lets us test routing and
dispatch without loading Qwen.

### Normalizing the model's label

```python
label = route.strip().upper() if isinstance(route, str) else ""
```

`.strip()` removes outer whitespace and `.upper()` normalizes capitalization.
For example, `" direct\n"` becomes `"DIRECT"`. An unrecognized label such as
`"DIRECT because it is general"` logs a warning and uses `RAG` so the answer
can consult evidence. The labeled evaluation measures whether a valid route
was the right choice for the question.

## 5. Walking through answer_chat

This is the main coordinating function. Read it as a short sequence of actions.

### The function signature

```python
def answer_chat(
    request: ChatRequest,
    *,
    adapter_dir: str = ADAPTER_DIR,
    generate: Callable[..., str] = generate_text,
) -> ChatResponse:
    generate = partial(generate, adapter_dir=adapter_dir)
    route = route_message(request.message, generate)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request.message},
    ]
    if route == "RAG":
        messages = build_rag_messages(request.message, SYSTEM_PROMPT, top_k=4)
    answer = generate(
        messages,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        use_adapter=True,
    )
    assert isinstance(answer, str) and answer.strip(), "The model returned an empty answer."
    return ChatResponse(
        answer=answer,
        route=route,
        model_name=MODEL_NAME,
        adapter_dir=adapter_dir,
        deployment_env=DEPLOYMENT_ENV,
    )
```

The standalone `*` in the parameter list means subsequent arguments must be
provided by name. These calls are allowed:

```python
response = answer_chat(request)
response = answer_chat(request, adapter_dir="outputs/v002-qwen-stefan-lora")
```

Passing the adapter directory as an unnamed second argument would raise a
`TypeError`. Requiring the name makes calls easier to read.

`generate=generate_text` sets the default function. Because there are no
parentheses after `generate_text`, we are passing the function itself, not
running it while defining `answer_chat`.

### Binding the adapter directory with partial

```python
generate = partial(generate, adapter_dir=adapter_dir)
```

`partial` creates a callable with an argument already supplied. It does not
generate text or load the model at this point.

Here is a smaller teaching example:

```python
from functools import partial

def multiply(number, factor):
    return number * factor

double = partial(multiply, factor=2)
print(double(5))  # 10
```

`double(5)` calls `multiply(5, factor=2)`. In our real code, the new `generate`
callable remembers `adapter_dir`, so both model calls receive the same adapter
location without repeating that argument in each call.

Reassigning the local name `generate` does not alter the original function in
`inference.py`.

### Choosing the messages

The initial `messages` list contains the persona instructions and user question.
That is everything needed for the DIRECT path.

```python
if route == "RAG":
    messages = build_rag_messages(request.message, SYSTEM_PROMPT, top_k=4)
```

`==` compares two values. Unlike `=`, it does not assign anything.

When the route is RAG, we replace the list with messages containing the same
persona instructions plus retrieved context and the question. `top_k=4` requests
up to four selected knowledge chunks.

When the route is DIRECT, this block is skipped and the original list is used.
Both paths then reach the same answer-generation call. That is why we do not
need a second copy of the answering code inside an `else` block.

### Checking and returning the answer

```python
assert isinstance(answer, str) and answer.strip(), "The model returned an empty answer."
```

`isinstance(answer, str)` checks the value's type. `.strip()` produces a string
without surrounding whitespace. An empty string counts as false in a condition;
a nonempty string counts as true.

`and` short-circuits: Python evaluates the right side only if the left side is
true. That avoids calling `.strip()` on a value that is not a string.

Finally, `ChatResponse(...)` creates the output record and `return` sends it back
to RunPod, FastAPI, or the evaluation script.

## 6. How inference.py loads and reuses Qwen

### The cache decorator

```python
@lru_cache(maxsize=1)
def load_model(adapter_dir: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    assert torch.cuda.is_available(), "4-bit Qwen inference requires CUDA."
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    assert tokenizer.pad_token_id is not None, "The adapter tokenizer needs a pad token."
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return model, tokenizer
```

The `@...` syntax is a decorator. A decorator wraps a function to add behavior.
This one remembers the result of the most recent cached call.

The first call for an adapter directory loads the model and tokenizer. Repeated
calls using that same cache key reuse those objects. The cache belongs to this
Python process; it is not saved to disk and does not survive a process restart.
`maxsize=1` means the cache retains one argument/result entry.

The imports are inside the function because the heavy model packages are needed
when loading inference resources. Importing `backend.chat` by itself therefore
does not load those packages or download a model.

Read the loading operations as:

1. Confirm CUDA is available for our configured inference setup.
2. Load the tokenizer from the adapter location and confirm it has a padding token.
3. Load the base model with the chosen quantization settings.
4. Attach the LoRA adapter and put the model into evaluation mode.
5. Return the model and tokenizer together.

`BitsAndBytesConfig(...)` creates a configuration object passed into the model
loader. It requests four-bit NF4 weights, bfloat16 computation, and double
quantization. `device_map="auto"` asks the loader to choose placement on the
available devices. These are library settings, not special Python syntax.

`model.eval()` configures evaluation behavior, such as disabling training-time
dropout. It does not by itself select greedy decoding.

### Returning and unpacking two values

```python
model, tokenizer = load_model(adapter_dir)
```

The loader's `return model, tokenizer` creates a two-item tuple. The assignment
unpacks those two items into two names.

## 7. How generate_text runs the model

### with manages setup and cleanup

```python
with _generation_lock, torch.inference_mode():
    model, tokenizer = load_model(adapter_dir)
```

`with` uses a context manager: something that manages entering and leaving a
block. The comma enters two context managers for the same block.

- `_generation_lock` allows one Qwen generation at a time within this process.
- `torch.inference_mode()` disables gradient tracking and related bookkeeping
  for inference.

The lock matters because enabling and disabling PEFT adapters changes shared
model state. The context manager releases the lock even if generation raises
an exception. Cleanup does not swallow that exception.

A leading underscore in `_generation_lock` is a naming convention meaning
“internal implementation detail.” It is not enforced access control.

### Text becomes token tensors

```python
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
```

The first call formats the message list into Qwen's expected conversation text.
`tokenize=False` asks for text at this stage. `add_generation_prompt=True` adds
the marker indicating that an assistant response should come next.

The second call converts that text into token IDs and associated tensors.
`"pt"` requests PyTorch tensors. `.to(model.device)` moves those tensors to the
device used by the model. Chaining with `.` means “call this method on the
object returned by the previous operation.”

### A dictionary holds generation settings

```python
settings = {
    "max_new_tokens": max_new_tokens,
    "do_sample": temperature > 0,
    "pad_token_id": tokenizer.pad_token_id,
    "repetition_penalty": REPETITION_PENALTY,
}
if temperature > 0:
    settings.update(temperature=temperature, top_p=top_p)
```

`temperature > 0` evaluates to `True` or `False`, which becomes the value of
`do_sample`. A temperature of zero selects greedy generation in this workflow.
Positive temperatures enable sampling and add its temperature and top-p settings.
`.update(...)` adds or replaces entries in the dictionary.

The router uses greedy generation. The final answer uses the request's settings.

### Choosing an adapter context

```python
with nullcontext() if use_adapter else model.disable_adapter():
    output = model.generate(**inputs, **settings)
```

The expression `A if condition else B` chooses one value. Here, it chooses which
context manager to use:

- When `use_adapter` is true, `nullcontext()` leaves adapter state alone.
- When it is false, `model.disable_adapter()` temporarily disables the adapter
  and restores its previous state when the block ends, including after an error.

`nullcontext()` is useful because the generation call can be written once.

### Double stars unpack dictionaries into named arguments

```python
output = model.generate(**inputs, **settings)
```

`**` in a function call expands a dictionary into keyword arguments. A smaller
teaching example is:

```python
def describe(name, role):
    return f"{name}: {role}"

details = {"name": "Stefan", "role": "AI/ML engineer"}
print(describe(**details))
```

That call is equivalent to `describe(name="Stefan", role="AI/ML engineer")`.
Our generation call supplies token tensors from `inputs` and generation options
from `settings`. Overlapping keyword names would be an error.

### Slicing removes the input tokens

```python
generated = output[0][inputs["input_ids"].shape[-1]:]
return tokenizer.decode(generated, skip_special_tokens=True).strip()
```

For this decoder-only model, the output contains the input tokens followed by
new tokens. We want the newly generated part.

- `output[0]` selects the first sequence in the output batch.
- `inputs["input_ids"]` accesses the input token tensor.
- `.shape[-1]` gets its last dimension, which is the input sequence length.
- `[start:]` slices from `start` through the end.

For example, `[10, 11, 12, 90, 91][3:]` produces `[90, 91]`. The final line
decodes the selected token IDs back into text, omits special token markers,
trims surrounding whitespace, and returns the string.

## 8. The retrieval code in rag.py

The retrieval algorithm already existed. The chat core now calls it only when
the chosen route is RAG. Its main steps are:

1. Load the embedding model, FAISS index, and chunk records once.
2. Embed the question into a numeric vector.
3. Find candidate knowledge chunks by vector similarity.
4. Add a small keyword-overlap boost, sort, and select the top chunks.
5. Include their source labels and text in the messages sent to Qwen.

These Python expressions are useful to recognize while reading it:

| Expression | Meaning in this file |
| --- | --- |
| `_embedder = None` | The resource has not been initialized yet. |
| `global _embedder, _index, _chunks` | Assignments in this function update the module-level names. |
| `if _embedder is not None: return` | Stop loading when the shared resources are already initialized. |
| `json.load(f)` | Read JSON from an open file into Python values. |
| `index.ntotal == len(chunks) > 0` | Assert both that counts match and that the count is positive. |
| `_embedder, _index, _chunks = embedder, index, chunks` | Assign the three successfully initialized resources together. |
| `for rank, idx in enumerate(indices[0])` | Loop through results while unpacking each position and index. |
| `candidates[:top_k]` | Take at most the first `top_k` candidates. |
| `"\n\n---\n\n".join(retrieved)` | Combine strings, inserting that separator between them. |

The chained comparison is equivalent to
`index.ntotal == len(chunks) and len(chunks) > 0`.

Initialization builds local variables and checks the counts before assigning
the shared resources. If loading fails, the shared cache is not left marked as
successfully initialized. A separate lock protects this initialization.

### Comprehensions and lambda

```python
terms = {
    token
    for token in re.findall(r"[a-z0-9]+", text.lower())
    if len(token) > 2 and token not in STOPWORDS
}
```

This is a set comprehension. It loops through matched words, keeps words that
pass the condition, and collects unique values. The `r` prefix marks a raw
string, useful for regular-expression patterns. `re.findall` finds pieces of
text matching that pattern.

```python
candidates.sort(reverse=True, key=lambda item: item[0])
```

`lambda item: item[0]` is a small unnamed function that returns the first value
in each candidate tuple. The sort uses that value as its key. `reverse=True`
puts the largest scores first. The existing `0.15` keyword boost is a retrieval
ranking choice, separate from Python's syntax.

## 9. The RunPod and FastAPI entry points

### RunPod: handler.py

```python
def handler(event):
    request = ChatRequest.model_validate(event["input"])
    return answer_chat(request).model_dump()
```

RunPod supplies a dictionary containing an `"input"` dictionary. That inner
dictionary holds the message and optional generation settings.

The first line extracts and validates those values. The second calls the shared
workflow and converts its response to a dictionary for the SDK.

Compare `event["input"]` with `request.message`: the first reads a dictionary
key; the second reads a field on a validated object.

```python
if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
```

Python sets `__name__` to `"__main__"` when this module is the program being run,
as in `python -m backend.handler`. The block starts the SDK then. Importing the
module for a test does not start a worker.

`{"handler": handler}` passes the function itself to RunPod. There are no
parentheses after the second `handler`; the SDK calls it when a job arrives.

### FastAPI: app.py

```python
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    return answer_chat(request)
```

The decorator registers a function to handle HTTP POST requests to `/chat`.
FastAPI uses the `ChatRequest` annotation to validate the incoming body before
calling the function. `response_model=ChatResponse` describes and validates its
response. This framework behavior is more than an ordinary Python type hint.

The route function itself only delegates to the shared workflow.

### Startup, async, and yield

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model(ADAPTER_DIR)
    yield
```

This function describes the FastAPI application's lifetime. The decorator
turns this async generator into an asynchronous context manager.

`async def` defines a function designed for asynchronous execution. Here,
FastAPI runs the code before `yield` at startup. The `yield` marks the point
where startup is complete and the application can serve requests. Cleanup
could go after it; this function currently has no shutdown code.

`async` does not automatically make model loading parallel or nonblocking. In
this implementation, model loading completes during startup.

The `/health` endpoint reports configuration and whether the model cache has an
entry. The CORS middleware configures which browser origins may make requests;
it does not choose RAG or DIRECT.

## 10. Evaluation, tests, and CI

### Evaluation uses the same real workflow

`scripts/run_eval.py` reads question records, constructs a `ChatRequest` for
each one, calls `answer_chat`, and saves the response. It records `route` and,
when present, `expected_route` so they can be compared.

`argparse` interprets command-line arguments such as `--questions`. `Path`
represents filesystem paths; in `ROOT / args.output_file`, `/` joins paths.
The assertions before evaluation reject reused or overlapping output paths.

```python
result.update(response.model_dump())
```

This adds the response fields to the dictionary already holding the question's
metadata. A dictionary comprehension builds route counts for the summary:

```python
counts = {
    route: sum(row["route"] == route for row in results)
    for route in ("RAG", "DIRECT")
}
```

The inner expression produces `True` or `False` for each result. When summed,
those values count as 1 or 0. The outer comprehension creates one dictionary
entry for each route.

### Tests replace expensive or external behavior

```python
generate = Mock(side_effect=["DIRECT", "I can explain my reasoning."])
```

`Mock` creates a controllable replacement for a function or object. Here,
successive calls return successive values: the routing call gets `"DIRECT"`,
and the answer call gets the answer string.

Other testing syntax you will see:

| Syntax | Meaning |
| --- | --- |
| `class ChatTests(unittest.TestCase)` | Group tests in a class that inherits unittest's test helpers. |
| `self` | The current test-class instance. |
| `self.assertEqual(actual, expected)` | Fail the test if values differ. |
| `with self.assertLogs("backend.chat", level="WARNING"):` | Verify that a malformed model label logs a warning. |
| `with patch("backend.chat.build_rag_messages") as rag:` | Temporarily replace that function with a mock and name it `rag` in the block. |
| `rag.assert_not_called()` | Verify that retrieval was skipped. |
| `generate.call_args_list` | Inspect the arguments received by each generation call. |
| `def fail(**kwargs):` | Collect named arguments into a dictionary called `kwargs`. |

Notice the two uses of `**`: in a function definition it collects keyword
arguments; in a function call it expands a dictionary into keyword arguments.

The test helper's `try: ... finally: ...` ensures temporary files are cleaned
up even when a test fails. It does not recover from the error or substitute a
successful answer.

The automated tests check control flow and failure behavior. Predetermined
outputs cannot establish Qwen's classification accuracy. The separate set of
40 labeled questions measures that when run against the actual model.

CI is the GitHub Actions workflow in `.github/workflows/ci.yml`. On pushes and
pull requests, it compiles Python files, runs the tests, and validates datasets
and deployment manifests.

## 11. Trace a complete request

Suppose the incoming RunPod job contains:

```json
{"input": {"message": "What did you contribute to PyTorch?"}}
```

Here is an illustrative execution; the route and answer are examples rather
than a claim that this request has been run against Qwen locally:

1. `handler` reads the `"input"` dictionary.
2. `ChatRequest.model_validate` creates a validated request and fills omitted
   optional settings with their defined defaults.
3. `answer_chat` binds the adapter directory to the generation function.
4. The evidence check in `route_message` recognizes the request for a past
   contribution and returns `"RAG"`.
5. `build_rag_messages` retrieves four knowledge chunks and constructs the
   grounded prompt.
6. `generate_text` runs Qwen with the persona adapter enabled and decodes the
   generated answer.
7. `ChatResponse` holds the answer, route, and model metadata.
8. `handler` turns the response into a dictionary and returns it to RunPod.

For `"Explain gradient accumulation"`, Qwen classifies the request. If it returns
`"DIRECT"`, the final answer receives the persona instructions and question
without retrieved context.

## 12. Try the workflow without a GPU

Run this example from a Python session started in the repository root. It uses
a fake generator, so it exercises the DIRECT workflow without loading Qwen or
the retrieval model. Pydantic must be installed.

```python
# Runnable learning example: no model calls or downloads.
from unittest.mock import Mock
from backend.chat import ChatRequest, answer_chat

fake_generate = Mock(side_effect=[
    "DIRECT",
    "I would explain gradient accumulation as combining gradients from several small batches.",
])

request = ChatRequest(message="Explain gradient accumulation.")
response = answer_chat(request, generate=fake_generate)

assert fake_generate.call_count == 2
assert response.route == "DIRECT"
print(response.route)
print(response.answer)
```

This example demonstrates how the functions connect. The fake generator does
not analyze the question; we supplied both of its return values ourselves.

To run the automated tests from the repository root:

```powershell
python -m unittest discover -s tests -v
```

For the actual CUDA evaluation command and the complete input contract, see
[the chat-core reference](chat_core.md).
