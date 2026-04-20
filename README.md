*This project has been created as part of the 42 curriculum by qdecross.*

# Call Me Maybe - LLM Function Calling

## Description
**Call Me Maybe** is a specialized implementation designed to bridge the gap between natural language understanding and structured machine execution. While Large Language Models (LLMs) are highly proficient at generating text, small-parameter models often struggle to produce syntactically perfect JSON that strictly adheres to predefined schemas.

The goal of this project is to provide a reliable "Function Calling" interface. It translates a user's natural language prompt into a perfectly formatted JSON object containing a target function's name and its required parameters. This is achieved through a custom **Constrained Decoding** engine that intercepts the model's token generation process at the logit level, mathematically guaranteeing 100% schema compliance.

## Algorithm Explanation
The core of this project resides in the `ConstrainedDecoder` (`src/decoder.py`), which implements a strict logit-masking algorithm. Unlike standard autoregressive generation where a model chooses from its entire vocabulary, this system restricts choices at every single step:

1.  **Stateful Tracking**: The decoder dynamically evaluates the current string output to determine the active JSON context (e.g., expecting a function name, opening a parameter block, or writing a specific value type).
2.  **Logit Masking**: Before the model selects the next token, the `_mask_invalid_tokens` method analyzes the vocabulary. Any token that would violate JSON syntax or the provided Pydantic schema is assigned a probability of negative infinity ($-\infty$).
3.  **Prefix Matching & BPE Handling**: To handle Byte Pair Encoding (BPE) complexities, the algorithm checks if potential tokens are valid continuations of the current string. It specifically accounts for subword fragmentation and model-specific special characters (like `Ġ` for spaces and `Ċ` for newlines).
4.  **Greedy Decoding**: The next token is selected using `np.argmax()` on the masked logits array, ensuring only the most probable *valid* token is appended to the output.

## Design Decisions
* **Pydantic for Data Integrity**: The `src/parser.py` module uses Pydantic (`FunctionDefinition`, `PromptInput`) to strictly define and validate the input schemas. This ensures the blueprint used for masking is robust and type-safe.
* **NumPy for Performance**: To maintain high performance during the logit masking phase (which must evaluate tens of thousands of tokens per generation step), raw logits are converted to `numpy.ndarray`. This allows for efficient vectorized operations instead of slow Python iteration.
* **Separation of Concerns**: The architecture is highly modular. The `parser` handles data structures, the `decoder` handles generation logic, and `__main__` handles CLI orchestration and file I/O, making the system easy to maintain and scale.

## Instructions

### Prerequisites
* Python 3.10 or higher.
* The `uv` package manager.

### Installation
The project relies on a `Makefile` for streamlined setup. Install all required dependencies (including `numpy`, `pydantic`, `accelerate`, and the local `llm_sdk`):
```bash
make install
```

### Execution
To run the function calling pipeline on the default test sets:
```bash
make run
```
This command reads prompts from `data/input/function_calling_tests.json`, applies the schemas from `data/input/functions_definition.json`, and outputs the strictly formatted results to `data/output/function_calling_results.json`.

### Debugging & Linting
To run the project interactively using `pdb`:
```bash
make debug
```
To ensure code quality and strict type adherence (checking for `Any` leaks or unhandled NumPy typings):
```bash
make lint-strict
```

## Performance Analysis
* **Accuracy**: The constrained decoding approach provides **100% structural reliability**. The model is mathematically prevented from producing trailing commas, unclosed brackets, or hallucinating keys outside the provided schema.
* **Speed**: There is an inherent computational overhead for evaluating and masking the vocabulary at each token step. However, leveraging NumPy vectorization keeps the latency within acceptable bounds for asynchronous execution.
* **Reliability**: The system successfully prevents the common issue of LLM "chatter," forcing the model to output purely structured data without conversational filler.

## Challenges Faced
* **BPE Subword Fragmentation**: The most significant challenge was handling token representation. A single logical character (like a double quote) might be part of hundreds of different tokens. Building a prefix-matching algorithm robust enough to handle fragments (and special tokens like `Ġ` and `Ċ`) required extensive debugging.
* **Interoperability**: Managing the handoff between the PyTorch tensors returned by the `llm_sdk` and the 32-bit float NumPy arrays required careful type casting to prevent precision loss during argmax calculation.
* **Stopping Criteria**: Determining the exact moment a nested JSON object is "complete" required a reliable validation loop, eventually solved by securely attempting `json.loads()` upon detecting structural completion.

## Testing Strategy
The implementation was validated using a multi-layered approach:
1.  **Static Analysis**: `mypy --strict` and `flake8` ensure zero type-mismatch errors or syntax flaws in the core generation loop.
2.  **Schema Validation**: Pydantic validates `functions_definition.json` before any LLM inference begins.
3.  **Runtime Validation**: Every generated string is continuously passed through `json.loads()` at potential completion points to verify absolute syntactic validity.
4.  **End-to-End Execution**: Testing the entire pipeline via `make run` against a diverse set of prompts to ensure logical mapping between natural language and the schema.

## Example Usage
**Input Prompt (`data/input/function_calling_tests.json`):**
```json
{
    "prompt": "Please calculate the sum of 15 and 27."
}
```

**Available Schema (`data/input/functions_definition.json`):**
```json
{
    "name": "fn_add_numbers",
    "description": "Adds two numbers.",
    "parameters": {
        "a": {"type": "number"},
        "b": {"type": "number"}
    },
    "returns": {"type": "number"}
}
```

**Output Generated (`data/output/function_calling_results.json`):**
```json
{
    "prompt": "Please calculate the sum of 15 and 27.",
    "name": "fn_add_numbers",
    "parameters": {
        "a": 15,
        "b": 27
    }
}
```

## Resources
* **References**: 
    * *The JSON Data Interchange Format* (RFC 8259).
    * *HuggingFace Tokenizers Documentation* (Understanding BPE, `Ġ`, and `Ċ`).
    * *Pydantic V2 Documentation* for runtime data validation.
* **AI Usage**: An AI assistant was used as a technical tutor and sounding board during development:
    * **Logic Debugging**: Used to analyze raw token outputs to identify why specific BPE subwords were causing JSON syntax violations.
    * **Typing Resolution**: Assistance in resolving complex `mypy` strict-mode errors related to `numpy.ndarray` operations.
    * **Optimization**: Discussing strategies to refactor the `_mask_invalid_tokens` algorithm to rely on NumPy vectorization rather than standard Python loops.
    * **Note**: AI was strictly used for conceptual debugging and pair-programming, not for zero-shot generation of the core constrained decoding logic.