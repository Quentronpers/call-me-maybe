*This project has been created as part of the 42 curriculum by qdecross.*

# Call Me Maybe - LLM Function Calling

## Description
**Call Me Maybe** is an implementation of a Function Calling system for Large Language Models (LLMs). While standard LLMs generate raw natural language, modern AI applications require structured, machine-executable outputs to interact with external APIs.

The goal of this project is to take a natural language request (e.g., *"What is the sum of 40 and 2?"*) and translate it into a strict, perfectly formatted JSON function call (e.g., `{"name": "fn_add_numbers", "parameters": {"a": 40, "b": 2}}`). 

Since small language models (like the provided Qwen3-0.6B) are notoriously unreliable at generating valid JSON natively, this project implements a **Constrained Decoding** algorithm from scratch. By intercepting the model's prediction at every single token, we mathematically guarantee 100% valid JSON and strict adherence to the provided function schemas.

## Instructions

### Prerequisites
* Python 3.10 or later.
* `uv` package manager.

### Installation & Execution
The project uses a `Makefile` to automate all tasks.

1. **Install dependencies:**
   ```bash
   make install
   ```

2. **Run the program:**
   By default, this will read prompts from `data/input/function_calling_tests.json` and schemas from `data/input/functions_definition.json`, generating the output in `data/output/function_calling_results.json`.
   ```bash
   make run
   ```

3. **Linting and Type Checking:**
   The project is fully typed and complies with `flake8` and `mypy --strict`.
   ```bash
   make lint-strict
   ```

## Algorithm Explanation
The core of this project is the `ConstrainedDecoder`. Standard LLMs generate text by assigning a probability (logit) to every possible next token in their vocabulary.

Our algorithm intervenes in this process by modifying the logits before token selection:
1. We parse the currently generated string to determine our location within the JSON structure (e.g., Stage 1: Function Name, Stage 2: Parameters).
2. Based on the target function's schema, we determine which characters are legally allowed next (e.g., a quote, a colon, a digit, or a closing brace).
3. We evaluate every token in the vocabulary. If a token contains invalid characters or breaks the structural prefix, we set its logit to `-np.inf` (Negative Infinity).
4. We apply `np.argmax()` to select the highest probability token *among the remaining valid ones*.

This state machine enforces quotes, brackets, and data types (numbers vs. strings), leaving the model no choice but to produce syntactically flawless JSON.

## Design Decisions
* **Prefix Matching over Exact Matching:** Tokenizers split strings unpredictably (e.g., `{"name":` could be generated as `{`, `"n`, `ame`, `":`). The algorithm simulates the addition of each token and uses `.startswith()` to ensure the proposed string is a valid prefix of the target structure, making it immune to token fragmentation.
* **Context Injection (System Prompting):** Constrained decoding only enforces syntax. To achieve high accuracy in *function selection*, the function schemas are serialized and injected into the prompt as context before generating the first token.
* **Pydantic Validation:** Used to strictly parse and validate the input JSON files before passing them to the decoder.

## Performance Analysis
* **Accuracy:** The system achieves a 100% success rate on the provided prompts. The context injection guarantees the correct function selection, while the state machine guarantees 100% schema compliance.
* **Speed:** The decoding is fully optimized with NumPy vectorization where possible. It processes all 11 test prompts efficiently, well under the 5-minute requirement.
* **Reliability:** By hard-blocking invalid tokens, the Small LLM cannot hallucinate unexpected keys, fail to close strings, or forget commas.

## Challenges Faced
1. **Out-Of-Vocabulary (OOV) Special Tokens:** When the model's preferred tokens were blocked by our constraints, it attempted to output the `<|endoftext|>` special token to escape the generation loop. Since this token wasn't in our standard string vocabulary, it caused infinite loops. *Solution:* Initialize the entire logit array to `-np.inf` first, and only restore logits for explicitly known string tokens.
2. **Trailing Commas in JSON:** Generating a comma right before a closing brace `}` is illegal in JSON. *Solution:* Implemented a dynamic memory that tracks which parameters have already been generated. The comma token is dynamically banned if there are no remaining parameters left in the schema.
3. **Internal Commas in Strings:** The parser initially mistook commas *inside* string values (e.g., `"Hello, world"`) for JSON structural separators. *Solution:* Upgraded the parsing logic to count quotes and safely isolate the true `value_part` from the `structural_part`.

## Testing Strategy
The implementation was tested using the provided challenging prompts. The tests validate:
* **Mathematical reasoning:** Proper argument extraction for `fn_add_numbers`.
* **String edge cases:** Extracting strings containing single quotes and structural words.
* **Regex generation:** Ensuring the model can output complex strings like `\d+` and `[aeiouAEIOU]` without breaking the JSON boundaries.
* **Strict typing:** Passing `make lint-strict` to ensure no `Any` leaks or unhandled `numpy.ndarray` typing issues remained.

## Example Usage
**Input Prompt:**
`"Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS"`

**Execution:**
```bash
make run
```

**Output Generated (`function_calling_results.json`):**
```json
{
    "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
        "source_string": "Hello 34 I'm 233 years old",
        "regex": "\\d+",
        "replacement": "NUMBERS"
    }
}
```

## Resources
* **References:** Documentation on BPE (Byte Pair Encoding) Tokenizers, Logit generation in Transformers, and the JSON standard (RFC 8259).
* **AI Usage:** An AI assistant was used as a conversational tutor and pair-programmer throughout the project. It was primarily utilized to:
  * Debug complex string-parsing edge cases in the state machine (e.g., the trailing comma logic).
  * Understand the interaction between PyTorch Tensors returned by the SDK and NumPy arrays.
  * Refactor and optimize the prefix-matching algorithm to be robust against subword token fragmentation.
  * Ensure full compliance with strict `mypy` typing rules for numerical arrays.
  * The AI was not used for zero-shot code generation, but rather to analyze error logs (raw outputs) and conceptually refine the constrained decoding logic step-by-step.