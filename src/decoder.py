# ************************************************************************* #
#                                                                           #
#                                                      :::      ::::::::    #
#  decoder.py                                        :+:      :+:    :+:    #
#                                                  +:+ +:+         +:+      #
#  By: qdecross <qdecross@student.42.fr>         +#+  +:+       +#+         #
#                                              +#+#+#+#+#+   +#+            #
#  Created: 2026/03/17 08:56:32 by qdecross        #+#    #+#               #
#  Updated: 2026/04/10 12:31:34 by qdecross        ###   ########.fr        #
#                                                                           #
# ************************************************************************* #

import json
import numpy as np
from typing import List, Dict, Optional, Any
from llm_sdk import Small_LLM_Model  # type: ignore
from src.parser import FunctionDefinition


class ConstrainedDecoder:
    """Manages token-by-token generation with strict constraints.

    This class enforces that the Large Language Model (LLM) output strictly
    adheres to a valid JSON structure and conforms to the specified function
    schemas.
    """

    def __init__(self) -> None:
        """Initializes the LLM and loads the associated vocabulary mappings."""
        # Initialize the Small Language Model instance
        self.model = Small_LLM_Model()
        # Retrieve the path to the vocabulary file used by the model
        vocab_path = self.model.get_path_to_vocab_file()
        # Load the vocabulary (token to ID mapping)
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab: Dict[str, int] = json.load(f)
        # Create a reverse mapping (ID to token) to facilitate decoding
        self.id_to_token: Dict[int, str] = {v: k for k, v
                                            in self.vocab.items()}

    def _extract_current_param_key(self, compact_output: str,
                                   expected_params_key: str,
                                   target_fn: FunctionDefinition
                                   ) -> Optional[str]:
        """Identifies the parameter key currently being generated in the JSON.

        Args:
            compact_output (str): The generated JSON string so far (flattened).
            expected_params_key (str): The expected prefix string up to the
                parameter object.
            target_fn (FunctionDefinition): The schema of the function
            being called.

        Returns:
            Optional[str]: The name of the current parameter key, or None if
            it cannot be determined.
        """
        # Check if the parameters object has even started in the output string
        if expected_params_key not in compact_output:
            return None
        # Isolate the JSON content following the start of the parameters object
        params_content = compact_output.split(expected_params_key + ':{')[-1]
        best_key = None
        best_idx = -1
        # Iterate over all defined parameter names to find the last one present
        # effectively identifying which parameter we are currently processing
        for key in target_fn.parameters.keys():
            idx = params_content.rfind(f'"{key}":')
            if idx > best_idx:
                best_idx = idx
                best_key = key
        return best_key

    def _get_param_type(self, target_fn: FunctionDefinition,
                        param_key: str) -> Optional[str]:
        """Retrieves the expected data type for a specific parameter.

        Args:
            target_fn (FunctionDefinition): The function schema containing
            parameter definitions.
            param_key (str): The name of the parameter to look up.

        Returns:
            Optional[str]: The type descriptor (e.g., 'string', 'number')
            if found, otherwise None.
        """
        # Lookup the parameter definition within the function schema
        param_def = target_fn.parameters.get(param_key)
        if param_def:
            return param_def.type
        return None

    def _extract_function_name(self, compact_output: str) -> Optional[str]:
        """Parses the generated JSON fragment to find the function name.

        Args:
            compact_output (str): The current partial JSON output.

        Returns:
            Optional[str]: The extracted function name if available,
            otherwise None.
        """
        # Split string by quotes to naively parse the JSON structure
        # We look for the value associated with the "name" key
        parts = compact_output.split('"')
        if len(parts) >= 5 and parts[1] == "name":
            return parts[3]
        return None

    def _mask_number_type(self, logits: np.ndarray[Any, Any],
                          clean_output: str,
                          current_param: str,
                          target_fn: FunctionDefinition
                          ) -> np.ndarray[Any, Any]:
        """Applies a logit mask to enforce valid JSON number generation.

        This method allows only numeric characters and valid JSON terminators
        based on the current context.

        Args:
            logits (np.ndarray): The raw prediction scores for the next token.
            clean_output (str): The generated string cleaned of whitespace.
            current_param (str): The name of the parameter currently
            being generated.
            target_fn (FunctionDefinition): The function definition schema.

        Returns:
            np.ndarray: The masked logits where invalid tokens are set to -inf.
        """
        # Create a copy of logits to apply masking without mutating original
        masked_logits = np.copy(logits)
        # Define base set of allowed characters for a numeric value
        allowed_chars = set("0123456789-.,} \n\"")

        # Determine which parameter keys have already been generated
        generated_keys = [k for k in target_fn.parameters.keys() if
                          f'"{k}":' in clean_output]
        # Only allow a comma if there are still parameters left to define
        if len(generated_keys) >= len(target_fn.parameters):
            allowed_chars.discard(',')
        else:
            allowed_chars.discard('}')

        # Heuristic length check: prevent the model from generating infinitely
        # long numbers by disabling digits/symbols after a certain length
        param_start = f'"{current_param}":'
        if param_start in clean_output:
            value_so_far = clean_output.split(param_start)[-1]
            if len(value_so_far) > 7:
                for char in "0123456789-.":
                    allowed_chars.discard(char)

        # Iterate through the vocabulary and mask any token containing
        # forbidden chars
        for token_id, token_str in self.id_to_token.items():
            clean_token = token_str.replace('Ġ', ' ')
            if not clean_token:
                masked_logits[token_id] = -np.inf
                continue

            is_valid = True
            for char in clean_token:
                if char not in allowed_chars:
                    is_valid = False
                    break

            if not is_valid:
                masked_logits[token_id] = -np.inf

        return masked_logits

    def _mask_integer_type(self, logits: np.ndarray[Any, Any],
                           clean_output: str,
                           current_param: str,
                           target_fn: FunctionDefinition
                           ) -> np.ndarray[Any, Any]:
        """Applies a logit mask to enforce valid JSON integer generation.

        This method allows only integers characters and valid JSON terminators
        based on the current context.

        Args:
            logits (np.ndarray): The raw prediction scores for the next token.
            clean_output (str): The generated string cleaned of whitespace.
            current_param (str): The name of the parameter currently
            being generated.
            target_fn (FunctionDefinition): The function definition schema.

        Returns:
            np.ndarray: The masked logits where invalid tokens are set to -inf.
        """
        # Create a copy of logits to apply masking without mutating original
        masked_logits = np.copy(logits)
        # Define base set of allowed characters for a numeric value
        allowed_chars = set("0123456789-,} \n\"")

        # Determine which parameter keys have already been generated
        generated_keys = [k for k in target_fn.parameters.keys() if
                          f'"{k}":' in clean_output]
        # Only allow a comma if there are still parameters left to define
        if len(generated_keys) >= len(target_fn.parameters):
            allowed_chars.discard(',')
        else:
            allowed_chars.discard('}')

        # Iterate through the vocabulary and mask any token containing
        # forbidden chars
        for token_id, token_str in self.id_to_token.items():
            clean_token = token_str.replace('Ġ', ' ')
            if not clean_token:
                masked_logits[token_id] = -np.inf
                continue

            is_valid = True
            for char in clean_token:
                if char not in allowed_chars:
                    is_valid = False
                    break

            if not is_valid:
                masked_logits[token_id] = -np.inf

        return masked_logits

    def _mask_string_type(self, logits: np.ndarray[Any, Any],
                          clean_output: str,
                          current_param: str,
                          target_fn: FunctionDefinition
                          ) -> np.ndarray[Any, Any]:
        """Applies a logit mask to enforce valid JSON string generation.

        This ensures proper quoting and handling of string contents
        for parameters.

        Args:
            logits (np.ndarray): The raw prediction scores for the next token.
            clean_output (str): The generated string cleaned of whitespace.
            current_param (str): The name of the parameter currently
            being generated.
            target_fn (FunctionDefinition): The function definition schema.

        Returns:
            np.ndarray: The masked logits where invalid tokens are set to -inf.
        """
        masked_logits = np.copy(logits)
        param_start = f'"{current_param}":'

        # Safety check: ensure we are actually generating this parameter
        if param_start not in clean_output:
            return masked_logits

        value_so_far = clean_output.split(param_start)[-1]

        unescaped_value = value_so_far.replace('\\"', '')
        quote_count = unescaped_value.count('"')

        # Case 1: Start of string value - force an opening quote
        if not value_so_far:
            for token_id, token_str in self.id_to_token.items():
                clean_token = token_str.strip().replace('Ġ', ' ')
                if not clean_token.startswith('"'):
                    masked_logits[token_id] = -np.inf
            return masked_logits

        quote_count = value_so_far.count('"')

        # Case 2: Inside the string (1 quote) - prevent newlines to keep
        # it clean
        if quote_count == 1:
            for token_id, token_str in self.id_to_token.items():
                if '\n' in token_str:
                    masked_logits[token_id] = -np.inf
            return masked_logits

        # Case 3: After the string (>=2 quotes) - look for separators
        # or closers
        if quote_count >= 2:
            generated_keys = [k for k in target_fn.parameters.keys() if
                              f'"{k}":' in clean_output]

            all_params_generated = len(generated_keys) >= \
                len(target_fn.parameters)
            allow_comma = not all_params_generated
            allow_brace = all_params_generated

            for token_id, token_str in self.id_to_token.items():
                clean_token = token_str.strip().replace('Ġ', ' ')
                if not clean_token:
                    masked_logits[token_id] = -np.inf
                    continue

                is_valid = False
                if allow_brace and clean_token.startswith("}"):
                    is_valid = True
                elif allow_comma and clean_token.startswith(","):
                    is_valid = True

                if not is_valid:
                    masked_logits[token_id] = -np.inf
            return masked_logits

        return masked_logits

    def _mask_invalid_tokens(self, logits: np.ndarray[Any, Any],
                             current_output: str,
                             functions: List[FunctionDefinition]
                             ) -> np.ndarray[Any, Any]:
        """Applies masks to logits to strictly enforce JSON schema validity.

        This is the core logic that determines the state of generation
        and filters
        the next allowed tokens to ensure the output matches one of
        the provided
        function signatures.

        Args:
            logits (np.ndarray): The unnormalized prediction scores from
            the model.
            current_output (str): The full string generated by the model
            so far.
            functions (List[FunctionDefinition]): The list of available
            function schemas.

        Returns:
            np.ndarray: The masked logits ensuring the next token is valid.
        """
        # Start by assuming all tokens are invalid (-inf)
        masked_logits = np.full_like(logits, -np.inf)
        # Identify valid token IDs
        valid_ids = list(self.id_to_token.keys())
        # Temporarily restore logits for valid IDs (we will filter them below)
        masked_logits[valid_ids] = logits[valid_ids]

        # Normalize output string for consistent parsing
        clean_output = current_output.replace(" ", "").replace("\n", "")
        # Determine if we have already generated the function name
        extracted_name = self._extract_function_name(clean_output)

        if not extracted_name:
            # === STAGE 1: Function Name Resolution ===
            # The goal here is to enforce the structure: {"name":
            # "FunctionName"
            target_prefix = '{"name":'

            # Step 1.1: Generating the opening prefix '{"name":'
            if target_prefix.startswith(clean_output) and\
                    clean_output != target_prefix:
                for token_id, token_str in self.id_to_token.items():
                    clean_token = token_str.replace('Ġ', ' ')
                    if not clean_token:
                        masked_logits[token_id] = -np.inf
                        continue
                    # Check token compatibility to complete the prefix
                    proposed_str = clean_output + clean_token
                    if not (target_prefix.startswith(proposed_str) or
                            proposed_str.startswith(target_prefix)):
                        masked_logits[token_id] = -np.inf
                return masked_logits

            # Step 1.2: Generating the actual function name value
            elif clean_output.startswith(target_prefix):
                # Construct allowed strings based on available function names
                allowed_targets = [f'{target_prefix}"{fn.name}"' for fn
                                   in functions]
                for token_id, token_str in self.id_to_token.items():
                    clean_token = token_str.replace('Ġ', ' ')
                    if not clean_token:
                        masked_logits[token_id] = -np.inf
                        continue
                    # Check if token matches prefix or substring of any valid
                    # function name
                    proposed_str = clean_output + clean_token
                    is_valid = any(target.startswith(proposed_str) or
                                   proposed_str.startswith(target) for
                                   target in allowed_targets)
                    if not is_valid:
                        masked_logits[token_id] = -np.inf
                return masked_logits

        elif extracted_name:
            # === STAGE 2: Parameters Resolution ===
            # We know the function name, now enforce its specific parameters
            target_fn = next((fn for fn in functions if
                              fn.name == extracted_name), None)
            if not target_fn:
                # If function is not found in definitions, block everything
                masked_logits[:] = -np.inf
                return masked_logits

            # Define expected structural strings for context
            expected_end_of_name = f'{{"name":"{extracted_name}"'
            expected_params_key = f'{expected_end_of_name},"parameters"'
            target_prefix_params = f'{expected_params_key}:{{'

            # Step 2.1: Transition from function name to parameters
            # object start
            if target_prefix_params.startswith(clean_output) and\
                    clean_output != target_prefix_params:
                for token_id, token_str in self.id_to_token.items():
                    clean_token = token_str.replace('Ġ', ' ')
                    if not clean_token:
                        masked_logits[token_id] = -np.inf
                        continue
                    proposed = clean_output + clean_token
                    if not (target_prefix_params.startswith(proposed) or
                            proposed.startswith(target_prefix_params)):
                        masked_logits[token_id] = -np.inf
                return masked_logits

            # Step 2.2: Inside the parameters object
            elif clean_output.startswith(target_prefix_params):

                # Handle edge case: functions with no parameters
                if not target_fn.parameters:
                    if clean_output == target_prefix_params:
                        for token_id, token_str in self.id_to_token.items():
                            clean_token = token_str.replace('Ġ', ' ')
                            # Only allow closing brace
                            if not clean_token.startswith("}"):
                                masked_logits[token_id] = -np.inf
                    return masked_logits

                # Identify exactly which parameter key is being processed
                current_param = self.\
                    _extract_current_param_key(clean_output,
                                               expected_params_key,
                                               target_fn)

                # =====================================================================
                # STAGE 2.2: GENERATING THE KEY (AND COLON) - ANTI-SMUGGLING
                # =====================================================================
                if not current_param:
                    prefix_so_far = clean_output.\
                        split(target_prefix_params)[-1]

                    # We force the allowed keys to include the colon
                    allowed_keys = [f'"{key}":' for key
                                    in target_fn.parameters.keys()]
                    allowed_keys.append("}")

                    for token_id, token_str in self.id_to_token.items():
                        clean_token = token_str.replace('Ġ', ' ')
                        if not clean_token:
                            masked_logits[token_id] = -np.inf
                            continue

                        proposed = prefix_so_far + clean_token
                        is_valid = False

                        for k in allowed_keys:
                            if k.startswith(proposed):
                                is_valid = True
                                break
                            elif proposed.startswith(k):
                                if k == "}":
                                    extra = proposed[len(k):].strip()
                                    if not extra:
                                        is_valid = True
                                    break

                                # Isolate clandestine characters
                                key_name = k[1:-2]
                                expected_type = self._get_param_type(target_fn,
                                                                     key_name)
                                extra = proposed[len(k):].lstrip()

                                if not extra:
                                    is_valid = True  # Just the key and colon
                                    break

                                # Strict filtering of the first character
                                if expected_type == "string" and \
                                        extra.startswith('"'):
                                    is_valid = True
                                elif expected_type in ["number", "integer"] \
                                        and extra[0] in "0123456789-":
                                    is_valid = True
                                break

                        if not is_valid:
                            masked_logits[token_id] = -np.inf
                    return masked_logits

                # =====================================================================
                # STAGE 2.3 & 2.4: VALUE GENERATION AND NEXT STRUCTURAL TOKEN
                # =====================================================================
                is_value_finished = False
                value_part = clean_output.split(f'"{current_param}":')[-1]
                expected_type = self._get_param_type(target_fn, current_param)

                # Check termination conditions based on type
                if expected_type == "string":
                    unescaped_value_part = value_part.replace('\\"', '')
                    parts = unescaped_value_part.split('"', 2)
                    # A string is finished if we have 2 quotes and a separator
                    if len(parts) >= 3 and (',' in parts[2] or '}' in
                                            parts[2]):
                        is_value_finished = True
                else:
                    # A number is finished if we encounter a separator
                    if ',' in value_part or '}' in value_part:
                        is_value_finished = True

                if not is_value_finished:
                    # Stage 2.3: Generating parameter value content
                    # We delegate directly to type-specific maskers
                    if expected_type == "number":
                        return self._mask_number_type(masked_logits,
                                                      clean_output,
                                                      current_param,
                                                      target_fn)
                    if expected_type == "integer":
                        return self._mask_integer_type(masked_logits,
                                                       clean_output,
                                                       current_param,
                                                       target_fn)
                    elif expected_type == "string":
                        return self._mask_string_type(masked_logits,
                                                      clean_output,
                                                      current_param,
                                                      target_fn)

                else:
                    # Stage 2.4: Value is finished, determining next separator
                    if expected_type == "string":
                        unescaped_value_part = value_part.replace('\\"', '')
                        parts = unescaped_value_part.split('"', 2)
                        structural_part = parts[2] if len(parts) >= 3 else ""
                    else:
                        structural_part = ""
                        for i, char in enumerate(value_part):
                            if char in ",}":
                                structural_part = value_part[i:]
                                break

                    # Determine allow-list based on separator
                    if ',' in structural_part:
                        prefix_so_far = structural_part[structural_part.
                                                        rfind(',') + 1:]
                        generated_keys = [k for k in target_fn.parameters.
                                          keys() if f'"{k}":' in clean_output]
                        # Include the colon in the allowed next keys!
                        allowed_keys = [f'"{key}":' for key in
                                        target_fn.parameters.keys() if key
                                        not in generated_keys]
                        if not allowed_keys:
                            allowed_keys = ["}"]
                    elif '}' in structural_part:
                        prefix_so_far = structural_part[structural_part.
                                                        rfind('}') + 1:]
                        allowed_keys = ["}"]
                    else:
                        prefix_so_far = ""
                        allowed_keys = ["}"]

                    # SAME LOOP AS STAGE 2.2 TO SECURE OVERSHOOT
                    for token_id, token_str in self.id_to_token.items():
                        clean_token = token_str.replace('Ġ', ' ')
                        if not clean_token:
                            masked_logits[token_id] = -np.inf
                            continue

                        proposed = prefix_so_far + clean_token
                        is_valid = False

                        for k in allowed_keys:
                            if k.startswith(proposed):
                                is_valid = True
                                break
                            elif proposed.startswith(k):
                                if k == "}":
                                    extra = proposed[len(k):].strip()
                                    if not extra:
                                        is_valid = True
                                    break

                                key_name = k[1:-2]
                                next_expected = self._get_param_type(target_fn,
                                                                     key_name)
                                extra = proposed[len(k):].lstrip()

                                if not extra:
                                    is_valid = True
                                    break

                                if next_expected == "string" and extra.\
                                        startswith('"'):
                                    is_valid = True
                                elif next_expected in ["number", "integer"] \
                                        and extra[0] in "0123456789-":
                                    is_valid = True
                                break

                        if not is_valid:
                            masked_logits[token_id] = -np.inf
                    return masked_logits

        # Default fallback: block everything if no state matched
        masked_logits[:] = -np.inf
        return masked_logits

    def generate_function_call(self, prompt: str,
                               functions: List[FunctionDefinition],
                               max_tokens: int = 150) -> str:
        """Generates a structured JSON function call from a natural language
        prompt.

        Args:
            prompt (str): The user's input request.
            functions (List[FunctionDefinition]): The list of functions
            the model can call.
            max_tokens (int, optional): The maximum number of tokens
            to generate. Defaults to 150.

        Returns:
            str: A valid JSON string representing the function call.
        """
        # Clean and format available functions for the prompt context
        funcs_for_prompt = []
        for fn in functions:
            clean_params = {}
            for param_name, param_def in fn.parameters.items():
                type_val = param_def.type.value if hasattr(param_def.type,
                                                           'value')\
                                                        else param_def.type
                clean_params[param_name] = {"type": str(type_val)}

            funcs_for_prompt.append({
                "name": fn.name,
                "description": getattr(fn, "description", ""),
                "parameters": clean_params
            })

        functions_text = json.dumps(funcs_for_prompt, indent=2)

        # Construct the augmented prompts with system instructions
        # and function definitions
        augmented_prompt = (
            "<|im_start|>system\n"
            "# Tools\n"
            "You may call a function to assist with the user query.\n"
            "You are provided with function signatures within "
            "<tools></tools> XML tags:\n"
            "<tools>\n"
            f"{functions_text}\n"
            "</tools>\n"
            "Return ONLY a raw JSON object with the keys"
            "\"name\" and \"parameters\". "
            "Do not use <tool_call> tags.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        current_output = ""
        # Main generation loop: token by token
        for _ in range(max_tokens):
            # Encode current context (prompt + generated so far)
            current_text = augmented_prompt + current_output
            raw_input_ids = self.model.encode(current_text)

            # Safety handling: Ensure input_ids is a flat list of integers
            if hasattr(raw_input_ids, 'tolist'):
                input_list = raw_input_ids.tolist()
            else:
                input_list = list(raw_input_ids)

            while isinstance(input_list, list) and len(input_list) > 0 and\
                    isinstance(input_list[0], list):
                input_list = input_list[-1]

            input_list = [int(x) for x in input_list]

            # Get raw logits (probability scores) from the model
            raw_logits = self.model.get_logits_from_input_ids(input_list)
            logits_arr = np.array(raw_logits, dtype=np.float32)

            # Apply constrained decoding logic to mask invalid tokens
            masked_logits = self._mask_invalid_tokens(logits_arr,
                                                      current_output,
                                                      functions)

            # Greedy selection: Choose token with highest valid probability
            next_token_id = int(np.argmax(masked_logits))
            raw_token_str = self.id_to_token.get(next_token_id, "")

            # Post-process token string (replace special tokenizer chars)
            clean_token_str = raw_token_str.replace("Ġ", " ").\
                replace("Ċ", "\n")
            current_output += clean_token_str

            # Stop condition: Complete and balanced JSON object detected
            if current_output.strip().endswith("}"):
                try:
                    json.loads(current_output)
                    break
                except json.JSONDecodeError:
                    pass
        return current_output
