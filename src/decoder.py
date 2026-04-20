# ************************************************************************* #
#                                                                           #
#                                                      :::      ::::::::    #
#  decoder.py                                        :+:      :+:    :+:    #
#                                                  +:+ +:+         +:+      #
#  By: qdecross <qdecross@student.42.fr>         +#+  +:+       +#+         #
#                                              +#+#+#+#+#+   +#+            #
#  Created: 2026/03/17 08:56:32 by qdecross        #+#    #+#               #
#  Updated: 2026/04/20 10:02:09 by qdecross        ###   ########.fr        #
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
        self.model = Small_LLM_Model()
        vocab_path = self.model.get_path_to_vocab_file()
        with open(vocab_path, 'r', encoding='utf-8') as f:
            self.vocab: Dict[str, int] = json.load(f)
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
        if expected_params_key not in compact_output:
            return None
        params_content = compact_output.split(expected_params_key + ':{')[-1]
        best_key = None
        best_idx = -1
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
        masked_logits = np.copy(logits)
        allowed_chars = set("0123456789-.,} \n\"")

        generated_keys = [k for k in target_fn.parameters.keys() if
                          f'"{k}":' in clean_output]
        if len(generated_keys) >= len(target_fn.parameters):
            allowed_chars.discard(',')
        else:
            allowed_chars.discard('}')

        param_start = f'"{current_param}":'
        if param_start in clean_output:
            value_so_far = clean_output.split(param_start)[-1]
            if len(value_so_far) > 7:
                for char in "0123456789-.":
                    allowed_chars.discard(char)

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
        masked_logits = np.copy(logits)
        allowed_chars = set("0123456789-,} \n\"")

        generated_keys = [k for k in target_fn.parameters.keys() if
                          f'"{k}":' in clean_output]
        if len(generated_keys) >= len(target_fn.parameters):
            allowed_chars.discard(',')
        else:
            allowed_chars.discard('}')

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

        if param_start not in clean_output:
            return masked_logits

        value_so_far = clean_output.split(param_start)[-1]

        unescaped_value = value_so_far.replace('\\"', '')
        quote_count = unescaped_value.count('"')

        if not value_so_far:
            for token_id, token_str in self.id_to_token.items():
                clean_token = token_str.strip().replace('Ġ', ' ')
                if not clean_token.startswith('"'):
                    masked_logits[token_id] = -np.inf
            return masked_logits

        quote_count = value_so_far.count('"')

        if quote_count == 1:
            for token_id, token_str in self.id_to_token.items():
                if '\n' in token_str:
                    masked_logits[token_id] = -np.inf
            return masked_logits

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
        masked_logits = np.full_like(logits, -np.inf)
        valid_ids = list(self.id_to_token.keys())
        masked_logits[valid_ids] = logits[valid_ids]

        clean_output = current_output.replace(" ", "").replace("\n", "")
        extracted_name = self._extract_function_name(clean_output)

        if not extracted_name:
            target_prefix = '{"name":'

            if target_prefix.startswith(clean_output) and\
                    clean_output != target_prefix:
                for token_id, token_str in self.id_to_token.items():
                    clean_token = token_str.replace('Ġ', ' ')
                    if not clean_token:
                        masked_logits[token_id] = -np.inf
                        continue
                    proposed_str = clean_output + clean_token
                    if not (target_prefix.startswith(proposed_str) or
                            proposed_str.startswith(target_prefix)):
                        masked_logits[token_id] = -np.inf
                return masked_logits

            elif clean_output.startswith(target_prefix):
                allowed_targets = [f'{target_prefix}"{fn.name}"' for fn
                                   in functions]
                for token_id, token_str in self.id_to_token.items():
                    clean_token = token_str.replace('Ġ', ' ')
                    if not clean_token:
                        masked_logits[token_id] = -np.inf
                        continue
                    proposed_str = clean_output + clean_token
                    is_valid = any(target.startswith(proposed_str) or
                                   proposed_str.startswith(target) for
                                   target in allowed_targets)
                    if not is_valid:
                        masked_logits[token_id] = -np.inf
                return masked_logits

        elif extracted_name:
            target_fn = next((fn for fn in functions if
                              fn.name == extracted_name), None)
            if not target_fn:
                masked_logits[:] = -np.inf
                return masked_logits

            expected_end_of_name = f'{{"name":"{extracted_name}"'
            expected_params_key = f'{expected_end_of_name},"parameters"'
            target_prefix_params = f'{expected_params_key}:{{'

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

            elif clean_output.startswith(target_prefix_params):

                if not target_fn.parameters:
                    if clean_output == target_prefix_params:
                        for token_id, token_str in self.id_to_token.items():
                            clean_token = token_str.replace('Ġ', ' ')
                            if not clean_token.startswith("}"):
                                masked_logits[token_id] = -np.inf
                    return masked_logits

                current_param = self.\
                    _extract_current_param_key(clean_output,
                                               expected_params_key,
                                               target_fn)

                if not current_param:
                    prefix_so_far = clean_output.\
                        split(target_prefix_params)[-1]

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

                                key_name = k[1:-2]
                                expected_type = self._get_param_type(target_fn,
                                                                     key_name)
                                extra = proposed[len(k):].lstrip()

                                if not extra:
                                    is_valid = True
                                    break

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

                is_value_finished = False
                value_part = clean_output.split(f'"{current_param}":')[-1]
                expected_type = self._get_param_type(target_fn, current_param)

                if expected_type == "string":
                    unescaped_value_part = value_part.replace('\\"', '')
                    parts = unescaped_value_part.split('"', 2)
                    if len(parts) >= 3 and (',' in parts[2] or '}' in
                                            parts[2]):
                        is_value_finished = True
                else:
                    if ',' in value_part or '}' in value_part:
                        is_value_finished = True

                if not is_value_finished:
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

                    if ',' in structural_part:
                        prefix_so_far = structural_part[structural_part.
                                                        rfind(',') + 1:]
                        generated_keys = [k for k in target_fn.parameters.
                                          keys() if f'"{k}":' in clean_output]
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
        for _ in range(max_tokens):
            current_text = augmented_prompt + current_output
            raw_input_ids = self.model.encode(current_text)

            if hasattr(raw_input_ids, 'tolist'):
                input_list = raw_input_ids.tolist()
            else:
                input_list = list(raw_input_ids)

            while isinstance(input_list, list) and len(input_list) > 0 and\
                    isinstance(input_list[0], list):
                input_list = input_list[-1]

            input_list = [int(x) for x in input_list]

            raw_logits = self.model.get_logits_from_input_ids(input_list)
            logits_arr = np.array(raw_logits, dtype=np.float32)

            masked_logits = self._mask_invalid_tokens(logits_arr,
                                                      current_output,
                                                      functions)

            next_token_id = int(np.argmax(masked_logits))
            raw_token_str = self.id_to_token.get(next_token_id, "")

            clean_token_str = raw_token_str.replace("Ġ", " ").\
                replace("Ċ", "\n")
            current_output += clean_token_str

            if current_output.strip().endswith("}"):
                try:
                    json.loads(current_output)
                    break
                except json.JSONDecodeError:
                    pass
        return current_output
