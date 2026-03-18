# ************************************************************************* #
#                                                                           #
#                                                      :::      ::::::::    #
#  main.py                                           :+:      :+:    :+:    #
#                                                  +:+ +:+         +:+      #
#  By: qdecross <qdecross@student.42.fr>         +#+  +:+       +#+         #
#                                              +#+#+#+#+#+   +#+            #
#  Created: 2026/03/17 08:46:56 by qdecross        #+#    #+#               #
#  Updated: 2026/03/17 13:28:01 by qdecross        ###   ########.fr        #
#                                                                           #
# ************************************************************************* #

import argparse
import json
import sys
from typing import List, Any, Dict
from src.parser import FunctionDefinition, PromptInput
from src.decoder import ConstrainedDecoder


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for the function calling application.

    Returns:
        argparse.Namespace: The parsed arguments containing file paths.
    """
    parser = argparse.ArgumentParser(
        description="LLM Function Calling implementation."
    )
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/function_definitions.json",
        help="Path to the function definitions JSON file."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Path to the input prompts JSON file."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calling_results.json",
        help="Path to the output results JSON file."
    )
    return parser.parse_args()


def load_and_validate_data(
    functions_path: str, input_path: str
) -> tuple[List[FunctionDefinition], List[PromptInput]]:
    """Loads JSON files and validates them using Pydantic models.

    Args:
        functions_path (str): The file path to the function definitions.
        input_path (str): The file path to the input prompts.

    Returns:
        tuple[List[FunctionDefinition], List[PromptInput]]: A tuple containing
              the list of validated function definitions and the list of input
              prompts.

    Raises:
        FileNotFoundError: If any of the provided file paths do not exist.
        json.JSONDecodeError: If the files contain invalid JSON.
        Exception: For any other unexpected validation errors.
    """
    with open(functions_path, 'r', encoding='utf-8') as f:
        raw_functions: List[dict[str, Any]] = json.load(f)
        # Validate each function against the Pydantic model
        functions = [FunctionDefinition(**fn) for fn in raw_functions]

    with open(input_path, 'r', encoding='utf-8') as f:
        raw_prompts: List[dict[str, Any]] = json.load(f)
        # Validate each prompt against the Pydantic model
        prompts = [PromptInput(**p) for p in raw_prompts]

    return functions, prompts


def main() -> None:
    """Main execution flow of the application."""
    args = parse_arguments()

    try:
        # 1. Load data
        functions, prompts = load_and_validate_data(
            args.functions_definition,
            args.input
        )
        print("Files successfully loaded and validated.")

        # 2. Initialize the model and decoder
        print("Initializing the Constrained Decoder"
              " (this may take a moment)...")
        decoder = ConstrainedDecoder()

        results: List[Dict[str, Any]] = []

        # 3. Process each prompt
        print(f"Processing {len(prompts)} prompts...")
        for p in prompts:
            print(f"Generating call for: '{p.prompt}'")

            # This returns a strictly constrained JSON string
            generated_json_str = decoder.generate_function_call(p.prompt,
                                                                functions)

            try:
                # Convert the generated string back into a Python dictionary
                generated_data = json.loads(generated_json_str)

                # Build the exact structure required by the evaluation criteria
                result_obj = {
                    "prompt": p.prompt,
                    "name": generated_data.get("name", ""),
                    "parameters": generated_data.get("parameters", {})
                }
                results.append(result_obj)

            except json.JSONDecodeError:
                print("Error: Constrained decoding failed to produce valid"
                      f" JSON for '{p.prompt}'.", file=sys.stderr)
                # If your constrained decoding works perfectly
                # (100% valid JSON),
                # this block should technically never be reached.

        # 4. Save the final array to the output file
        with open(args.output, 'w', encoding='utf-8') as outfile:
            json.dump(results, outfile, indent=4)

        print(f"Success! Results saved to {args.output}")

    except FileNotFoundError as e:
        print(f"File Error: {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"JSON Error: Could not decode file. {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Validation Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
