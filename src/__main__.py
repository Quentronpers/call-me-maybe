# ************************************************************************* #
#                                                                           #
#                                                      :::      ::::::::    #
#  __main__.py                                       :+:      :+:    :+:    #
#                                                  +:+ +:+         +:+      #
#  By: qdecross <qdecross@student.42.fr>         +#+  +:+       +#+         #
#                                              +#+#+#+#+#+   +#+            #
#  Created: 2026/03/17 08:46:56 by qdecross        #+#    #+#               #
#  Updated: 2026/04/10 14:06:01 by qdecross        ###   ########.fr        #
#                                                                           #
# ************************************************************************* #

import argparse
import json
import sys
import os
from pydantic import ValidationError
from typing import List, Any, Dict
from src.parser import FunctionDefinition, PromptInput
from src.decoder import ConstrainedDecoder


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for the function calling application.

    Returns:
        argparse.Namespace: The parsed arguments containing file paths.
    """
    # Create the argument parser
    parser = argparse.ArgumentParser(
        description="LLM Function Calling implementation."
    )
    # Define arguments for function definitions, input prompts, and output file
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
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
    # Parse and return arguments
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
    # Load and validate function definitions from JSON file
    with open(functions_path, 'r', encoding='utf-8') as f:
        raw_functions: List[dict[str, Any]] = json.load(f)
        # Convert raw dicts to Pydantic models for validation
        functions = [FunctionDefinition(**fn) for fn in raw_functions]

    # Load and validate input prompts from JSON file
    with open(input_path, 'r', encoding='utf-8') as f:
        raw_prompts: List[dict[str, Any]] = json.load(f)
        # Convert raw dicts to Pydantic models for validation
        prompts = [PromptInput(**p) for p in raw_prompts]

    return functions, prompts


def main() -> None:
    """Main execution flow of the application."""
    # Step 1: Parse arguments
    args = parse_arguments()

    try:
        # Step 2: Load and validate input data (schemas and prompts)
        functions, prompts = load_and_validate_data(
            args.functions_definition,
            args.input
        )
        print("Files successfully loaded and validated.")

        # Step 3: Initialize the constrained decoder
        # This loads the Small LLM and its vocabulary into memory
        print("Initializing the Constrained Decoder"
              " (this may take a moment)...")
        decoder = ConstrainedDecoder()

        results: List[Dict[str, Any]] = []

        # Step 4: Process each prompt individually
        print(f"Processing {len(prompts)} prompts...")
        for p in prompts:
            print(f"Generating call for: '{p.prompt}'")

            # Generate the function call JSON string using constrained decoding
            generated_json_str = decoder.generate_function_call(p.prompt,
                                                                functions)

            try:
                # Parse the generated JSON string back into a Python
                # object structure
                generated_data = json.loads(generated_json_str)

                # Format the result to match expected output structure
                result_obj = {
                    "prompt": p.prompt,
                    "name": generated_data.get("name", ""),
                    "parameters": generated_data.get("parameters", {})
                }
                results.append(result_obj)

            except json.JSONDecodeError:
                # Handle edge cases where generation might produce invalid JSON
                # (though strict constraints should prevent this)
                print("Error: Constrained decoding failed to produce valid"
                      f" JSON for '{p.prompt}'.", file=sys.stderr)
                print(f"--> RAW OUTPUT WAS: {generated_json_str}")

        # Step 5: Save compiled results to the output file
        # Ensure output directory exists
        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(args.output, 'w', encoding='utf-8') as outfile:
            json.dump(results, outfile, indent=4)

        print(f"Success! Results saved to {args.output}")

    # Error handling for common issues (missing files, invalid JSON, etc.)
    except FileNotFoundError as e:
        print(f"File Error: {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"JSON Error: Could not decode file. {e}", file=sys.stderr)
        sys.exit(1)
    except ValidationError as e:
        print("Format error in JSON files:", file=sys.stderr)

        for error in e.errors():
            field_path = " -> ".join(str(loc) for loc in error['loc'])
            error_msg = error['msg']

            bad_value = error.get('input', 'Unknown value')

            print(f" Field [{field_path}]: {error_msg}"
                  f" (Received: {bad_value})", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.",
              file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"Unexpected Fatal Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
