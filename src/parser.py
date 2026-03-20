# ************************************************************************* #
#                                                                           #
#                                                      :::      ::::::::    #
#  parser.py                                         :+:      :+:    :+:    #
#                                                  +:+ +:+         +:+      #
#  By: qdecross <qdecross@student.42.fr>         +#+  +:+       +#+         #
#                                              +#+#+#+#+#+   +#+            #
#  Created: 2026/03/17 08:40:29 by qdecross        #+#    #+#               #
#  Updated: 2026/03/20 10:42:24 by qdecross        ###   ########.fr        #
#                                                                           #
# ************************************************************************* #

from pydantic import BaseModel
from typing import Dict


class ParameterType(BaseModel):
    """Represents the type definition for a function parameter or return value.

    This model enforces strict typing for the schema used in
    function definitions,
    ensuring that parameter types are specified as valid strings
    (e.g., 'string',
    'number').

    Attributes:
        type (str): The name of the data type (e.g., 'string', 'number').
    """
    type: str


class FunctionDefinition(BaseModel):
    """Represents the complete schema of a function available for the LLM.

    This class serves as the blueprint that the ConstrainedDecoder uses to
    validate structure and mask invalid tokens during the generation process.

    Attributes:
        name (str): The unique name of the function.
        description (str): A brief explanation of the function's purpose.
        parameters (Dict[str, ParameterType]): A dictionary mapping parameter
            names to their corresponding type definitions.
        returns (ParameterType): The data type returned by the function.
    """
    name: str
    description: str
    parameters: Dict[str, ParameterType]
    returns: ParameterType


class PromptInput(BaseModel):
    """Represents a natural language prompt provided for testing purposes.

    This model validates the structure of input test files containing user
    requests or instructions.

    Attributes:
        prompt (str): The natural language query or instruction from the user.
    """
    prompt: str
