# ************************************************************************* #
#                                                                           #
#                                                      :::      ::::::::    #
#  parser.py                                         :+:      :+:    :+:    #
#                                                  +:+ +:+         +:+      #
#  By: qdecross <qdecross@student.42.fr>         +#+  +:+       +#+         #
#                                              +#+#+#+#+#+   +#+            #
#  Created: 2026/03/17 08:40:29 by qdecross        #+#    #+#               #
#  Updated: 2026/03/17 08:41:18 by qdecross        ###   ########.fr        #
#                                                                           #
# ************************************************************************* #

from pydantic import BaseModel
from typing import Dict


class ParameterType(BaseModel):
    """Represents the type definition of a parameter or return value.

    Attributes:
        type (str): The expected data type (e.g., 'string', 'number').
    """
    type: str


class FunctionDefinition(BaseModel):
    """Represents a complete function definition for the LLM to call.

    Attributes:
        name (str): The name of the function.
        description (str): A brief description of what the function does.
        parameters (Dict[str, ParameterType]): A mapping of parameter names
                                               to their type definitions.
        returns (ParameterType): The expected return type of the function.
    """
    name: str
    description: str
    parameters: Dict[str, ParameterType]
    returns: ParameterType


class PromptInput(BaseModel):
    """Represents a natural language prompt input for testing.

    Attributes:
        prompt (str): The user's question or instruction.
    """
    prompt: str
