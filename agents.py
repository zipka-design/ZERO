from types import FunctionType
from typing import Self
from urllib import response
import logging
import inspect
from zoneinfo import available_timezones

from google import genai
import os
from dotenv import load_dotenv
import json

load_dotenv()

type_names = {
    str: "string",
    int: "integer",
    float: "float",
    bool: "boolean",
    list: "array",
    dict: "object",
}

class Image:
    pass

class Text:
    pass

class Tool:
    pass

class Input:
    def __init__(self,
                 input_type,
                 data,
                 payload: dict | None = None,
                 debug:bool = False,):
        self.input_type = input_type
        self.data = data
        self.payload = payload or {}
        self.debug = debug

        self.input = self._build()

    def _build(self) -> list[dict]:
        result = []

        if self.payload:
            result.append(self.payload)

        elif self.input_type is Text:
            result.append({
                "type": "text",
                "text": self.data,
            })

        elif self.input_type is Image:
            pass

        elif self.input_type is Tool:
            pass

        return result

    def __str__(self):
        return f"""input_type: {self.input_type}
input: {self.input}"""

class Interaction:
    def __init__(self,
                 client,
                 model,
                 system_instruction = "",
                 debug:bool = False,):
        self.client = client
        self.model = model
        self.system_instruction = system_instruction
        self.debug = debug

        self.logger = logging.getLogger(f"Interaction")
        self.logger.setLevel(logging.DEBUG if self.debug else logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler()

            formatter = logging.Formatter(
                "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
                datefmt="%H:%M:%S"
            )

            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def _build_tools(self, functions):
        available_tools = []
        available_functions = {}
        for func in functions:
            name = func.__name__
            doc = inspect.getdoc(func)

            result = {
                "description": "",
                "args": {},
                "return": "",
            }

            parts = [
                part.strip()
                for section in doc.split("Args:")
                for part in section.split("Returns:")
            ]
            # print(parts)

            result["description"] = parts[0]
            result["return"] = parts[2]

            for arg in (parts[1].split("\n")):
                name_desc = arg.split(":")
                result["args"][name_desc[0].strip()] = name_desc[1].strip()

            description = result["description"] + "\n" + result["return"]

            template = {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                    },
                    "required": [],
                },
            }
            for propery, description_propery in result["args"].items():
                param = inspect.signature(func).parameters[propery]
                param_name = param.name
                type_name = type_names.get(param.annotation)

                template["parameters"]["properties"][param_name] = {
                    "type": type_name,
                    "description": description_propery,
                }
                template["parameters"]["required"].append(param_name)

            # print(template)
            available_tools.append(template)
            available_functions[name] = func

        return available_tools, available_functions

    def run(
            self,
            input: Input,
            history: list[dict],
            tools: list[FunctionType] = None,
            response_format: type | None = None,
    ) -> list[dict]:
        # self.available_tools = []
        # self.available_functions = {}

        available_tools, available_functions = self._build_tools(tools)

        self.logger.info(f"Начинаем цикл")
        self.logger.debug(f"input: {input}")

        interactions = []
        previous_interaction_id = None

        current_input = input.input

        while True:
            self.logger.debug(f"Отправляем к ии запрос")
            i = self.client.interactions.create(
                model=self.model,
                input=current_input,
                response_format=response_format,
                tools=available_tools,
                system_instruction=self.system_instruction,
                previous_interaction_id=previous_interaction_id,
            )
            self.logger.debug(f"Получили ответ")

            interactions.append(i)

            tools_calls = []
            self.logger.debug(f"i.steps: {i.steps}")
            for step in i.steps:
                if step.type == "function_call":
                    self.logger.debug(f"Function to call: {step.name}")
                    self.logger.debug(f"Arguments: {step.arguments}")

                    func_to_call = step.name
                    args = step.arguments

                    result = available_functions[func_to_call](**args)
                    self.logger.debug(result)

                    tools_calls.append({
                        "type": "function_result",
                        "name": func_to_call,
                        "call_id": step.id,
                        "result": [{"type": "text", "text": json.dumps(result)}],
                    })
                else:
                    pass
                    #self.logger.debug(f"i.output_text: {i.output_text}")

            if not tools_calls:
                self.logger.debug("Вышли из цикла")
                break

            previous_interaction_id = i.id
            current_input = tools_calls

        return interactions


    def __str__(self):
        return f"""model: {self.model}
system_instruction: {self.system_instruction}
debug: {self.debug}"""


class Agent:
    def __init__(self,
                 name: str,
                 response_format: type | None = None,
                 interaction: Interaction = None,
                 debug: bool = False,
                 tools: list[FunctionType] = None,):
        #настройка
        self.name = name
        self.tools = tools if tools is not None else []
        self.response_format = response_format
        self.interaction = interaction
        self.debug = debug

        self.history: list[dict] = []

        self.logger = logging.getLogger(f"Agent.{name}")
        self.logger.setLevel(logging.DEBUG if self.debug else logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler()

            formatter = logging.Formatter(
                "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
                datefmt="%H:%M:%S"
            )

            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def invoke(self, input: Input):
        self.logger.info(f"Отправляем запрос к interaction")
        response = self.interaction.run(
            input=input,
            history=self.history,
            tools=self.tools,

            response_format=self.response_format,
        )
        self.logger.debug(f"response: {response}")

        return response

    def __str__(self):
        return f"""name: {self.name}
tools: {self.tools}
response_format: {self.response_format}

interaction: (
{self.interaction}
)

history: {self.history}
debug: {self.debug}
"""

client = genai.Client(api_key=os.getenv("GEMINI_API"))

def sum(a:int,b:int):
    """суммирует 2 числа

        Args:
            a: первое число
            b: второе число
        Returns:
            Вернет их сумму
        """
    return a+b

verity = Agent(
    "Verity",
    interaction = Interaction(
        client,
        model="gemini-3.1-flash-lite",
        debug=True,
    ),
    debug = True,
    tools=[sum],
)
print(verity.invoke(Input(Text,"сложи 2 и 3"))[-1].output_text)
print(verity)