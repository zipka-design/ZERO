from types import FunctionType
from typing import Self
from urllib import response
import logging
import inspect
from zoneinfo import available_timezones
from google.genai import types

from google import genai
import os
from dotenv import load_dotenv
import json

from google.genai._gaos.types.interactions import content

load_dotenv()

class Input:
    def __init__(self,
                 role: str = "user",
                 data = None,):
        self.role = role
        self.data = data

        self.input = self._build()
    def _build(self):
        return {}

class Image(Input):
    pass

class Text(Input):
    def _build(self):
        r = {
            "type": "user_input" if self.role == "user" else "model_output",
            "content": [
                {
                    "type": "text",
                    "text": self.data
                }
            ]
        }
        return r

class Tool_call(Input):
    pass

class Tool_response(Input):
    pass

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

    def run(
            self,
            input: Input,
            history: list | None = None,
            tools: list[FunctionType] = None,
            response_format: type | None = None,
    ) -> list[dict]:
        self.logger.info(f"Начинаем")
        if history is None:
            history = []

        prepare_history = history + [input.input]
        self.logger.debug(f"history.append: {prepare_history}")

        prepare_history = [
            x
            for sub in prepare_history
            for x in (sub if isinstance(sub, list) else [sub])
        ]

        self.logger.debug(f"История: {prepare_history}")
        self.logger.debug(f"Отправляем к ии запрос")

        return_history = []

        while True:
            i = self.client.interactions.create(
                model=self.model,
                input=prepare_history,
                response_format=response_format,
                system_instruction=self.system_instruction,
                store=False,
            )

            new_steps = []
            for step in i.steps:
                self.logger.debug(f"step: {step.model_dump()}")
                new_steps.append(step.model_dump())

            return_history.extend(new_steps)
            prepare_history += new_steps

            break

        return [input.input] + return_history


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
                 ):
        #настройка
        self.name = name
        self.response_format = response_format
        self.interaction = interaction
        self.debug = debug

        self.history: list = []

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

            response_format=self.response_format,
        )
        self.logger.debug(f"response: {response}")

        self.history.append(response)

        self.logger.debug(f"history: {self.history}")
        return response[-1]

    def __str__(self):
        return f"""name: {self.name}
response_format: {self.response_format}

interaction: (
{self.interaction}
)

history: {self.history}
debug: {self.debug}
"""

client = genai.Client(api_key=os.getenv("GEMINI_API"))

verity = Agent(
    "Verity",
    interaction = Interaction(
        client,
        model="gemini-3.1-flash-lite",
        debug=True,
    ),
    debug = True
)
print(verity.invoke(Text(role="user", data="сложи 2 и 3")))
print(verity.invoke(Text(role="user", data="что я спрашивал")))
#print(verity)