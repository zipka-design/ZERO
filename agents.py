import logging
import uuid
from datetime import datetime, timedelta
from google import genai
import os
from dotenv import load_dotenv
import json
import queue
import threading
from datetime import datetime
from utils import _make_list_from_dict, _get_free_index
from mcp.server.mcpserver import MCPServer

load_dotenv()

class Input:
    def __init__(self,
                 role: str = "user",
                 data: str = "",
                 _from: str = "user"):
        self.role = role
        self.data = data
        self._from= _from

        self.input = self._build()
    def _build(self):
        return {}
    def _now(self) -> str:
        """Получить текущую дату"""
        now = datetime.now().astimezone()
        return now.isoformat(timespec="seconds")
    def _internal_communication(self, _from: str, text: str):
        now = self._now()
        return {
            "type": "message",
            "source": _from,
            "content": {
                "type": "text",
                "data": text
            },
            "timestamp": now
        }
    def __str__(self):
        return json.dumps({
            "role": self.role,
            "data": self.data,
            "input": self.input,
            "_from": self._from,
        }, ensure_ascii=False, indent=2)

class Image(Input):
    pass

class Text(Input):
    FALLBACK = "Пользователь ничего не просил"

    def _build(self):
        text = json.dumps(self._internal_communication(_from=self._from, text=self.data), ensure_ascii=False)
        return {
            "type": "user_input" if self.role == "user" else "model_output",
            "content": [
                {"type": "text",
                 "text": text
                 }
            ],
        }

class Tool_call(Input):
    pass

class Tool_result():
    def __init__(self,
                 name: str,
                 call_id: str,
                 result: dict):
        self.name = name
        self.call_id = call_id
        self.result = result

        self.output = self._build()
    def _build(self):
        r = {
            "type": "function_result",
            "name": self.name,
            "call_id": self.call_id,
            "result": [{"type": "text", "text": json.dumps(self.result)}],
        }
        return r

def make_tool(
            name: str,
            description: str,
            parameters: dict,
    ):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": parameters,
    }

class Interaction:
    def __init__(self,
                 client,
                 model,
                 base_instruction: str = None,
                 debug:bool = False,):
        self.client = client
        self.model = model
        self.base_instruction = base_instruction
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
            self.logger.propagate = False

    def run(
            self,
            input: Input,
            history: dict | None = None,
            mcp_servers: list | None = None,
            response_format: type | None = None,
            system_instruction: str = None,
    ) -> list[dict]:
        self.logger.info(f"Начинаем")
        self.logger.debug(f"{input}")
        if history is None:
            history = {}

        """Системная иструкция для ии"""
        parts = [p for p in (self.base_instruction, system_instruction) if p]
        prepare_system_instruction = "\n\n".join(parts)
        self.logger.debug(f"prepare_system_instruction: {prepare_system_instruction[:10]}...")

        """Подготовленная история для ии"""
        prepare_history = _make_list_from_dict(history)
        prepare_history.append(input.input)
        self.logger.debug(f"prepare_history: {prepare_history}")

        """Подготовленная инструменты для ии"""
        prepare_tools = []
        tools = []
        for mcp in mcp_servers or []:
            for tool in mcp._tool_manager.list_tools():
                prepare_tools.append(make_tool(name=tool.name, description=tool.description, parameters=tool.parameters))
                tools.append(tool)

        """Входим в цикл ии"""
        self.logger.debug(f"Отправляем к ии запрос")
        return_history = []
        while True:
            i = self.client.interactions.create(
                model=self.model,
                input=prepare_history,
                response_format=response_format,
                system_instruction=prepare_system_instruction,
                store=False,
                tools=prepare_tools,
            )

            call_tool = False
            new_steps = []
            for step in i.steps or []:
                d = step.model_dump()
                new_steps.append(d)

                if step.type == "function_call":
                    self.logger.debug(f"ИИ вызвало инструмент: {step.name}")
                    self.logger.debug(f"С аргументами: {step.arguments}")

                    call_tool = True
                    fn = next((t for t in tools if t.name == step.name), None)

                    if fn is None:
                        result = {"error": f"инструмент {step.name!r} не существует"}
                    else:
                        try:
                            result = fn.fn(**(step.arguments or {}))
                        except Exception as e:
                            result = {"error": f"{type(e).__name__}: {e}"}

                    new_steps.append(Tool_result(
                        name=step.name, call_id=step.id, result=result,
                    ).output)

                if step.type == "model_output":
                    self.logger.debug(f"Ответ ИИ: {i.output_text}")

            return_history.extend(new_steps)
            prepare_history += new_steps

            if not call_tool:
                self.logger.debug(f"Закончили ии не вызвала инструмент ")
                break

        #self.logger.debug(f"return_history: {return_history}")
        return return_history


    def __str__(self):
        return json.dumps({
            "model": self.model,
            "base_instruction": self.base_instruction,
            "debug": self.debug,
        }, ensure_ascii=False, indent=2)

class Agent:
    def __init__(self,
                 name: str,
                 color: tuple,
                 response_format: type | None = None,
                 interaction: Interaction = None,
                 debug: bool = False,
                 mcp_servers: list | None = None,
                 instruction: str = None,
                 ):
        #настройка
        self.name = name
        self.response_format = response_format
        self.interaction = interaction
        self.debug = debug
        self.mcp_servers = mcp_servers
        self.color = color
        self.instruction = instruction
        self.id = str(uuid.uuid4())

        self.history: dict = {}
        self.input_queue = queue.Queue()
        # {
        #     "id":{
        #        "seconds": int
        #        "text": str
        #    }
        # }
        self.schedules = {}
        self.mcp = self._make_mcp()
        self.mcp_servers = [self.mcp, *(mcp_servers or [])]

        self.stop_event = threading.Event()
        self.thread = None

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
            self.logger.propagate = False

    def invoke(self, first_input: Input):
        pending = first_input

        while not self.stop_event.is_set():
            prepare_instruction = f"""Тебя зовут: {self.name}
Твой цвет в формате rgb: {self.color}

Ты агент работаешь бесконечно, занимайся разными делами. Твоя задача помогать пользователю, например что-то не забыть, о чем-то напомнить
не спрашивай у пользователя что еще надо сделать, думай о своем пока не наступит время выполнять

{self.instruction}
"""
            if pending is None:
                pending = self._pop_due_schedule()
            if pending is None:
                try:
                    pending = self.input_queue.get(timeout=self._next_timeout())
                    if pending is None:  # stop()
                        break
                except queue.Empty:
                    pending = self._pop_due_schedule()
                    if pending is None:
                        pending = Text(data="")

            self.logger.info(f"Отправляем запрос к interaction")

            response = self.interaction.run(
                input=pending,
                history=self.history,
                mcp_servers=self.mcp_servers,
                response_format=self.response_format,
                system_instruction=prepare_instruction,
            )
            self.logger.debug(f"response: {response}")

            list_indexs = (int(k) for k in self.history)
            index = str(_get_free_index(list_indexs))
            self.history[index] = {"input": pending.input, "output": response}

            pending = None

    def start(self, input: Input = Text()):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self.invoke,
            args=(input,),
            daemon=True,
        )
        self.thread.start()
    def stop(self):
        self.stop_event.set()
        self.input_queue.put(None)
    def join(self, timeout=None):
        if self.thread:
            self.thread.join(timeout)
    def send(self,input: Input):
        self.input_queue.put(input)

    def add_schedule(self, text: str, seconds: int, at: str | None = None):
        now = datetime.now().astimezone()
        if (seconds is None) == (at is None):
            return "error: укажи ровно одно из seconds / at"
        try:
            if seconds is not None:
                due = now + timedelta(seconds=int(seconds))
            else:
                due = datetime.fromisoformat(at)
                if due.tzinfo is None:
                    due = due.astimezone()
        except (TypeError, ValueError) as e:
            return f"error: {e}"
        if due <= now:
            return f"error: время уже прошло, сейчас {now.isoformat(timespec='seconds')}"

        list_idxs = (int(k) for k in self.schedules)
        idx = str(_get_free_index(list_idxs))

        self.schedules[idx] = {
            "due_at": due,
            "text": text,
        }
        self.logger.debug(f"schedule: {self.schedules}")

        return f"scheduled {idx} at {due.isoformat(timespec='seconds')}"

    def _pop_due_schedule(self):
        now = datetime.now().astimezone()
        for k, s in list(self.schedules.items()):
            if s["due_at"] <= now:
                del self.schedules[k]
                return Text(data=f"Напоминание: {s['text']}", _from="schedule")
        return None

    def _next_timeout(self) -> float:
        if not self.schedules:
            return 100.0
        nearest = min(s["due_at"] for s in self.schedules.values())
        return max(0.0, min(100.0, (nearest - datetime.now().astimezone()).total_seconds()))

    def _make_mcp(self):
        mcp = MCPServer(f"ZERO.{self.name}")

        @mcp.tool()
        def schedule(text: str, seconds: int | None = None, at: str | None = None) -> str:
            """Напоминание. seconds — через сколько секунд; at — точное время ISO 8601 с поясом
            (напр. 2026-12-22T09:00:00+03:00). Укажи ровно одно."""
            return self.add_schedule(text=text, seconds=seconds, at=at)

        @mcp.tool()
        def get_time() -> str:
            """Текущее время с часовым поясом"""
            return datetime.now().astimezone().isoformat(timespec="seconds")

        return mcp
    def __str__(self):
        return json.dumps({
            "name": self.name,
            "color": self.color,
            "instruction": self.instruction,
            "response_format": self.response_format,
            "id": self.id,
            "interaction": self.interaction,
            "history": self.history,
            "debug": self.debug,
            #"self": self,
        }, ensure_ascii=False, indent=2, default=str)

client = genai.Client(api_key=os.getenv("GEMINI_API"))

debug = True

gemini_3_1_interaction = Interaction(
        client,
        model = "gemini-3.1-flash-lite",
        base_instruction = "",
        debug = True,
    )
verity = Agent(
    "Verity",
    color = (255,255,0),
    interaction = gemini_3_1_interaction,
    mcp_servers=[],
    instruction="",
    debug = debug
)

if __name__ == "__main__":
    verity.start(Text(data="Поставь напоминание через 60 секунд открыть окно"))
    while True:
        i = input("> ")
        verity.send(Text(data=i))