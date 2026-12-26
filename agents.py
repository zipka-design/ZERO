import logging
import uuid
from google import genai
import os
from dotenv import load_dotenv
import threading
from utils import _make_list_from_dict, _get_free_index, _now
from mcp.server.mcpserver import MCPServer
import asyncio
from openai import OpenAI
from openai import BadRequestError

load_dotenv()

from inputs import *
from mcpManager import *

class Interaction:
    def __init__(self,
                 client,
                 model,
                 base_instruction: str = None,
                 debug: bool = False,):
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

    async def run(
            self,
            input: Input,
            history: dict | None = None,
            mcp_manager: MCPManager | None = None,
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

        prepare_history = [Text(data=prepare_system_instruction, role="system").input] + prepare_history

        """Подготовленная инструменты для ии"""
        prepare_tools = []
        #print(manager.get_tools_sync())
        for tool in await mcp_manager.get_tools():
            prepare_tools.append(
                make_tool(name=tool["name"],
                          description=tool["description"],
                          parameters=tool["inputSchema"])
            )

        """Входим в цикл ии"""
        self.logger.debug(f"Отправляем к ии запрос")
        return_history = []
        while True:
            try:
                i = self.client.chat.completions.create(
                    model=self.model,
                    messages=prepare_history,
                    tools=prepare_tools,
                )
            except BadRequestError as e:
                print(e.response.text)
                raise
            msg = i.choices[0].message

            #assistant_msg = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_msg = {
                    "role": "assistant",
                    "content": msg.content or "",
                    # model_dump сохраняет extra_content.google.thought_signature
                    "tool_calls": [
                        tc.model_dump(exclude_none=True) for tc in msg.tool_calls
                    ],
                }
                #print (assistant_msg)

                prepare_history.append(assistant_msg)
                return_history.append(assistant_msg)

                for tool_call in msg.tool_calls:
                    self.logger.debug(f"ИИ вызвало инструмент: {tool_call.function.name}")
                    self.logger.debug(f"С аргументами: {tool_call.function.arguments}")
                    try:
                        args = json.loads(tool_call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    try:
                        result = await mcp_manager.call_tool(tool_call.function.name, args)
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}

                    tool_msg = Tool_result(
                        call_id=tool_call.id,
                        content=json.dumps(result, ensure_ascii=False)
                    ).output
                    prepare_history.append(tool_msg)
                    return_history.append(tool_msg)
                continue

            assistant_msg = {"role": "assistant", "content": msg.content or ""}
            prepare_history.append(assistant_msg)
            return_history.append(assistant_msg)
            self.logger.debug(f"Ответ ИИ: {msg.content}")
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
                 interaction: Interaction = "",
                 debug: bool = False,
                 mcp_servers: list | None = None,
                 instruction: str = None,
                 ):
        #настройка
        self.name = name
        self.interaction = interaction
        self.debug = debug
        self.mcp_servers = mcp_servers
        self.color = color
        self.instruction = instruction
        self.id = str(uuid.uuid4())

        self.history: dict = {}
        self._history_lock = asyncio.Lock()
        self.free_history_index = 0
        #
        self.schedules = {}

        self.mcp_manager = MCPManager()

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

        self._mcp_ready = False
        self._mcp_lock = None

        self._queue = asyncio.Queue()
        self._run_task = None

    async def _ensure_mcp(self):
        if self._mcp_ready:
            return
        if self._mcp_lock is None:
            self._mcp_lock = asyncio.Lock()
        async with self._mcp_lock:
            if not self._mcp_ready:
                await self._build_mcp()
                self._mcp_ready = True

    async def warm_up(self):
        await self._ensure_mcp()

    async def close(self):
        async with self._history_lock:
            await self.mcp_manager.close()

    async def _build_mcp(self):
        for i in self.mcp_servers or []:
            server_name, command, args = i
            await self.mcp_manager.connect(server_name, command, args)

        mcp = MCPServer(f"ZERO.{self.name}")

        @mcp.tool()
        def get_time() -> str:
            """Текущее время с часовым поясом"""
            return _now()

        @mcp.tool()
        def print_to_user(text: str) -> str:
            """Отправляет пользователю text"""
            print(text)
            return "done"
        await self.mcp_manager.connect_local(f"ZERO_{self.name}", mcp)

    async def invoke(self, pending: Input, extra_instruction: str = "", use_histoty: bool = True):
        await self._ensure_mcp()

        prepare_instruction = f"""Тебя зовут: {self.name}
Твой цвет в формате rgb: {self.color}

{extra_instruction}
{self.instruction}
"""
        if use_histoty:
            async with self._history_lock:
                index = str(self.free_history_index)
                self.free_history_index += 1

                self.logger.info(f"ИНПУТ: {pending.data}")
                self.logger.info(f"Отправляем запрос к interaction")

                response = await self.interaction.run(
                    input=pending,
                    history=self.history,
                    mcp_manager=self.mcp_manager,
                    system_instruction=prepare_instruction,
                )
                self.logger.debug(f"response: {response}")
                self.history[index] = {"input": pending.input, "output": response}

                return self.history[index]
        else:
            self.logger.info(f"ИНПУТ: {pending.data}")
            self.logger.info(f"Отправляем запрос к interaction")

            response = await self.interaction.run(
                input=pending,
                mcp_manager=self.mcp_manager,
                system_instruction=prepare_instruction,
            )
            self.logger.debug(f"response: {response}")

            return {"input": pending.input, "output": response}

    async def run(self):
        extra_instruction = """Ты работаешь бесконечно твоя задача помогать пользователю. Твох разиышлений он не увидит, используй соответствующий инструмент
"""
        self.logger.debug(f"Пошла работа")
        while True:
            item = await self._queue.get()  # спим, пока нет сообщений
            if item is None:  # сигнал остановки
                break

            pending, future = item
            try:
                result = await self.invoke(pending, extra_instruction)
            except Exception as e:
                if not future.done():
                    future.set_exception(e)
            else:
                if not future.done():
                    future.set_result(result)

    async def send(self, pending: Input):
        future = asyncio.get_running_loop().create_future()
        await self._queue.put((pending, future))
        return await future

    async def stop(self):
        await self._queue.put(None)
        if self._run_task is not None:
            await self._run_task
            self._run_task = None

    def __str__(self):
        return json.dumps({
            "name": self.name,
            "color": self.color,
            "instruction": self.instruction,
            "id": self.id,
            "interaction": self.interaction,
            "history": self.history,
            "debug": self.debug,
            #"self": self,
        }, ensure_ascii=False, indent=2, default=str)

#client = OpenAI(api_key=os.getenv("GEMINI_API"),base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
client = OpenAI(api_key=os.getenv("GEMINI_API"),base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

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

async def main():
    print(await verity.invoke(Text(data="привет, запомни 2 ")))
    print(await verity.invoke(Text(data="какое число запомнил"), use_histoty=False))
    # await verity.warm_up()
    # verity._run_task = asyncio.create_task(verity.run())
    #
    # try:
    #     while True:
    #         text = await asyncio.to_thread(input, "Вы: ")
    #         if text.strip().lower() in ("exit", "quit", "выход"):
    #             break
    #
    #         result = await verity.send(Text(data=text))
    #         print("Агент:", result["output"])
    # finally:
    #     await verity.stop()
    #     await verity.close()

if __name__ == "__main__":
    asyncio.run(main())

print(verity.history)