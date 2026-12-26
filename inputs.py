import json
from utils import _make_list_from_dict, _get_free_index, _now

class Input:
    def __init__(self,
                 role: str = "user",
                 data: str = "",
                 _from: str = "user",
                 extra_data: dict = {}):
        self.role = role
        self.data = data
        self._from= _from
        self.extra_data = extra_data

        self.input = self._build()
    def _build(self):
        return {}

    def _internal_communication(self, _from: str, text: str, extra_data: dict = {}):
        return {
            "type": "message",
            "source": _from,
            "content": {
                "type": "text",
                "data": text
            },
            "timestamp": _now(),
            "data": extra_data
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
        text = json.dumps(
            self._internal_communication(
                _from=self._from,
                text=self.data,
                extra_data=self.extra_data
            ),
            ensure_ascii=False
        )

        role = "user"
        if self.role == "assistant":
            role = "assistant"
        elif self.role == "system":
            role = "system"
        return {
            "role": role,
            "content": [
                {"type": "text",
                 "text": text
                 }
            ],
        }

class Tool_call(Input):
    pass

class Tool_result:
    def __init__(self, call_id: str, content: str, name: str | None = None):
        self.call_id = call_id
        self.content = content
        self.name = name
        self.output = self._build()

    def _build(self):
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "content": self.content,
        }

def make_tool(
            name: str,
            description: str,
            parameters: dict,
    ):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }