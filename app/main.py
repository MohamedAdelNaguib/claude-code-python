import argparse
import os
import sys
import json
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


from pathlib import Path

class Tool:
    def describe(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.properties,
                    "required": self.required_properties,
                },
            },
        }

    def execute(self, **kwargs):
        raise RuntimeError("Not implemented")


class ReadTool(Tool):
    name = "Read"
    description = "Read and return the contents of a file"
    properties = {
        "file_path": {
            "type": "string",
            "description": "The path to the file to read",
        }
    }
    required_properties = ["file_path"]

    def execute(self, **kwargs):
        return Path(kwargs["file_path"]).read_text()


class WriteTool(Tool):
    name = "Write"
    description = "Write content to a file"
    properties = {
        "file_path": {
            "type": "string",
            "description": "The path of the file to write to",
        },
        "content": {
            "type": "string",
            "description": "The content to write to the file",
        },
    }
    required_properties = ["file_path", "content"]

    def execute(self, **kwargs):
        Path(kwargs["file_path"]).write_text(kwargs["content"])
        return f"File written to {kwargs['file_path']}"


class BashTool(Tool):
    name = "Bash"
    description = "Execute a shell command"
    properties = {
        "command": {
            "type": "string",
            "description": "The command to execute",
        }
    }
    required_properties = ["command"]

    def execute(self, **kwargs):
        result = subprocess.run(kwargs["command"], shell=True, capture_output=True, text=True)
        return result.stdout + result.stderr


TOOLS = {
    ReadTool.name: ReadTool(),
    WriteTool.name: WriteTool(),
    BashTool.name: BashTool(),
}

tool_descriptions = [tool.describe() for tool in TOOLS.values()]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "user", "content": args.p}]
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tool_descriptions
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")
        
        message = chat.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print(message.content)
            break
        
        for tool_call in message.tool_calls:
            fn = tool_call.function
            function_name = fn.name
            args = json.loads(fn.arguments)
            tool_instance = TOOLS.get(function_name)
            
            if tool_instance:
                result = tool_instance.execute(**args)
                messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
            else:
                 messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": f"Error: Tool {function_name} not found",
                        }
                    )

if __name__ == "__main__":
    main()
