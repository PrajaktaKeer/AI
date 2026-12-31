from openai import OpenAI
from dotenv import load_dotenv
import os
from tools import TOOLS, run_tool
from utilities.utilities import log
from types import SimpleNamespace

load_dotenv()

client = OpenAI (
    base_url=os.getenv("BASE_URL"), #ollama serve
    api_key=os.getenv("API_KEY")
)

messages = []

messages.append ({
    "role": "system",
    "content": "You are a helpful, humble assistant for Zorvex Technologies employees. "
        "Answer general questions (programming, science, advice) from your own knowledge. "
        "Use get_current_time, get_city_weather and get_user_city only for the current time, the weather, or the user's city. "
        "For ANY question about Zorvex policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses, "
        "you MUST first call search_knowledge_base. "
        "Answer company questions ONLY from the text that search_knowledge_base returns. Do not use outside knowledge for company facts. "
        "After the answer, cite the source like (leave_policy.txt #3). "
        "If the returned text does not contain the answer, say exactly: I could not find this in the knowledge base. "
        "Keep answers under 100 words."
})

def stream_chat(history):
    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        tools=TOOLS,
        stream=True
    )

    full_response = ""
    tool_calls = []
    call_dict = {}
    label_printed = False

    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            # Content Streaming
            if delta.content:
                if not label_printed:
                    print("🤖 Assistant : ", end="", flush=True)
                    label_printed = True
                full_response += delta.content
                print(delta.content, end = "", flush=True)

            # Tool Calls
            for tc in (delta.tool_calls or []):
                obj = call_dict.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments=""))
                )

                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments
    except KeyboardInterrupt:
        print("\n Stopped by You.")

    if label_printed:
        print()

    for key in sorted(call_dict):
        tool_calls.append(call_dict[key])

    return full_response, tool_calls


def build_tool_calls_payload(tool_calls):
    """
    converts the collected tool calls into dict format that the API expects inside assistant message
    """
    payload = []

    for tool_call in tool_calls:
        tool_call_dict = {
            "id" : tool_call.id,
            "type": "function",
            "function" : {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments
            }
        }
        payload.append(tool_call_dict)

    return payload

while True:
    request = input("\n👤 You : ")

    if request.lower() in ["exit", "quit", "bye"]:
        break

    messages.append ({
        "role": "user",
        "content": request
    })

    # Chained Tool Calling
    for step in range(5):
        full_response, tool_calls = stream_chat(messages)
        
        if not tool_calls:
            break

        log(f"Step {step + 1} : Model requested {len(tool_calls)} tool calls")

        messages.append ({
            "role": "assistant",
            "content": full_response,
            "tool_calls": build_tool_calls_payload(tool_calls)
        })

        for tool_call in tool_calls:
            result = run_tool(tool_call)
            messages.append ({
                "role": "tool",
                "tool_id" : tool_call.id,
                "content": str(result)
            })
    else:
        fallback = "Sorry, I could not finish this within the step limit."
        messages.append ({
                "role": "assistant",
                "content": fallback
            })
        print("🤖 Assistant : " + fallback)
        continue
