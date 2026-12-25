from openai import OpenAI
from dotenv import load_dotenv
import os
from tools import TOOLS, run_tool
from utilities.utilities import log

load_dotenv()

client = OpenAI (
    base_url=os.getenv("BASE_URL"), #ollama serve
    api_key=os.getenv("API_KEY")
)

messages = []

messages.append ({
    "role": "system",
    "content": "Reply no longer than 100 words."
})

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
        response = client.chat.completions.create(
                model=os.getenv("MODEL"),
                messages=messages,
                tools=TOOLS
            )
        
        msg = response.choices[0].message
        
        if not msg.tool_calls:
            break

        log(f"Step {step + 1} : Model requested {len(msg.tool_calls)} tool calls")

        messages.append(msg)

        for tool_call in msg.tool_calls:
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

    messages.append ({
        "role": "assistant",
        "content": msg.content
    })

    print("🤖 Assistant : " + (msg.content or ""))
