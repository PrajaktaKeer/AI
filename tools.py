from datetime import datetime
import requests
import json
from utilities.utilities import log

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status() #will raise HTTP error if something goes wrong
    return response.text

def get_user_city():
    return "Pune"

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}

    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"🔧 {func_name}({func_args})")
        actual_fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result = actual_fn(**func_args)
    except Exception as e:
        result = f"Error while running {func_name} : {e}"

    log(f" ↳ {result}")
    return str(result)

TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_current_time",
            "description" : "Returns the current date and time as a formatted string.",
            "parameters" : {
                "type": "object",
                "properties" : {}
            }
        }
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_city_weather",
            "description" : "Returns the current weather for a given city.",
            "parameters" : {
                "type": "object",
                "properties" : {
                    "city" : {
                        "type": "string",
                        "description": "The name of the city to get the weather for."
                    }
                },
                "required" : ["city"]
            }
        }
    },
    {
            "type" : "function",
            "function" : {
                "name" : "get_user_city",
                "description" : "Returns the city of the user when user mentions terms like 'my city', 'my place', 'my home', etc. without specifying the city name.",
                "parameters" : {
                    "type": "object",
                    "properties" : {}
                }
            }
        }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_city_weather" : get_city_weather,
    "get_user_city" : get_user_city
}