from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig,
    TextIteratorStreamer,
)
from threading import Thread
import torch
import json


# -------------------------
# Model Configuration
# -------------------------

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
CHAT_HISTORY_FILE = "chat_history.json"
# -------------------------
# Generation Configuration
# -------------------------

MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.1
DO_SAMPLE = True

generation_config = GenerationConfig(
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_p=TOP_P,
    repetition_penalty=REPETITION_PENALTY,
    do_sample=DO_SAMPLE,
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype="auto", device_map="auto"
)


print("✅ Nexora is ready!")


# -------------------------
# Prompt Builder
# -------------------------

SYSTEM_PROMPT = """
You are Nexora, a helpful, friendly, and intelligent AI assistant.

Your job is to answer the user's questions clearly, accurately, and honestly.

Guidelines:
- Respond naturally like a conversational assistant.
- Answer only what the user asks.
- Do not invent previous conversations or user information.
- If you do not know something, admit it instead of making up an answer.
- Keep responses concise unless the user asks for more detail.
- Be polite, professional, and easy to understand.
- Never pretend the user said something they didn't.
"""


# -------------------------
# Conversation History
# -------------------------

conversation_history = []
MAX_HISTORY = 20


def build_prompt():
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    messages.extend(conversation_history)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    return prompt


# -------------------------
# Response Generator
# -------------------------


def generate_response(prompt):
    # Convert prompt into tokens
    inputs = tokenizer(prompt, return_tensors="pt")

    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    # Create the streamer
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    # Arguments for model.generate()
    generation_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "generation_config": generation_config,
        "streamer": streamer,
    }

    # Run generation in a separate thread
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    # Collect the streamed text
    response = ""

    for new_text in streamer:
        print(new_text, end="", flush=True)
        response += new_text

    print()  # Move to the next line after streaming finishes

    return response.strip()


# -------------------------
# Chat Function
# -------------------------


def chat_response(user_input):
    # Store the user's message
    conversation_history.append({"role": "user", "content": user_input})

    prompt = build_prompt()

    response = generate_response(prompt)

    # Store Nexora's reply
    conversation_history.append({"role": "assistant", "content": response})

    if len(conversation_history) > MAX_HISTORY:
        conversation_history[:] = conversation_history[-MAX_HISTORY:]

    return response


def save_history():
    with open(CHAT_HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(
            conversation_history,
            file,
            indent=4,
            ensure_ascii=False,
        )


def load_history():
    global conversation_history

    try:
        with open(CHAT_HISTORY_FILE, "r", encoding="utf-8") as file:
            loaded_history = json.load(
                file
            )  # this reads + converts the contents of the json file into a python objects and stores them in a new variable named loaded_history.
    # Now the loaded_history is a list of small dictionaries each dictionary is a past conversation messages between nexora and the user
    # once the loaded_history list is ready, we validate it
    # here we describe the 3 possible errors that could occur while reading the file, so we make provision to handle those errors by raising exceptions for each error.

    except (
        FileNotFoundError
    ):  # if the json file to be read cannot be found,then this exception is raised
        return "missing"

    except json.JSONDecodeError as error:  # this exception is raised if the contents of the file being read are changed in a way that they cannot be converted into python objects. the error info is stored in the variable "error", so that we can access the line number, column number, and other details of that error.
        print(
            f"\nNexora: The saved conversation file contains invalid JSON "
            f"(line {error.lineno}, column {error.colno})."  # displaying the line number and column number of error
        )
        return "error"

    except OSError as error:
        print(f"\nNexora: Could not read the conversation file: {error}")
        return "error"

    # checking if the loaded json data in loaded_history variable is a list, if it is not a list we return "error":
    if not isinstance(
        loaded_history, list
    ):  # if loaded_history is not a list return error:
        print("\nNexora: Invalid  conversation history format.")
        return "error"

    for index, message in enumerate(
        loaded_history
    ):  # taking one message dictionary from the loaded_history list at a time, here the enumerate() gives us the index of the message as well aling with the message.
        if not isinstance(
            message, dict
        ):  # checking if the current message being iterated over is a dictionary, if not then we return "error":
            print(f"\nNexora: Invalid message at position {index}.")
            return "error"

        if (
            message.get("role") not in ["user", "assistant"]
        ):  # extracting(.get()) the role value of the message dictionary and checking if it is one of the list members ["user" or "assistant"] -> if it is neither of the two, return "error"
            print(f"\nNexora: Invalid message role at position {index}.")
            return "error"

        if not isinstance(
            message.get("content"), str
        ):  # checking of the content value of the message dictionary is a string -> if not then we return "error"
            print(f"\nNexora: Invalid message content at position {index}.")
            return "error"

        # after the loaded_history has passed all the validations and checks -> we load it into the conversation_history list we had declared globally earlier:
    conversation_history = loaded_history
    return "loaded"


# -------------------------
# Terminal Chat Interface
# -------------------------


def main():
    print("=" * 50)
    print("Welcome to Nexora AI!")
    print("Type 'exit' to end the conversation.")
    print("=" * 50)

    history_status = load_history()
    if history_status == "loaded":
        print("Previous conversation loaded successfully.")

    while True:
        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit"]:
            print("\nNexora: Goodbye! Have a great day.")
            break

        if user_input.lower() == "/clear":
            conversation_history.clear()

            print(
                "\nNexora: Conversation history has been cleared. How can I help you?"
            )

            continue
        if user_input.lower() == "/help":
            print("\n========== Nexora Help ==========")
            print("Available commands:\n")
            print("/help     - Show this help menu")
            print("/history  - View the current conversation")
            print("/save     - Save the conversation")
            print("/load     - Load the last saved conversation")
            print("/clear    - Clear the current conversation")
            print("/exit     - Exit Nexora")
            print(
                "\nYou can also ask me questions about programming, AI, technology, science, and much more!"
            )
            print("=================================")

            continue

        if user_input.lower() == "/history":
            if not conversation_history:
                print("\nNexora: No conversation history available.")
                continue
            print("\n========== Conversation History ==========\n")

            for message in conversation_history:
                if message["role"] == "user":
                    print(f"You: {message['content']}\n")

                elif message["role"] == "assistant":
                    print(f"Nexora: {message['content']}\n")

            print("==========================================")

            continue

        if user_input.lower() == "/save":
            save_history()

            print("\nNexora: Conversation saved successfully.")

            continue

        if user_input.lower() == "/load":  # checks if the user input is /load
            # user_input -> contains whatever the user typed -> it is converted into lower case
            # if the user input is /load -> calls the load_history() -> that function reads + converts the JSON contents of the chat_history .json file into python objects and stores that into the loaded_history list, validates that list. the validations returns one of the 3 results: "loaded"/"missing"/"error" -> this value is returned by the load_history() and the returned value is assigned to history_status variable
            history_status = load_history()

            if history_status == "loaded":
                print("\nNexora: Conversation loaded successfully.")
            elif history_status == "missing":
                print("\nNexora: No saved conversation found.")

            continue

        print("\nNexora: ", end="", flush=True)

        chat_response(user_input)


if __name__ == "__main__":
    main()
