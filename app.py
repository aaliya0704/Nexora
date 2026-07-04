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
        with open("chat_history.json", "r", encoding="utf-8") as file:
            conversation_history = json.load(file)

        return True

    except FileNotFoundError:
        return False


# -------------------------
# Terminal Chat Interface
# -------------------------


def main():
    print("=" * 50)
    print("🤖 Welcome to Nexora AI!")
    print("Type 'exit' to end the conversation.")
    print("=" * 50)

    if load_history():
        print("📂 Previous conversation loaded successfully.")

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

        if user_input.lower() == "/load":
            if load_history():
                print("\nNexora: Conversation loaded successfully.")
            else:
                print("\nNexora: No saved conversation found.")

            continue

        print("\nNexora: ", end="", flush=True)

        chat_response(user_input)


if __name__ == "__main__":
    main()
