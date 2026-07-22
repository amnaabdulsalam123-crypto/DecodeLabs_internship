"""
Project 1: Rule-Based AI Chatbot
DecodeLabs Industrial Training Kit - Batch 2026

Goal: A simple rule-based chatbot that responds to predefined user
inputs using dictionary lookups (not if-elif ladders), runs in a
continuous loop, and exits cleanly on command.
"""

# ---------------------------------------------------------
# KNOWLEDGE BASE (Dictionary = O(1) lookup, per the deck's
# "Pivot: Hash Maps & Dictionaries" section)
# ---------------------------------------------------------
responses = {
    "hello": "Hi there! How can I help you today?",
    "hi": "Hello! What can I do for you?",
    "how are you": "I'm just a program, but I'm running smoothly! How about you?",
    "what is your name": "I'm ChatBot, your friendly rule-based assistant.",
    "help": "You can say: hello, how are you, what is your name, or bye.",
    "bye": "Goodbye! Have a great day.",
    "exit": "Session ended. Goodbye!",
}

# Commands that should end the loop (the "Kill Command")
EXIT_COMMANDS = {"bye", "exit", "quit"}


def get_response(user_input: str) -> str:
    """Look up a cleaned user input and return a matching reply,
    or a fallback if nothing matches."""
    return responses.get(user_input, "I do not understand. Type 'help' for options.")


def run_chatbot():
    print("=" * 50)
    print(" Rule-Based Chatbot - Project 1 (DecodeLabs)")
    print(" Type 'bye' or 'exit' to end the conversation.")
    print("=" * 50)

    while True:  # PHASE: The Heartbeat - infinite loop
        raw_input_text = input("You: ")

        # PHASE 1: Sanitization & Normalization
        clean_input = raw_input_text.lower().strip()

        if clean_input in EXIT_COMMANDS:
            print(f"Bot: {responses.get(clean_input, 'Goodbye!')}")
            break  # Kill Command

        reply = get_response(clean_input)
        print(f"Bot: {reply}")


if __name__ == "__main__":
    run_chatbot()
