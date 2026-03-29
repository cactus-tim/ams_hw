import argparse
import sys
from assistant import SmartAssistant
from classifier import classify_query
from handlers import route

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", default="friendly")
    parser.add_argument("--memory", default="buffer", choices=["buffer", "summary"])
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    assistant = SmartAssistant(args.character, args.memory, args.model)
    print("=== Assistant CLI ===")

    while True:
        try:
            inp = input("\n> ").strip()
            if not inp: continue
            if inp.startswith("/"):
                cmd = inp.split()
                if cmd[0] == "/quit": break
                if cmd[0] == "/clear": assistant.memory.clear()
                elif cmd[0] == "/help":
                    print("Commands:")
                    print("  /clear - Clear chat history")
                    print("  /character <name> - Change assistant style")
                    print("  /memory <strategy> - Change memory strategy")
                    print("  /status - Show current settings")
                    print("  /help - Show this help message")
                    print("  /quit - Exit the assistant")
                elif cmd[0] == "/character" and len(cmd) > 1: assistant.set_character(cmd[1])
                elif cmd[0] == "/memory" and len(cmd) > 1:
                    strategy = cmd[1].lower()
                    if strategy in ["buffer", "summary"]:
                        assistant.set_memory_strategy(strategy)
                        print(f"Memory strategy changed to: {strategy}")
                    else:
                        print("Invalid strategy. Use 'buffer' or 'summary'.")
                elif cmd[0] == "/status": print(f"{assistant.character} | {assistant.memory.strategy}")
                continue

            cls = classify_query(inp)
            print(f"[{cls.request_type}] ", end="", flush=True)

            full = []
            for chunk in (route(cls, assistant.handlers) | assistant.llm).stream({"input": inp, "history": assistant.memory.get_history()}):
                print(chunk.content, end="", flush=True)
                full.append(chunk.content)

            res = "".join(full)
            assistant.memory.add_interaction(inp, res)
            print(f"\nconf: {cls.confidence:.2f} | tokens: ~{len(res)//4}")

        except KeyboardInterrupt: break
        except Exception as e: print(f"\nError: {e}")

if __name__ == "__main__":
    main()
