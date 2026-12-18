from agentic_chatbot_backend import chatbot
from langchain_core.messages import HumanMessage, BaseMessage

def main():
    user_input = "What is python?"
    thread_id = "1"
    config = {'configurable': {'thread_id': thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=user_input)]
    }
    result = chatbot.invoke(initial_state, config=config)
    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()