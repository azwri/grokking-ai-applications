import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv(override=True)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = "claude-haiku-5-5"

model = ChatAnthropic(api_key=ANTHROPIC_API_KEY, model_name=MODEL)


prompt = PromptTemplate(
    input_variables=["message", "history"],
    template="{history}\nUser: {message}\nAI: "
)


def chat_loop() -> None:
    history_lines: list[str] = []
    
    try:
        while True:
            history_block = '\n'.join(history_lines)
            user_input = input("User: ")
            
            response = model.invoke([
                SystemMessage(content="Always reply in max 20 words. no more!"),
                HumanMessage(content=prompt.format(message=user_input, history=history_block)),
            ])
            print("AI:", response.content)
            history_lines.extend([f'User: {user_input}', f'AI: {response.content}'])
    except KeyboardInterrupt:
        print('\nGoodbye!')
        

if __name__ == '__main__':
    chat_loop()