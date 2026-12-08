import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.globals import set_debug

load_dotenv(override=True)

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL_1 = "claude-haiku-5-5"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_2 = 'nvidia/nemotron-3.5-super-vl:free'

model_1 = ChatAnthropic(api_key=ANTHROPIC_API_KEY, model_name=MODEL_1)
model_2 = ChatOpenRouter(api_key=OPENROUTER_API_KEY, model_name=MODEL_2)


prompt_1 = PromptTemplate(
    input_variables=["user_input"],
    template=(
    "Act as AI teacher, given the input from a user: {user_input}. "
    "Create a short lesson in the following format: "
    "TITLE: 4 words max. "
    "DESC: 30 words max. "
    "QUESTION: 3 questions max, each 10 words max. "
    "If you do not know the user input, respond with 'I do not know!'"
    )
)

prompt_2 = PromptTemplate(
    input_variables=["teacher_input"],
    template=("Act as Arabic Translator, given the input from a teacher: {teacher_input}"
              "Handle the transaltion to Arabic in easy simple way!"
    )
)


def chat_loop() -> None:
    
    try:
        while True:
            user_input = input("User: ")
            
            response = prompt_1 | model_1 | StrOutputParser() | \
                       (lambda output: {"teacher_input": output}) \
                       | prompt_2 | model_2 | StrOutputParser()
            
            print("AI:", response.invoke({'user_input': user_input}))
    except KeyboardInterrupt:
        print('\nGoodbye!')
        

if __name__ == '__main__':
    chat_loop()