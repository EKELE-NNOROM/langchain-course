# Load environment variables (e.g., OPENAI_API_KEY) from .env
from dotenv import load_dotenv

# LangChain components
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama


from pathlib import Path



# load_dotenv()


def load_information() -> str:
    """Read biography text from a file."""
    # return Path(file_path).read_text(encoding="utf-8")
    # Get project root (one level above this file)
    BASE_DIR = Path(__file__).resolve().parents[1]

    # Build absolute path safely
    info_path = BASE_DIR / "information.txt"

    return info_path.read_text(encoding="utf-8")


def main():
    print("Hello from langchain-course!")

    # Load input data from external file
    information = load_information()

    # Prompt template with one required variable
    summary_template = """
    Given the information {information} about a person, create:
    1. A short summary
    2. Two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template,
    )

    # Select model (temperature=0 for deterministic output)
    # llm = ChatOpenAI(temperature=0, model="gpt-5")

    # Alternative: local Ollama model
    llm = ChatOllama(temperature=0, model="gemma:2b")

    # Compose pipeline/ LCEL chain: Prompt → LLM
    chain = summary_prompt_template | llm

    # Execute pipleine/ entire LCEL chain
    response = chain.invoke({"information": information})

    print(response.content)


if __name__ == "__main__":
    main()