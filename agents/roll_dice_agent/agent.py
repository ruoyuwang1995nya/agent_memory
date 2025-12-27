from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.apps import App
from google.adk.sessions.database_session_service import DatabaseSessionService
import os
from .constants import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL
#from dotenv import load_dotenv
#load_dotenv()


db_url = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./agent_sessions.db")
session_service = DatabaseSessionService(db_url=db_url)

model_name = os.getenv("LLM_MODEL", LLM_MODEL)
model_api_key = os.getenv("LLM_API_KEY", LLM_API_KEY)
model_base_url = os.getenv("LLM_BASE_URL", LLM_BASE_URL)

# Note: Session service is configured at the App level, not Agent level
# If you need custom session storage, create an App wrapper instead of using LlmAgent directly

description="""
Your are a dice throwing agent specialized in simulating dice rolls based on user requests.
""" 

global_instruction = """
Throw dice as per user requests, ensuring randomness and fairness.
"""

instruction ="""
Nothing fancy here, just roll the dice as requested by the user.
"""


def roll_dice(sides: int, rolls: int) -> str:
    """
    Simulate rolling dice and return the results as a string.

    Args:
        sides (int): Number of sides on each die (e.g., 6 for a standard die).
        rolls (int): Number of dice to roll.

    Returns:
        str: A string summarizing the results of the dice rolls, formatted as 'Rolled {rolls}d{sides}: result1, result2, ...'.
    """
    import random
    results = [random.randint(1, sides) for _ in range(rolls)]
    return f"Rolled {rolls}d{sides}: " + ", ".join(map(str, results))


def is_prime(n: int) -> bool:
    """Return True if n is a prime number, else False."""
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def count_primes_in_roll(sides: int, rolls: int) -> str:
    """
    Roll dice and count how many results are prime numbers.

    Args:
        sides (int): Number of sides on each die.
        rolls (int): Number of dice to roll.

    Returns:
        str: Summary including the roll results and the prime count.
    """
    import random
    results = [random.randint(1, sides) for _ in range(rolls)]
    prime_count = sum(1 for r in results if is_prime(r))
    return (
        f"Rolled {rolls}d{sides}: " + 
        ", ".join(map(str, results)) + 
        f" | primes: {prime_count}"
    )




root_agent = LlmAgent(
    name='dice_roll_agent',
    model=LiteLlm(
        model=model_name,
        base_url=model_base_url,
        api_key=model_api_key
    ),
    description=description,
    instruction=instruction,
    global_instruction=global_instruction,
    tools=[roll_dice, count_primes_in_roll]
    )

app = App(
    name="roll_dice_agent",
    root_agent=root_agent,
    #session_service=session_service
)
