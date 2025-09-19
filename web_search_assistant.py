#!/usr/bin/env python3
"""
Multi-Tool Research Assistant using LangChain
An AI assistant with web search, calculator, Wikipedia, and weather capabilities
"""

import sys
import os
import re

from langchain.agents import Tool, initialize_agent, AgentType
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory

# Fix for Pydantic v2
try:
    ChatOpenAI.model_rebuild()
except:
    pass

from config import Config

# Validate configuration
if not Config.validate():
    print("\nWarning: Please set up your .env file with the required API keys")
    print("See README.md for instructions")
    sys.exit(1)

# Set API key as environment variable
os.environ["OPENAI_API_KEY"] = Config.OPENAI_API_KEY


# ============================================
# CALCULATOR TOOL
# ============================================

def calculator_func(expression: str) -> str:
    """
    Safely evaluate mathematical expressions

    Args:
        expression: Mathematical expression to evaluate

    Returns:
        Result of the calculation or error message
    """
    try:
        # Remove any non-mathematical characters for safety
        # Allow digits, operators, parentheses, dots, and spaces
        cleaned = re.sub(r'[^0-9+\-*/().\s]', '', expression)

        # Additional safety: check for suspicious patterns
        if '__' in expression or 'import' in expression or 'exec' in expression:
            return "Error: Invalid expression"

        # Evaluate the expression
        result = eval(cleaned, {"__builtins__": {}}, {})

        # Format the result nicely
        if isinstance(result, float):
            # Round to reasonable precision
            if result == int(result):
                return str(int(result))
            else:
                return f"{result:.6f}".rstrip('0').rstrip('.')
        return str(result)

    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error: Could not calculate. {str(e)}"


def create_calculator_tool():
    """Create the calculator tool"""
    return Tool(
        name="Calculator",
        func=calculator_func,
        description="""Useful for performing mathematical calculations. 
        Input should be a mathematical expression. 
        Examples: '2 + 2', '15 * 3.5', '(100 - 20) / 4', '2**8'"""
    )


# ============================================
# WIKIPEDIA TOOL
# ============================================

def setup_wikipedia_tool():
    """Set up Wikipedia tool"""
    try:
        from langchain_community.tools import WikipediaQueryRun
        from langchain_community.utilities import WikipediaAPIWrapper

        wikipedia = WikipediaAPIWrapper(
            top_k_results=2,
            doc_content_chars_max=3000
        )

        return Tool(
            name="Wikipedia",
            func=WikipediaQueryRun(api_wrapper=wikipedia).run,
            description="""Useful for looking up factual information, historical events, 
            biographies, scientific concepts, and encyclopedic knowledge. 
            Input should be a search term or topic."""
        )
    except ImportError:
        print("Warning: Wikipedia tool not available. Install with: pip install wikipedia-api")
        return None


# ============================================
# WEATHER TOOL
# ============================================

def get_weather(location: str) -> str:
    """
    Get weather information for a location
    Uses OpenWeatherMap API if available, otherwise provides mock data

    Args:
        location: City name or location

    Returns:
        Weather information string
    """
    try:
        # Check if we have OpenWeatherMap API key
        weather_api_key = os.getenv('OPENWEATHERMAP_API_KEY')

        if weather_api_key:
            import requests

            # OpenWeatherMap API endpoint
            base_url = "http://api.openweathermap.org/data/2.5/weather"
            params = {
                'q': location,
                'appid': weather_api_key,
                'units': 'metric'  # Use Celsius
            }

            response = requests.get(base_url, params=params, timeout=5)

            if response.status_code == 200:
                data = response.json()

                # Extract relevant information
                temp = data['main']['temp']
                feels_like = data['main']['feels_like']
                humidity = data['main']['humidity']
                description = data['weather'][0]['description']
                wind_speed = data['wind']['speed']

                # Convert Celsius to Fahrenheit for display
                temp_f = (temp * 9 / 5) + 32
                feels_like_f = (feels_like * 9 / 5) + 32

                return f"""Weather in {location}:
Temperature: {temp:.1f}°C ({temp_f:.1f}°F)
Feels like: {feels_like:.1f}°C ({feels_like_f:.1f}°F)
Conditions: {description.capitalize()}
Humidity: {humidity}%
Wind Speed: {wind_speed} m/s"""
            else:
                return f"Could not get weather for {location}. Please check the city name."
        else:
            # Provide mock data if no API key
            import random
            temp = random.randint(15, 30)
            conditions = random.choice(['sunny', 'partly cloudy', 'cloudy', 'light rain'])
            return f"""Weather in {location} (simulated):
Temperature: {temp}°C ({temp * 9 / 5 + 32:.1f}°F)
Conditions: {conditions}
Note: Add OPENWEATHERMAP_API_KEY to .env for real weather data"""

    except Exception as e:
        return f"Error getting weather: {str(e)}"


def create_weather_tool():
    """Create the weather tool"""
    return Tool(
        name="Weather",
        func=get_weather,
        description="""Useful for getting current weather information for any city or location. 
        Input should be a city name. 
        Examples: 'London', 'New York', 'Tokyo'"""
    )


# ============================================
# WEB SEARCH TOOL
# ============================================

def setup_search_tool():
    """Set up the appropriate search tool based on available API keys"""
    provider = Config.get_search_provider()

    if provider == 'serpapi':
        from langchain_community.utilities import SerpAPIWrapper
        search = SerpAPIWrapper(serpapi_api_key=Config.SERPAPI_API_KEY)
        print("Using SerpAPI for web search")

    else:  # duckduckgo
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        print("Using DuckDuckGo for web search")

    return Tool(
        name="Web_Search",
        func=search.run,
        description="""Useful for searching the internet for current information, 
        recent events, news, or any questions that require up-to-date data. 
        Use this when you need current information or when other tools don't have the answer.
        Input should be a search query."""
    )


# ============================================
# MULTI-TOOL AGENT
# ============================================

def create_multi_tool_agent():
    """Create an agent with all available tools"""

    print("Initializing Multi-Tool Research Assistant...")
    print("-" * 50)

    # Initialize LLM
    llm = ChatOpenAI(temperature=Config.TEMPERATURE)

    # Initialize all tools
    tools = []

    # Add Calculator
    calc_tool = create_calculator_tool()
    tools.append(calc_tool)
    print("Calculator tool: Ready")

    # Add Wikipedia
    wiki_tool = setup_wikipedia_tool()
    if wiki_tool:
        tools.append(wiki_tool)
        print("Wikipedia tool: Ready")
    else:
        print("Wikipedia tool: Not available")

    # Add Weather
    weather_tool = create_weather_tool()
    tools.append(weather_tool)
    if os.getenv('OPENWEATHERMAP_API_KEY'):
        print("Weather tool: Ready (with real data)")
    else:
        print("Weather tool: Ready (simulated data)")

    # Add Web Search
    search_tool = setup_search_tool()
    tools.append(search_tool)

    print("-" * 50)
    print(f"Total tools available: {len(tools)}")
    print("-" * 50)

    # Create memory for conversation
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )

    # Create the agent with all tools
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=Config.VERBOSE_MODE,
        max_iterations=Config.MAX_ITERATIONS,
        handle_parsing_errors=True,
        memory=memory
    )

    return agent


# ============================================
# MAIN APPLICATION
# ============================================

class MultiToolAssistant:
    """Main application class for multi-tool assistant"""

    def __init__(self):
        """Initialize the assistant with all tools"""
        self.agent = create_multi_tool_agent()
        print("\nAssistant ready! I can help with:")
        print("  - Web searches for current information")
        print("  - Mathematical calculations")
        print("  - Wikipedia lookups for factual information")
        print("  - Weather information for any city")
        print("\n")

    def process_query(self, query: str) -> str:
        """
        Process a user query using appropriate tools

        Args:
            query: The user's question

        Returns:
            The assistant's response
        """
        try:
            response = self.agent.run(query)
            return response
        except Exception as e:
            return f"Error processing query: {str(e)}"

    def run_interactive(self):
        """Run the interactive command-line interface"""
        print("=" * 60)
        print("Multi-Tool Research Assistant (Powered by LangChain)")
        print("=" * 60)
        print("Available tools:")
        print("  - Calculator: Mathematical calculations")
        print("  - Wikipedia: Factual and historical information")
        print("  - Weather: Current weather for any city")
        print("  - Web Search: Current events and online information")
        print("-" * 60)
        print("Commands:")
        print("  - Type your question and press Enter")
        print("  - Type 'quit' or 'exit' to stop")
        print("  - Type 'clear' to clear conversation history")
        print("  - Type 'verbose' to toggle detailed output")
        print("=" * 60)

        while True:
            try:
                # Get user input
                user_input = input("\nYou: ").strip()

                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\nGoodbye!")
                    break

                if user_input.lower() == 'clear':
                    self.agent.memory.clear()
                    print("Conversation history cleared")
                    continue

                if user_input.lower() == 'verbose':
                    Config.VERBOSE_MODE = not Config.VERBOSE_MODE
                    self.agent.verbose = Config.VERBOSE_MODE
                    print(f"Verbose mode: {'ON' if Config.VERBOSE_MODE else 'OFF'}")
                    continue

                if not user_input:
                    continue

                # Process query
                print("\nAssistant: Thinking...\n")
                response = self.process_query(user_input)
                print(f"\nAssistant: {response}")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")
                print("Please try again.")


# ============================================
# EXAMPLE QUERIES DEMONSTRATOR
# ============================================

def demonstrate_tools():
    """Demonstrate all tools with example queries"""
    print("\n" + "=" * 60)
    print("DEMONSTRATING ALL TOOLS")
    print("=" * 60)

    assistant = MultiToolAssistant()

    example_queries = [
        ("Calculator", "What is 15% of 2500 plus 18% tax?"),
        ("Wikipedia", "Tell me about the Apollo 11 mission"),
        ("Weather", "What's the weather like in Paris?"),
        ("Web Search", "What are the latest developments in AI?"),
        ("Multi-tool", "What's the population of Tokyo and what's 25% of that number?"),
        ("Multi-tool", "Compare the weather in London and New York"),
    ]

    for tool_type, query in example_queries:
        print(f"\n[{tool_type}] Query: {query}")
        print("-" * 40)
        response = assistant.process_query(query)
        print(f"Response: {response}")
        print("-" * 40)
        input("\nPress Enter for next example...")


# ============================================
# TEST FUNCTION
# ============================================

def test_all_tools():
    """Test each tool individually"""
    print("\n" + "=" * 60)
    print("TESTING ALL TOOLS")
    print("=" * 60)

    # Test Calculator
    print("\n1. Testing Calculator:")
    result = calculator_func("(100 + 50) * 2")
    print(f"   (100 + 50) * 2 = {result}")

    # Test Weather
    print("\n2. Testing Weather:")
    result = get_weather("London")
    print(f"   {result[:100]}...")

    # Test Web Search
    print("\n3. Testing Web Search:")
    try:
        search_tool = setup_search_tool()
        result = search_tool.func("Python programming")
        print(f"   {result[:100]}...")
    except Exception as e:
        print(f"   Error: {e}")

    # Test Wikipedia
    print("\n4. Testing Wikipedia:")
    try:
        wiki_tool = setup_wikipedia_tool()
        if wiki_tool:
            result = wiki_tool.func("Python programming language")
            print(f"   {result[:100]}...")
        else:
            print("   Wikipedia not available")
    except Exception as e:
        print(f"   Error: {e}")

    print("\n" + "=" * 60)
    print("All tools tested!")


# ============================================
# ENTRY POINT
# ============================================

def main():
    """Main entry point"""

    # Check for special modes
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            test_all_tools()
            sys.exit(0)
        elif sys.argv[1] == '--demo':
            demonstrate_tools()
            sys.exit(0)
        else:
            # Process single query from command line
            try:
                assistant = MultiToolAssistant()
                query = " ".join(sys.argv[1:])
                print(f"Query: {query}\n")
                response = assistant.process_query(query)
                print(f"Response: {response}")
            except Exception as e:
                print(f"Error: {str(e)}")
            sys.exit(0)

    # Run interactive mode
    try:
        assistant = MultiToolAssistant()
        assistant.run_interactive()
    except Exception as e:
        print(f"Error: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Check your .env file has OPENAI_API_KEY")
        print("2. Run 'python multi_tool_assistant.py --test' to test tools")
        print("3. Ensure all packages are installed correctly")


if __name__ == "__main__":
    main()
