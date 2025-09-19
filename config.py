"""
Configuration management for the Multi-Tool Research Assistant
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path('.') / '.env'
load_dotenv(dotenv_path=env_path)


class Config:
    """Application configuration"""

    # OpenAI Settings
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')

    # Search API Keys (use the one that's available)
    SERPAPI_API_KEY = os.getenv('SERPAPI_API_KEY')
    BRAVE_API_KEY = os.getenv('BRAVE_API_KEY')
    GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
    GOOGLE_CSE_ID = os.getenv('GOOGLE_CSE_ID')

    # Weather API
    OPENWEATHERMAP_API_KEY = os.getenv('OPENWEATHERMAP_API_KEY')

    # Agent Configuration
    TEMPERATURE = float(os.getenv('TEMPERATURE', '0.7'))
    MAX_ITERATIONS = int(os.getenv('MAX_ITERATIONS', '5'))
    VERBOSE_MODE = os.getenv('VERBOSE_MODE', 'true').lower() == 'true'

    # Search Provider Priority
    @classmethod
    def get_search_provider(cls):
        """Determine which search provider to use based on available keys"""
        if cls.SERPAPI_API_KEY:
            return 'serpapi'
        elif cls.BRAVE_API_KEY:
            return 'brave'
        elif cls.GOOGLE_API_KEY and cls.GOOGLE_CSE_ID:
            return 'google'
        else:
            return 'duckduckgo'  # Free fallback

    @classmethod
    def validate(cls):
        """Validate required configuration"""
        errors = []
        warnings = []

        if not cls.OPENAI_API_KEY:
            errors.append("OPENAI_API_KEY is missing")

        search_provider = cls.get_search_provider()
        if search_provider == 'duckduckgo':
            warnings.append("No search API key found. Using DuckDuckGo (free but limited)")

        if not cls.OPENWEATHERMAP_API_KEY:
            warnings.append("No weather API key found. Weather data will be simulated")

        if errors:
            print("Configuration errors:")
            for error in errors:
                print(f"  ERROR: {error}")
            return False

        if warnings:
            print("Configuration warnings:")
            for warning in warnings:
                print(f"  WARNING: {warning}")

        print(f"Configuration valid. Using {search_provider} for search.")
        return True