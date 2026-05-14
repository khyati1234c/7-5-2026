import requests
from config import HF_API_KEY
from colorama import Fore, Style, init

init(autoreset=True)

DEFAULT_MODEL = "Falconsai/text_summarization"

def build_api_url(model_name):
    return f"https://api-inference.huggingface.co/models/{model_name}"

def query(payload, model_name=DEFAULT_MODEL):
    api_url = build_api_url(model_name)
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}

    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=30)

        # Check for HTTP errors first
        if response.status_code != 200:
            error_msg = f"HTTP {response.status_code}: "
            try:
                error_data = response.json()
                if "error" in error_data:
                    error_msg += error_data["error"]
                else:
                    error_msg += str(error_data)
            except:
                error_msg += response.text[:200]  # first 200 chars
            raise RuntimeError(error_msg)

        # Now safe to parse JSON
        return response.json()

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Network/request error: {e}")
    except ValueError as e:
        raise RuntimeError(f"Invalid JSON response: {e}")

def summarize_text(text, min_length, max_length, model_name=DEFAULT_MODEL):
    payload = {
        "inputs": text,
        "parameters": {"min_length": min_length, "max_length": max_length}
    }
    print(Fore.BLUE + Style.BRIGHT + f"\n🤖 Performing AI summarization using model: {model_name}")

    try:
        result = query(payload, model_name=model_name)
    except RuntimeError as e:
        print(Fore.RED + f"❌ API error: {e}")
        return None

    # Handle different response formats
    if isinstance(result, list) and result and "summary_text" in result[0]:
        return result[0]["summary_text"]
    elif isinstance(result, dict) and "summary_text" in result:
        return result["summary_text"]
    elif isinstance(result, dict) and "error" in result:
        print(Fore.RED + f"❌ Model error: {result['error']}")
        return None
    else:
        print(Fore.RED + "❌ Unexpected response format:", result)
        return None

if __name__ == "__main__":
    print(Fore.YELLOW + Style.BRIGHT + "👋 Hi there! What's your name?")
    user_name = input("Your name: ").strip()
    if not user_name:
        user_name = "User"
    print(Fore.GREEN + f"Welcome, {user_name}! Let's give your text some AI magic ✨.")

    print(Fore.YELLOW + Style.BRIGHT + "\nPlease enter the text you want to summarize:")
    user_text = input("> ").strip()

    if not user_text:
        print(Fore.RED + "❌ No text provided. Exiting.")
    else:
        print(Fore.YELLOW + "\nEnter the model name you want to use (e.g., facebook/bart-large-cnn):")
        model_choice = input("Model name (leave blank for default): ").strip()
        if not model_choice:
            model_choice = DEFAULT_MODEL

        print(Fore.YELLOW + "\nChoose your summarization style:")
        print("1. Standard Summary (Quick & concise)")
        print("2. Enhanced Summary (More detailed and refined)")
        style_choice = input("Enter 1 or 2: ").strip()

        if style_choice == "2":
            min_length = 80
            max_length = 200
            print(Fore.BLUE + "Enhancing summarization process... 🤖")
        else:
            min_length = 50
            max_length = 150
            print(Fore.BLUE + "Using standard summarization settings... 📝")

        summary = summarize_text(user_text, min_length, max_length, model_name=model_choice)

        if summary:
            print(Fore.GREEN + Style.BRIGHT + f"\n✨ AI Summarizer Output for {user_name}:")
            print(Fore.GREEN + summary)
        else:
            print(Fore.RED + "❌ Failed to generate summary. Check your API key and model name.")