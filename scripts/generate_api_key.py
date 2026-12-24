import secrets

if __name__ == "__main__":
    key = f"prg_{secrets.token_urlsafe(32)}"
    print(f"Generated PageRAG API Key (save this in your .env file):\n")
    print(f"PageRAG_API_KEY={key}\n")
    