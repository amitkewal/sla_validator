from agents.master_agent import master_agent

if __name__ == "__main__":
    print("Welcome to the Fund Management Master Agent Console!")
    print("Type your query (or 'exit' to quit):")
    while True:
        user_query = input("\nQuery: ")
        if user_query.strip().lower() == 'exit':
            print("Goodbye!")
            break
        response = master_agent(user_query)
        print(f"\nResponse:\n{response}")


# I want info for management fee processing steps

# calculate standard management fee for year 2025 in 10 words