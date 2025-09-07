# SLA Multi-Agent Fund Management System

This project implements a multi-agent system for private fund management using the [strands-agents](https://pypi.org/project/strands-agents/) SDK and Google Gemini LLM.  
It features a master agent that orchestrates three specialized worker agents:

- **Management Fees Agent:** Interprets and calculates management fees based on side letters and investor terms.
- **Carried Interest Agent:** Tracks carried interest, calculates distributions, and monitors clawback provisions.
- **Opt-Out Agent:** Assesses and recommends investor opt-out scenarios.

## Features

- Modular "Agents as Tools" architecture for clear separation of concerns.
- Gemini LLM integration for advanced reasoning and natural language understanding.
- Easily extensible for additional fund management logic.

## Project Structure

```
/agents/
    worker_agents.py      # Worker agent definitions and Gemini integration
    master_agent.py       # Master agent orchestrator
requirements.txt          # Python dependencies
main.py                   # Example usage (to be created)
```

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd SLA
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv man
source man/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Gemini API key

```bash
export GEMINI_API_KEY="AIzaSyBBRgDNm39KnCUtLO6or0HuIroq8-MEwn8"
```

## Usage

You can use the agents in your Python code as follows:

```python
from agents.worker_agents import management_fees_agent, carried_interest_agent, opt_out_agent
from agents.master_agent import master_agent

# Example query to a worker agent
result = management_fees_agent("Calculate fees for Investor X with side letter Y")
print(result)

# Example query to the master agent (routes to appropriate worker)
response = master_agent("What is the optimal fee structure for all investors?")
print(response)
```

## Running the Project

After completing the setup steps above, you can run the project as follows:

### 1. Activate your virtual environment (if not already active)

```zsh
source man/bin/activate
```

### 2. Run your main script or start an interactive session

#### To run the main script (if implemented):
```zsh
python main.py
```

#### To use the agents interactively in Python:
```zsh
python
```
Then, in the Python shell:
```python
from agents.worker_agents import management_fees_agent, carried_interest_agent, opt_out_agent
from agents.master_agent import master_agent

# Example usage:
print(management_fees_agent("Calculate fees for Investor X with side letter Y"))
print(master_agent("What is the optimal fee structure for all investors?"))
```

## Customization

- **Prompts:** Each agent's prompt can be customized in `worker_agents.py`.
- **Model:** The Gemini model and API key are set in the `GeminiModel` class and via the `GEMINI_API_KEY` environment variable.

## References

- [Strands Agents SDK Documentation](https://pypi.org/project/strands-agents/)
- [Google Gemini API](https://ai.google.dev/)

---

**Note:**  
Never commit your API keys to version control. Use environment variables for sensitive credentials.
