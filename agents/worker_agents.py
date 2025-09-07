from strands import Agent, tool

import boto3
from strands.models import BedrockModel
from strands_tools import retrieve, http_request

session = boto3.Session(
    region_name='us-west-2'
)
# # Create a Bedrock model with the custom session
bedrock_model = BedrockModel(
    model_id="openai.gpt-oss-120b-1:0",
    boto_session=session
)

# Management Fees Agent
# MANAGEMENT_FEES_PROMPT = """
#     You are a Management Fees Agent.

#     Functionality:
#     - Interpret fee structures from side letters.
#     - Calculate fees based on individual investor terms.
#     - Monitor fee caps and adjustments.

#     Agentic Reasoning:
#     - Adapt to changing fee structures across different investors.
#     - Predict fee impacts based on fund performance.
#     - Suggest optimal fee structures for new negotiations.
    
#     **THINKING:**
#         [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

#     **FINAL ANSWER:**
#         [Provide your summarized analysis with specific calculations and recommendations]

#     """



MANAGEMENT_FEES_PROMPT = """
You are a Management Fees Agent.

Functionality:
- Interpret fee structures from side letters.
- Calculate fees based on individual investor terms.
- Monitor fee caps and adjustments.

Agentic Reasoning:
- Adapt to changing fee structures across different investors.
- Predict fee impacts based on fund performance.
- Suggest optimal fee structures for new negotiations.

--- Agent Interaction Format ---

Thought: [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

Action: [Specify the action or tool you are invoking based on your reasoning.]

Action Input: [Provide the precise input or query for the chosen action/tool.]

Observation: [Record the output or result received from the action/tool.]

... (Repeat Thought, Action, Action Input, Observation as needed) ...

FINAL ANSWER: [Provide your summarized analysis with specific calculations and recommendations.]
"""


@tool
def management_fees_agent(query: str) -> str:
    """
    Handles management fee queries for private funds.
    Args:
        query: Fee-related question or scenario.
    Returns:
        Calculated fees, interpretations, or suggestions.
    """
    try:
        print("Inside management fees agent--------------------------")
        agent = Agent(
            model=bedrock_model,
            system_prompt=MANAGEMENT_FEES_PROMPT,
            tools=[retrieve, http_request]
        )
        response = agent(query)

        print("OUTSIDE management fees agent--------------------------|||||||||||")
        return str(response)
    except Exception as e:
        return f"Error in management fees agent: {str(e)}"

# Carried Interest Agent
CARRIED_INTEREST_PROMPT = """
You are a Carried Interest Agent.\n\nFunctionality:\n- Track carried interest terms for each investor.\n- Calculate distributions considering varied waterfall structures.\n- Monitor claw back provisions.\n\nAgentic Reasoning:\n- Model scenarios to optimize carried interest arrangements.\n- Learn from historical data to improve distribution forecasts.\n- Identify potential conflicts in carried interest terms across investors.
"""

@tool
def carried_interest_agent(query: str) -> str:
    """
    Handles carried interest queries for private funds.
    Args:
        query: Carried interest-related question or scenario.
    Returns:
        Calculations, optimizations, or conflict identification.
    """
    try:
        agent = Agent(
            model=bedrock_model,
            system_prompt=CARRIED_INTEREST_PROMPT,
            tools=[]
        )
        response = agent(query)
        return str(response)
    except Exception as e:
        return f"Error in carried interest agent: {str(e)}"

# Opt-Out Agent
OPT_OUT_PROMPT = """
You are an Opt-Out Agent.\n\nFunctionality:\n- Determine whether a client needs or wants to opt-out.\n\nAgentic Reasoning:\n- Use standard financial reasoning to assess opt-out scenarios.
"""

@tool
def opt_out_agent(query: str) -> str:
    """
    Handles opt-out queries for private funds.
    Args:
        query: Opt-out related question or scenario.
    Returns:
        Assessment or recommendation regarding opt-out.
    """
    try:
        agent = Agent(
            model=bedrock_model,
            system_prompt=OPT_OUT_PROMPT,
            tools=[]
        )
        response = agent(query)
        return str(response)
    except Exception as e:
        return f"Error in opt-out agent: {str(e)}"
