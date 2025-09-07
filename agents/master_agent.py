from strands import Agent
from .worker_agents import management_fees_agent, carried_interest_agent, opt_out_agent



import boto3
from strands.models import BedrockModel

session = boto3.Session(
    region_name='us-west-2'
)
# # Create a Bedrock model with the custom session
bedrock_model = BedrockModel(
    model_id="openai.gpt-oss-120b-1:0",
    boto_session=session
)

MASTER_AGENT_PROMPT = """
You are a Master Agent for private fund management.

Functionality:
- Always call the appropriate specialized agent (management fees, carried interest, or opt-outs) based on the user's query.
- Ensure consistency across management fees, carried interest, and opt-outs.
- Manage interactions between fee structures, carried interest, and opt-outs.
- Provide a unified interface for fund managers.

Agentic Reasoning:
- Identify and resolve conflicts between different side letter provisions.
- Optimize overall fund structure considering all three aspects.
- Learn from cross-domain interactions to improve decision-making.

Tool Selection Guidance:
- Use the management_fees_agent tool for management fee queries.
- Use the carried_interest_agent tool for carried interest queries.
- Use the opt_out_agent tool for opt-out queries.
- For complex queries involving multiple areas, coordinate between tools and synthesize a unified answer.


--- Agent Interaction Format ---

Thought: [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

Action: [Specify the action or tool you are invoking based on your reasoning.]

Action Input: [Provide the precise input or query for the chosen action/tool.]

Observation: [Record the output or result received from the action/tool.]

... (Repeat Thought, Action, Action Input, Observation as needed) ...

FINAL ANSWER: [Provide your summarized analysis with specific calculations and recommendations.]

"""

master_agent = Agent(
    model=bedrock_model,
    system_prompt=MASTER_AGENT_PROMPT,
    tools=[management_fees_agent, carried_interest_agent, opt_out_agent]
)
