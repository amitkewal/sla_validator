import boto3
import json
import logging
import uuid
import time
from datetime import datetime
from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# --- Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
BEDROCK_MODEL_ID = "openai.gpt-oss-120b-1:0"

# --- Workflow Enums ---
class WorkflowStep(Enum):
    MANAGEMENT_FEES = "management_fees"
    CARRIED_INTEREST = "carried_interest"
    COMPLETED = "completed"

class AgentType(Enum):
    COORDINATION = "coordination"
    MANAGEMENT_FEES = "management_fees"
    CARRIED_INTEREST = "carried_interest"
    XYZ = "xyz"

# --- Data Models ---
@dataclass
class Memory:
    """Represents a memory item in the agent's memory system"""
    timestamp: str
    type: str  # 'user_input', 'thought', 'action', 'observation', 'conclusion', 'agent_communication'
    content: str
    agent_type: AgentType = AgentType.COORDINATION
    metadata: Dict[str, Any] = None

@dataclass
class WorkflowSession:
    """Represents a financial workflow session"""
    session_id: str
    created_at: str
    last_active: str
    current_step: WorkflowStep
    side_letter: str
    memories: List[Memory]
    workflow_state: Dict[str, Any]
    approvals: Dict[str, bool]  # Track approvals for each step

class FinancialRequest(BaseModel):
    session_id: Optional[str] = None
    side_letter: str = "Fund_A_SideLetter_001"  # Default side letter
    custom_criteria: Optional[str] = ""
    action: str = "start_process"  # start_process, approve_step, reject_step, add_criteria, chat_message
    current_step: Optional[str] = None
    additional_instructions: Optional[str] = ""
    message: Optional[str] = ""  # For chat messages

class AgentRequest(BaseModel):
    fund_name: str
    sla_name: str
    additional_prompt: Optional[str] = ""

# --- Global Session Storage ---
WORKFLOW_SESSIONS: Dict[str, WorkflowSession] = {}

# --- Side Letter Data (Hardcoded for now) ---
# SIDE_LETTERS = {
#     "Fund_A_SideLetter_001": {
#         "fund_name": "Growth Equity Fund A",
#         "management_fee": "2% annually on committed capital for first 5 years, then 1.5%",
#         "carried_interest": "20% after 8% preferred return",
#         "fund_size": "$500M",
#         "vintage_year": "2024"
#     },
#     "Fund_B_SideLetter_002": {
#         "fund_name": "Venture Capital Fund B",
#         "management_fee": "2.5% annually on committed capital declining to 2% after year 3",
#         "carried_interest": "25% after 10% preferred return with catch-up provision",
#         "fund_size": "$250M",
#         "vintage_year": "2023"
#     },
#     "Fund_C_SideLetter_003": {
#         "fund_name": "Real Estate Fund C",
#         "management_fee": "1.5% annually on gross asset value",
#         "carried_interest": "15% after 6% preferred return",
#         "fund_size": "$1B",
#         "vintage_year": "2024"
#     }
# }

# --- Specialized Financial Agents ---
class ManagementFeesAgent:
    """Agent specialized in management fee calculations and analysis"""
    
    def __init__(self, bedrock_client):
        self.client = bedrock_client
        self.agent_type = AgentType.MANAGEMENT_FEES
        self.client_runtime = boto3_root.client('bedrock-agent-runtime', region_name="us-east-1")

    
    def analyze_management_fees(self, side_letter_data: Dict, additional_instructions: str = ""):
        """Analyze management fee structure and calculate fees using Claude Sonnet 4"""
                
        system_prompt = """You are a Management Fees Agent, a specialized AI expert in private equity and venture capital management fee structures. Your expertise includes:

                - Fee structure interpretation and analysis
                - Multi-tiered fee calculations
                - Fee cap monitoring and compliance
                - Predictive analytics for fee impact assessment
                - Industry benchmarking and best practices

                Please provide your response in the following format:

                **FINAL ANSWER:**
                [Provide your summarised analysis with specific calculations and recommendations]

            """

        analysis_prompt = f"""Please analyze the management fee structure for the following fund:

                FUND DETAILS:
                - Fund Name: {side_letter_data['fund_name']}
                - Management Fee Structure: {side_letter_data['management_fee']}
                - Fund Size: {side_letter_data['fund_size']}
                - Vintage Year: {side_letter_data['vintage_year']}

                ADDITIONAL INSTRUCTIONS: {additional_instructions}

                Please provide a comprehensive analysis including:

                **ANALYSIS:**
                - Fee structure breakdown and interpretation
                - Calculate annual fees for first 5 years
                - Identify any fee reduction mechanisms

                **CALCULATIONS:**
                - Year-by-year fee calculations
                - Total management fees over fund life
                - Fee as percentage of fund size

                **COMPLIANCE:**
                - Industry standard comparisons
                - Potential compliance issues
                - Recommendations for optimization

                **RECOMMENDATIONS:**
                - Fee structure assessment
                - Suggested improvements if any
                - Risk factors to monitor

                Provide detailed calculations and clear recommendations."""

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2000,
            "temperature": 0.3,
            "system": system_prompt,
            "messages": [{"role": "user", "content": analysis_prompt}]
        }
        
        response = self.client.invoke_model_with_response_stream(
            modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
        )
        
        for event in response["body"]:
            chunk = event.get("chunk")
            if chunk:
                chunk_data = json.loads(chunk["bytes"].decode())
                if chunk_data.get("type") == "content_block_delta":
                    text = chunk_data.get("delta", {}).get("text", "")
                    if text:
                        # Filter out thinking markers for ManagementFeesAgent output
                        if "**THINKING:**" not in text and "**FINAL ANSWER:**" not in text:
                            yield text
                        time.sleep(0.01)

class CarriedInterestAgent:
    """Agent specialized in carried interest calculations and waterfall analysis"""
    
    def __init__(self, bedrock_client):
        self.client = bedrock_client
        self.agent_type = AgentType.CARRIED_INTEREST
    
    def analyze_carried_interest(self, side_letter_data: Dict, additional_instructions: str = ""):
        """Analyze carried interest structure and calculate distributions using Claude Sonnet 4"""
        
        system_prompt = """You are a Carried Interest Agent, a specialized AI expert in private equity and venture capital carried interest structures. Your expertise includes:

            - Waterfall structure processing and modeling
            - Distribution calculation engines
            - Clawback provision monitoring
            - Scenario modeling for different return scenarios
            - Tax implications and optimization

            Please provide your response in the following format:

            **THINKING:**
            [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

            **FINAL ANSWER:**
            [Provide your detailed analysis with specific calculations and recommendations]

            Your thinking should show your reasoning process."""

        analysis_prompt = f"""Please analyze the carried interest structure for the following fund:

            FUND DETAILS:
            - Fund Name: {side_letter_data['fund_name']}
            - Carried Interest Structure: {side_letter_data['carried_interest']}
            - Fund Size: {side_letter_data['fund_size']}
            - Vintage Year: {side_letter_data['vintage_year']}

            ADDITIONAL INSTRUCTIONS: {additional_instructions}

            Please provide a comprehensive analysis including:

            **STRUCTURE ANALYSIS:**
            - Carried interest percentage breakdown
            - Preferred return requirements
            - Catch-up provisions if any
            - Clawback mechanisms

            **SCENARIO MODELING:**
            - Distribution scenarios at different IRR levels (8%, 15%, 25%)
            - Break-even analysis for carried interest
            - Impact of different exit timelines

            **CALCULATIONS:**
            - Example distributions for $100M exit
            - Example distributions for $300M exit
            - Sensitivity analysis for preferred return

            **COMPLIANCE & OPTIMIZATION:**
            - Industry benchmark comparison
            - Tax efficiency considerations
            - Recommended structure improvements

            Provide detailed scenario modeling with specific dollar amounts."""

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2000,
            "temperature": 0.3,
            "system": system_prompt,
            "messages": [{"role": "user", "content": analysis_prompt}]
        }
        
        response = self.client.invoke_model_with_response_stream(
            modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
        )
        
        for event in response["body"]:
            chunk = event.get("chunk")
            if chunk:
                chunk_data = json.loads(chunk["bytes"].decode())
                if chunk_data.get("type") == "content_block_delta":
                    text = chunk_data.get("delta", {}).get("text", "")
                    if text:
                        # Filter out thinking markers for CarriedInterestAgent output
                        if "**THINKING:**" not in text and "**FINAL ANSWER:**" not in text:
                            yield text
                        time.sleep(0.01)

class CoordinationAgent:
    """Master coordination agent that manages the financial workflow"""
    
    def __init__(self, bedrock_client):
        self.client = bedrock_client
        self.management_fees_agent = ManagementFeesAgent(bedrock_client)
        self.carried_interest_agent = CarriedInterestAgent(bedrock_client)
        self.agent_type = AgentType.COORDINATION
    
    def get_or_create_session(self, session_id: Optional[str] = None, side_letter: str = None) -> WorkflowSession:
        """Get existing session or create a new workflow session"""
        if session_id and session_id in WORKFLOW_SESSIONS:
            session = WORKFLOW_SESSIONS[session_id]
            session.last_active = datetime.now().isoformat()
            return session
        
        # Create new session
        new_session_id = session_id or str(uuid.uuid4())
        session = WorkflowSession(
            session_id=new_session_id,
            created_at=datetime.now().isoformat(),
            last_active=datetime.now().isoformat(),
            current_step=WorkflowStep.MANAGEMENT_FEES,
            side_letter=side_letter or "Fund_A_SideLetter_001",
            memories=[],
            workflow_state={},
            approvals={}
        )
        WORKFLOW_SESSIONS[new_session_id] = session
        return session
    
    def add_memory(self, session: WorkflowSession, memory_type: str, content: str, agent_type: AgentType = AgentType.COORDINATION, metadata: Dict = None):
        """Add a memory to the workflow session"""
        memory = Memory(
            timestamp=datetime.now().isoformat(),
            type=memory_type,
            content=content,
            agent_type=agent_type,
            metadata=metadata or {}
        )
        session.memories.append(memory)
    
    def coordinate_workflow_step(self, session: WorkflowSession, additional_instructions: str = ""):
        """Coordinate the current workflow step using real Claude Sonnet 4 analysis"""
        
        side_letter_data = SIDE_LETTERS.get(session.side_letter, SIDE_LETTERS["Fund_A_SideLetter_001"])
        
        if session.current_step == WorkflowStep.MANAGEMENT_FEES:
            # Call Management Fees Agent with real Claude analysis
            self.add_memory(session, "coordination", f"Starting Management Fees Analysis for {session.side_letter}", AgentType.COORDINATION)
            
            # Create a comprehensive prompt for thinking mode
            system_prompt = """You are a Management Fees Agent specialized in private equity and venture capital management fee analysis. 

                Please provide your response in the following format:

                **THINKING:**
                [Show your step-by-step reasoning process here. Your thinking should include:
                1. Understanding the fee structure
                2. Breaking down the calculations
                3. Identifying key implications
                4. Considering compliance and optimization]

                **FINAL ANSWER:**
                [Provide a detailed analysis with specific calculations and recommendations]"""

            analysis_prompt = f"""Please analyze the management fee structure for this fund:

                FUND DETAILS:
                - Fund Name: {side_letter_data['fund_name']}
                - Management Fee Structure: {side_letter_data['management_fee']}
                - Fund Size: {side_letter_data['fund_size']}
                - Vintage Year: {side_letter_data['vintage_year']}

                ADDITIONAL INSTRUCTIONS: {additional_instructions}

                Provide comprehensive analysis including calculations, compliance review, and recommendations."""

            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 2000,
                "temperature": 0.3,
                "system": system_prompt,
                "messages": [{"role": "user", "content": analysis_prompt}]
            }
            
            response = self.client.invoke_model_with_response_stream(
                modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
            )
            
            for event in response["body"]:
                chunk = event.get("chunk")
                if chunk:
                    chunk_data = json.loads(chunk["bytes"].decode())
                    if chunk_data.get("type") == "content_block_delta":
                        text = chunk_data.get("delta", {}).get("text", "")
                        if text:
                            # Filter out thinking markers for the workflow display
                            if "**THINKING:**" not in text and "**FINAL ANSWER:**" not in text:
                                yield text
                            time.sleep(0.01)
            
        elif session.current_step == WorkflowStep.CARRIED_INTEREST:
            # Call Carried Interest Agent with real Claude analysis
            self.add_memory(session, "coordination", f"Starting Carried Interest Analysis for {session.side_letter}", AgentType.COORDINATION)
            
            system_prompt = """You are a Carried Interest Agent specialized in private equity and venture capital carried interest analysis.

                Please provide your response in the following format:

                **THINKING:**
                [Show your step-by-step reasoning process here. Your thinking should include:
                1. Understanding the carried interest structure
                2. Modeling different scenarios
                3. Calculating distributions
                4. Assessing optimization opportunities]

                **FINAL ANSWER:**
                [Provide detailed scenario modeling with specific calculations]"""

            analysis_prompt = f"""Please analyze the carried interest structure for this fund:

                FUND DETAILS:
                - Fund Name: {side_letter_data['fund_name']}
                - Carried Interest Structure: {side_letter_data['carried_interest']}
                - Fund Size: {side_letter_data['fund_size']}
                - Vintage Year: {side_letter_data['vintage_year']}

                ADDITIONAL INSTRUCTIONS: {additional_instructions}

                Provide comprehensive analysis including scenario modeling, distribution calculations, and optimization recommendations."""

            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 2000,
                "temperature": 0.3,
                "system": system_prompt,
                "messages": [{"role": "user", "content": analysis_prompt}]
            }
            
            response = self.client.invoke_model_with_response_stream(
                modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
            )
            
            for event in response["body"]:
                chunk = event.get("chunk")
                if chunk:
                    chunk_data = json.loads(chunk["bytes"].decode())
                    if chunk_data.get("type") == "content_block_delta":
                        text = chunk_data.get("delta", {}).get("text", "")
                        if text:
                            # Filter out thinking markers for the workflow display  
                            if "**THINKING:**" not in text and "**FINAL ANSWER:**" not in text:
                                yield text
                            time.sleep(0.01)
    
    def approve_step(self, session: WorkflowSession) -> Tuple[bool, str]:
        """Approve current step and move to next"""
        current_step = session.current_step
        session.approvals[current_step.value] = True
        
        if current_step == WorkflowStep.MANAGEMENT_FEES:
            session.current_step = WorkflowStep.CARRIED_INTEREST
            self.add_memory(session, "approval", "Management Fees analysis approved, moving to Carried Interest", AgentType.COORDINATION)
            return True, "Approved. Moving to Carried Interest analysis."
        
        elif current_step == WorkflowStep.CARRIED_INTEREST:
            session.current_step = WorkflowStep.COMPLETED
            self.add_memory(session, "approval", "Carried Interest analysis approved, workflow completed", AgentType.COORDINATION)
            return True, "Approved. Workflow completed successfully."
        
        return False, "Workflow already completed."# --- FastAPI App Initialization ---
app = FastAPI(
    title="Financial Workflow Coordination API",
    version="2.0.0",
    description="A coordination system for fund management workflow with specialized financial agents.",
)



app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],  # Explicitly list methods
    allow_headers=["*"],  # Allow all headers
    expose_headers=["*"],  # Expose all headers
    max_age=86400,  # Cache preflight requests for 24 hours
)

def get_bedrock_client():
    """Initializes and returns a Boto3 client for Amazon Bedrock."""
    try:
        # Use default AWS credentials (IAM role, environment variables, etc.)
        client = boto3.client("bedrock-runtime", region_name="us-east-1", verify=False)
        return client
    except Exception as e:
        logger.error(f"Failed to create Boto3 client: {e}")
        raise HTTPException(status_code=500, detail="AWS client initialization failed.")

# --- API Endpoints ---





@app.get("/financial_status")
async def financial_status():
    """Get financial workflow system status"""
    return {
        "status": "active",
        "active_sessions": len(WORKFLOW_SESSIONS),
        "available_agents": ["coordination", "management_fees", "carried_interest"],
        "workflow_steps": ["management_fees", "carried_interest", "completed"]
    }

@app.get("/side_letters")
async def get_side_letters():
    """Get available side letters for processing"""
    return {
        "side_letters": [
            {"id": key, "name": value["fund_name"], "fund_size": value["fund_size"]}
            for key, value in SIDE_LETTERS.items()
        ]
    }

@app.get("/sessions/{session_id}/workflow_state")
async def get_workflow_state(session_id: str):
    """Get current workflow state for a session"""
    if session_id not in WORKFLOW_SESSIONS:
        raise HTTPException(status_code=404, detail="Workflow session not found")
    
    session = WORKFLOW_SESSIONS[session_id]
    return {
        "session_id": session_id,
        "current_step": session.current_step.value,
        "side_letter": session.side_letter,
        "approvals": session.approvals,
        "workflow_state": session.workflow_state,
        "memory_count": len(session.memories)
    }

@app.post("/financial_workflow_stream")
async def financial_workflow_stream(request: FinancialRequest):
    """
    Main endpoint for financial workflow coordination with streaming response.
    
    Actions:
    - start_process: Begin the workflow
    - approve_step: Approve current step and move to next
    - reject_step: Reject step and allow modifications
    - add_criteria: Add additional instructions and reprocess
    """
    try:
        bedrock_client = get_bedrock_client()
        coordinator = CoordinationAgent(bedrock_client)
        
        # Get or create session
        session = coordinator.get_or_create_session(request.session_id, request.side_letter)
        
        def stream_workflow_response():
            try:
                if request.action == "chat_message":
                    # Handle chat message - call Claude Sonnet 4 for real thinking and response
                    coordinator.add_memory(session, "user_message", request.message)
                    
                    # Get side letter data for context
                    side_letter_data = SIDE_LETTERS.get(session.side_letter, SIDE_LETTERS["Fund_A_SideLetter_001"])
                    
                    # Create system prompt for thinking mode (matching main.py format)
                    system_prompt = """You are an expert AI assistant specializing in fund management, private equity, and venture capital. You have access to side letter documents and can provide detailed analysis of management fees, carried interest structures, and investment terms.

                        Please provide your response in the following format:

                        **THINKING:**
                        [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

                        **FINAL ANSWER:**
                        [Provide your final, complete answer here]

                        Structure your thinking to include:
                        1. Understanding the user's question
                        2. Analyzing relevant fund data
                        3. Considering implications and calculations
                        4. Formulating recommendations

                        Then provide a clear, structured response with specific details and calculations when relevant."""

                    # Create the user prompt with context
                    user_prompt = f"""User Question: {request.message}

                        FUND CONTEXT:
                        - Fund Name: {side_letter_data['fund_name']}
                        - Management Fee: {side_letter_data['management_fee']}
                        - Carried Interest: {side_letter_data['carried_interest']}
                        - Fund Size: {side_letter_data['fund_size']}
                        - Vintage Year: {side_letter_data['vintage_year']}

                        Please think through this question step by step and provide a comprehensive response."""

                    # Call Claude Sonnet 4 with streaming
                    body = {
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 3000,
                        "temperature": 0.3,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_prompt}]
                    }
                    
                    yield f"data: {json.dumps({'type': 'thinking_start'})}\n\n"
                    
                    response = bedrock_client.invoke_model_with_response_stream(
                        modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
                    )
                    
                    # Stream the response using the same logic as main.py
                    current_section = "thinking"
                    thinking_content = ""
                    final_answer = ""
                    full_content = ""
                    
                    for event in response["body"]:
                        chunk = event.get("chunk")
                        if chunk:
                            chunk_data = json.loads(chunk["bytes"].decode())
                            if chunk_data.get("type") == "content_block_delta":
                                text = chunk_data.get("delta", {}).get("text", "")
                                if text:
                                    full_content += text
                                    
                                    # Check if we're switching sections using main.py logic
                                    if "**FINAL ANSWER:**" in full_content and current_section == "thinking":
                                        current_section = "final_answer"
                                        # Split content properly
                                        parts = full_content.split("**FINAL ANSWER:**")
                                        thinking_content = parts[0].replace("**THINKING:**", "").strip()
                                        final_answer = parts[1] if len(parts) > 1 else ""
                                        
                                        # Send response start
                                        yield f"data: {json.dumps({'type': 'response_start'})}\n\n"
                                        # Send initial final answer if any
                                        if final_answer:
                                            yield f"data: {json.dumps({'type': 'response', 'content': final_answer})}\n\n"
                                    elif current_section == "thinking":
                                        # Extract current thinking content
                                        thinking_content = full_content.replace("**THINKING:**", "").strip()
                                        # Send thinking update
                                        yield f"data: {json.dumps({'type': 'thinking', 'content': text})}\n\n"
                                    elif current_section == "final_answer":
                                        final_answer += text
                                        # Send final answer update
                                        yield f"data: {json.dumps({'type': 'response', 'content': text})}\n\n"
                                    
                                    # Small delay to make streaming visible
                                    time.sleep(0.02)
                    
                    yield f"data: {json.dumps({'type': 'complete'})}\n\n"
                
                elif request.action == "start_process":
                    # Add user action to memory
                    coordinator.add_memory(session, "user_action", f"Started workflow for {request.side_letter}")
                    
                    # Start the workflow
                    yield f"data: {json.dumps({'type': 'workflow_start', 'step': session.current_step.value, 'side_letter': session.side_letter})}\n\n"
                    
                    # Phase 1: Coordination Agent Planning
                    yield f"data: {json.dumps({'type': 'thinking_start', 'content': f'Coordination Agent analyzing {session.current_step.value} for {session.side_letter}...'})}\n\n"
                    
                    # Stream the specialized agent analysis
                    analysis_generator = coordinator.coordinate_workflow_step(session, request.custom_criteria)
                    
                    for chunk in analysis_generator:
                        if chunk.strip():
                            yield f"data: {json.dumps({'type': 'thinking', 'content': chunk})}\n\n"
                    
                    yield f"data: {json.dumps({'type': 'thinking_end', 'content': f'{session.current_step.value} analysis completed'})}\n\n"
                    yield f"data: {json.dumps({'type': 'step_completed', 'step': session.current_step.value, 'awaiting_approval': True})}\n\n"
                
                elif request.action == "approve_step":
                    # Approve current step
                    success, message = coordinator.approve_step(session)
                    yield f"data: {json.dumps({'type': 'approval', 'success': success, 'message': message, 'next_step': session.current_step.value})}\n\n"
                    
                    # If not completed, start next step
                    if session.current_step != WorkflowStep.COMPLETED:
                        yield f"data: {json.dumps({'type': 'workflow_continue', 'step': session.current_step.value})}\n\n"
                        yield f"data: {json.dumps({'type': 'thinking_start', 'content': f'Starting {session.current_step.value} analysis...'})}\n\n"
                        
                        analysis_generator = coordinator.coordinate_workflow_step(session)
                        
                        for chunk in analysis_generator:
                            if chunk.strip():
                                yield f"data: {json.dumps({'type': 'thinking', 'content': chunk})}\n\n"
                        
                        yield f"data: {json.dumps({'type': 'thinking_end', 'content': f'{session.current_step.value} analysis completed'})}\n\n"
                        yield f"data: {json.dumps({'type': 'step_completed', 'step': session.current_step.value, 'awaiting_approval': True})}\n\n"
                    else:
                        yield f"data: {json.dumps({'type': 'workflow_completed', 'message': 'All workflow steps completed successfully'})}\n\n"
                
                elif request.action == "add_criteria":
                    # Add criteria and reprocess current step
                    coordinator.add_memory(session, "user_instruction", f"Added criteria: {request.additional_instructions}")
                    
                    yield f"data: {json.dumps({'type': 'criteria_added', 'content': 'Reprocessing with additional criteria...'})}\n\n"
                    yield f"data: {json.dumps({'type': 'thinking_start', 'content': f'Reanalyzing {session.current_step.value} with new criteria...'})}\n\n"
                    
                    analysis_generator = coordinator.coordinate_workflow_step(session, request.additional_instructions)
                    
                    for chunk in analysis_generator:
                        if chunk.strip():
                            yield f"data: {json.dumps({'type': 'thinking', 'content': chunk})}\n\n"
                    
                    yield f"data: {json.dumps({'type': 'thinking_end', 'content': f'Updated {session.current_step.value} analysis completed'})}\n\n"
                    yield f"data: {json.dumps({'type': 'step_completed', 'step': session.current_step.value, 'awaiting_approval': True})}\n\n"
                
                # Send session info
                yield f"data: {json.dumps({'type': 'session_info', 'session_id': session.session_id, 'current_step': session.current_step.value, 'approvals': session.approvals})}\n\n"
                
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                
            except Exception as e:
                logger.error(f"Workflow streaming error: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': f'Workflow error: {str(e)}'})}\n\n"
        
        return StreamingResponse(
            stream_workflow_response(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
    
    except Exception as e:
        logger.error(f"Financial workflow failed: {e}")
        raise HTTPException(status_code=500, detail=f"Workflow processing failed: {str(e)}")

# --- S3 File Listing Endpoint ---
@app.get("/s3-files")
async def list_s3_files():
    """Scan entire bucket and dynamically discover fund/SLA combinations"""
    bucket = "ac-hackathon-kb"
    
    try:
        s3 = boto3.client("s3")
        
        # Get all objects in the bucket
        paginator = s3.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=bucket)
        
        # Dictionary to store fund -> set of SLAs
        fund_sla_map = {}
        
        for page in page_iterator:
            for obj in page.get("Contents", []):
                key = obj["Key"]
                
                # Skip if it's just a folder (ends with /)
                if key.endswith("/"):
                    continue
                
                # Split the key to extract fund and SLA
                # Expected format: FUND/SLA/filename
                key_parts = key.split("/")
                if len(key_parts) >= 3:  # At least fund/sla/filename
                    fund_name = key_parts[0]
                    sla_name = key_parts[1]
                    
                    # Initialize fund if not exists
                    if fund_name not in fund_sla_map:
                        fund_sla_map[fund_name] = set()
                    
                    # Add SLA to the fund's set
                    fund_sla_map[fund_name].add(sla_name)
        
        # Convert to the requested format
        result = []
        for fund_name, sla_set in fund_sla_map.items():
            result.append({
                "fund": fund_name,
                "sla": sorted(list(sla_set))  # Convert set to sorted list
            })
        
        # Sort by fund name for consistent output
        result.sort(key=lambda x: x["fund"])
        
        return result
        
    except Exception as e:
        logger.error(f"S3 error: {e}")
        raise HTTPException(status_code=500, detail="Failed to list S3 files.")

@app.get("/s3-files/{fund}/{sla}")
async def list_s3_files_by_fund_sla(fund: str, sla: str):
    """List actual file names from a specific fund/SLA path"""
    bucket = "ac-hackathon-kb"
    prefix = f"{fund}/{sla}/"
    
    try:
        s3 = boto3.client("s3")
        paginator = s3.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=bucket, Prefix=prefix)
        
        files = []
        for page in page_iterator:
            for obj in page.get("Contents", []):
                key = obj["Key"]
                # Exclude directories and get just the filename
                if not key.endswith("/") and key != prefix:
                    filename = key[len(prefix):]
                    files.append({
                        "filename": filename,
                        "full_path": key,
                        "size": obj.get("Size", 0),
                        "last_modified": obj.get("LastModified").isoformat() if obj.get("LastModified") else None
                    })
        
        return {
            "fund": fund,
            "sla": sla,
            "files": files,
            "total_files": len(files)
        }
        
    except Exception as e:
        logger.error(f"S3 error for {fund}/{sla}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list files for {fund}/{sla}.")

@app.post("/management_fees_analysis")
async def management_fees_analysis(request: AgentRequest):
    """

    fund_name: str
    sla_name: str
    additional_prompt: Optional[str] = ""

    Direct endpoint for Management Fees Agent with streaming response.
    Accepts fund details and optional additional prompt.
    """
    try:
        bedrock_client = get_bedrock_client()
        client_runtime = boto3.client("bedrock-agent-runtime", region_name="us-east-1", verify=False)
        def stream_management_fees_response():
            try:
                chat_history = ""
                user_message = f"Please analyze the management fee structure for the given fund."

                formatted_citations = {}
                if request.additional_prompt is None:
                    request.additional_prompt = ""
                
                sla_retrieval_config = {
                        'vectorSearchConfiguration': {
                            'numberOfResults': 15,
                            'overrideSearchType': 'SEMANTIC',
                        }
                    }
                
                sla_retrieval_config['vectorSearchConfiguration']['filter'] = {                        
                        'equals': {
                            'key': 'sla_name',
                            'value': request.sla_name
                        }
                    }

                sla_retrieval_response = client_runtime.retrieve(
                            retrievalQuery = {'text': user_message},
                            knowledgeBaseId = "S7RVIEXQ1W",
                            retrievalConfiguration=sla_retrieval_config

                        )
                 
                 
                
                lpa_retrieval_config = {
                        'vectorSearchConfiguration': {
                            'numberOfResults': 15,
                            'overrideSearchType': 'SEMANTIC',
                        }
                    }
                lpa_retrieval_config['vectorSearchConfiguration']['filter'] = {                        
                        'equals': {
                            'key': 'sla_name',
                            'value': request.fund_name
                        }
                    }

                lpa_retrieval_response = client_runtime.retrieve(
                            retrievalQuery = {'text': user_message},
                            knowledgeBaseId = "S7RVIEXQ1W",
                            retrievalConfiguration=lpa_retrieval_config

                        )

                # Extract retrieval results and check relevance scores
                sla_retrieval_results = sla_retrieval_response.get('retrievalResults', [])
                lpa_retrieval_results = lpa_retrieval_response.get('retrievalResults', [])

                retrieval_results = sla_retrieval_results + lpa_retrieval_results
                # print(f"Retrieval response: {retrieval_results}")
                chunks = []
                high_relevance_results = []
                for idx, item in enumerate(retrieval_results, 1):
                    text = item['content']['text']
                    relevance_score = item.get('score', 0.0) # Get relevance score
                    # metadata = item.get('metadata', {})
                #     location = item.get('location', {})

                    print(f"Processing retrieval result------- {idx}:{item}:(score: {relevance_score})")

                #     # Determine URL based on location type
                #     url = ""
                #     if location.get('type') == 'WEB':
                #         url = location.get('webLocation', {}).get('url', '')
                #     elif location.get('type') == 'S3':
                #         # For S3, we can use the metadata URL if available, otherwise use S3 URI
                #         url = metadata.get('sla_name', '') or location.get('s3Location', {}).get('uri', '')
                #     else:
                #         # Fallback to metadata URL
                #         url = metadata.get('sla_name', '')

                #     # Store citation info
                #     formatted_citations[str(idx)] = {
                #         "url": url,
                #         "file_name": metadata.get('file_name', ''),
                #         "relevance_score": relevance_score
                #     }

                    # Only include high relevance results in context
                    if relevance_score >= 0.5:  # Threshold can be adjusted
                        chunks.append(f"{text} [{idx}]")
                        high_relevance_results.append(item)
                
                context = "\n\n".join(chunks)

                # Create system prompt for Management Fees Agent
                system_prompt = """You are a Management Fees Agent, a specialized AI expert in private equity and venture capital management fee structures. Your expertise includes:

                    - Fee structure interpretation and analysis from side letters
                    - Multi-tiered fee calculations
                    - Calculates fees based on individual investor terms
                    - Monitors fee caps and adjustments

                    Please provide your response in the following format:

                    **THINKING:**
                    - Adapts to changing fee structures across different investors
                    - Predicts fee impacts based on fund performance
                    - Suggests optimal fee structures for new negotiations

                    [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

                    **FINAL ANSWER:**
                    [Provide your summarized analysis with specific calculations and recommendations]"""

                # Create analysis prompt
                analysis_prompt = f"""Please analyze the management fee structure for the following fund:

                    FUND DETAILS:
                    - Fund Name: {request.fund_name}
                    - Management Fee Structure: {request.sla_name}

                    ADDITIONAL INSTRUCTIONS: {request.additional_prompt}

                    Previous conversation:
                    {chat_history}

                    Context:
                    {context}


                    Please provide a comprehensive analysis including:

                    # **ANALYSIS:**
                    # - Fee structure breakdown and interpretation from side letters
                    # - Calculates fees based on individual investor terms
                    # - Monitors fee caps and adjustments

                    # **CALCULATIONS:**
                    # - Year-by-year fee calculations
                    # - Total management fees over fund life
                    # - Fee as percentage of fund size

                    # **COMPLIANCE:**
                    # - Industry standard comparisons
                    # - Potential compliance issues
                    # - Recommendations for optimization

                    # **RECOMMENDATIONS:**
                    # - Fee structure assessment
                    # - Suggested improvements if any
                    # - Risk factors to monitor

                    Provide detailed calculations and clear recommendations."""

                # Call Claude Sonnet 4 with streaming
                body = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 3000,
                    "temperature": 0.3,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": analysis_prompt}]
                }
                
                yield f"data: {json.dumps({'type': 'thinking_start'})}\n\n"
                
                response = bedrock_client.invoke_model_with_response_stream(
                    modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
                )


                print("-----------response-----------")
                print(response)
                print("--------------------------------")

                # Stream the response with thinking and final answer separation
                current_section = "thinking"
                thinking_content = ""
                final_answer = ""
                full_content = ""
                
                for event in response["body"]:
                    chunk = event.get("chunk")
                    if chunk:
                        chunk_data = json.loads(chunk["bytes"].decode())
                        if chunk_data.get("type") == "content_block_delta":
                            text = chunk_data.get("delta", {}).get("text", "")
                            if text:
                                full_content += text
                                
                                # Check if we're switching sections
                                if "**FINAL ANSWER:**" in full_content and current_section == "thinking":
                                    current_section = "final_answer"
                                    # Split content properly
                                    parts = full_content.split("**FINAL ANSWER:**")
                                    thinking_content = parts[0].replace("**THINKING:**", "").strip()
                                    final_answer = parts[1] if len(parts) > 1 else ""
                                    
                                    # Send response start
                                    yield f"data: {json.dumps({'type': 'response_start'})}\n\n"
                                    # Send initial final answer if any
                                    if final_answer:
                                        yield f"data: {json.dumps({'type': 'response', 'content': final_answer})}\n\n"
                                elif current_section == "thinking":
                                    # Extract current thinking content
                                    thinking_content = full_content.replace("**THINKING:**", "").strip()
                                    # Send thinking update
                                    yield f"data: {json.dumps({'type': 'thinking', 'content': text})}\n\n"
                                elif current_section == "final_answer":
                                    final_answer += text
                                    # Send final answer update
                                    yield f"data: {json.dumps({'type': 'response', 'content': text})}\n\n"
                                
                                # Small delay to make streaming visible
                                time.sleep(0.02)
                
                yield f"data: {json.dumps({'type': 'complete'})}\n\n"
                
            except Exception as e:
                logger.error(f"Management fees analysis error: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': f'Analysis error: {str(e)}'})}\n\n"
        
        return StreamingResponse(
            stream_management_fees_response(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
    
    except Exception as e:
        logger.error(f"Management fees analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/carried_interest_analysis")
async def carried_interest_analysis(request: AgentRequest):
    """
    Direct endpoint for Carried Interest Agent with streaming response.
    Accepts fund details and optional additional prompt.
    """
    try:
        bedrock_client = get_bedrock_client()
        
        client_runtime = boto3.client("bedrock-agent-runtime", region_name="us-east-1", verify=False)
        
        def stream_carried_interest_response():
            try:
                chat_history = ""
                user_message = f"Please analyze the management fee structure for the given fund."
                formatted_citations = {}
                if request.additional_prompt is None:
                    request.additional_prompt = ""
                
                retrieval_config = {
                        'vectorSearchConfiguration': {
                            'numberOfResults': 15,
                            'overrideSearchType': 'SEMANTIC',
                        }
                    }

                retrieval_response = client_runtime.retrieve(
                            retrievalQuery = {'text': user_message},
                            knowledgeBaseId = "S7RVIEXQ1W",
                            retrievalConfiguration=retrieval_config

                        )


                # Extract retrieval results and check relevance scores
                retrieval_results = retrieval_response.get('retrievalResults', [])
                # print(f"Retrieval response: {retrieval_results}")
                chunks = []
                high_relevance_results = []
                for idx, item in enumerate(retrieval_results, 1):
                    text = item['content']['text']
                    relevance_score = item.get('score', 0.0) # Get relevance score
                    metadata = item.get('metadata', {})
                    location = item.get('location', {})

                    print(f"Processing retrieval result------- {idx}:(score: {relevance_score})")

                    # Determine URL based on location type
                    url = ""
                    if location.get('type') == 'WEB':
                        url = location.get('webLocation', {}).get('url', '')
                    elif location.get('type') == 'S3':
                        # For S3, we can use the metadata URL if available, otherwise use S3 URI
                        url = metadata.get('sla_name', '') or location.get('s3Location', {}).get('uri', '')
                    else:
                        # Fallback to metadata URL
                        url = metadata.get('sla_name', '')

                    # Store citation info
                    formatted_citations[str(idx)] = {
                        "url": url,
                        "file_name": metadata.get('file_name', ''),
                        "relevance_score": relevance_score
                    }

                    # Only include high relevance results in context
                    if relevance_score >= 0.39:
                        chunks.append(f"{text} [{idx}]")
                        high_relevance_results.append(item)
                
                context = "\n\n".join(chunks)

                # Create system prompt for Management Fees Agent
                system_prompt = """You are a Management Fees Agent, a specialized AI expert in private equity and venture capital management fee structures. Your expertise includes:

                    - Fee structure interpretation and analysis
                    - Multi-tiered fee calculations
                    - Fee cap monitoring and compliance
                    - Predictive analytics for fee impact assessment
                    - Industry benchmarking and best practices

                    Please provide your response in the following format:

                    **THINKING:**
                    [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

                    **FINAL ANSWER:**
                    [Provide your summarized analysis with specific calculations and recommendations]"""

                # Create analysis prompt
                analysis_prompt = f"""Please analyze the management fee structure for the following fund:

                    FUND DETAILS:
                    - Fund Name: {request.fund_name}
                    - Management Fee Structure: {request.sla_name}

                    ADDITIONAL INSTRUCTIONS: {request.additional_prompt}

                    Previous conversation:
                    {chat_history}

                    Context:
                    {context}


                    Please provide a comprehensive analysis including:

                    **ANALYSIS:**
                    - Fee structure breakdown and interpretation
                    - Calculate annual fees for first 5 years
                    - Identify any fee reduction mechanisms

                    **CALCULATIONS:**
                    - Year-by-year fee calculations
                    - Total management fees over fund life
                    - Fee as percentage of fund size

                    **COMPLIANCE:**
                    - Industry standard comparisons
                    - Potential compliance issues
                    - Recommendations for optimization

                    **RECOMMENDATIONS:**
                    - Fee structure assessment
                    - Suggested improvements if any
                    - Risk factors to monitor

                    Provide detailed calculations and clear recommendations."""

                # Call Claude Sonnet 4 with streaming
                body = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 3000,
                    "temperature": 0.3,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": analysis_prompt}]
                }
                
                yield f"data: {json.dumps({'type': 'thinking_start'})}\n\n"
                
                response = bedrock_client.invoke_model_with_response_stream(
                    modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
                )


                print("-----------response-----------")
                print(response)
                print("--------------------------------")

                # Stream the response with thinking and final answer separation
                current_section = "thinking"
                thinking_content = ""
                final_answer = ""
                full_content = ""
                
                for event in response["body"]:
                    chunk = event.get("chunk")
                    if chunk:
                        chunk_data = json.loads(chunk["bytes"].decode())
                        if chunk_data.get("type") == "content_block_delta":
                            text = chunk_data.get("delta", {}).get("text", "")
                            if text:
                                full_content += text
                                
                                # Check if we're switching sections
                                if "**FINAL ANSWER:**" in full_content and current_section == "thinking":
                                    current_section = "final_answer"
                                    # Split content properly
                                    parts = full_content.split("**FINAL ANSWER:**")
                                    thinking_content = parts[0].replace("**THINKING:**", "").strip()
                                    final_answer = parts[1] if len(parts) > 1 else ""
                                    
                                    # Send response start
                                    yield f"data: {json.dumps({'type': 'response_start'})}\n\n"
                                    # Send initial final answer if any
                                    if final_answer:
                                        yield f"data: {json.dumps({'type': 'response', 'content': final_answer})}\n\n"
                                elif current_section == "thinking":
                                    # Extract current thinking content
                                    thinking_content = full_content.replace("**THINKING:**", "").strip()
                                    # Send thinking update
                                    yield f"data: {json.dumps({'type': 'thinking', 'content': text})}\n\n"
                                elif current_section == "final_answer":
                                    final_answer += text
                                    # Send final answer update
                                    yield f"data: {json.dumps({'type': 'response', 'content': text})}\n\n"
                                
                                # Small delay to make streaming visible
                                time.sleep(0.02)
                
                yield f"data: {json.dumps({'type': 'complete'})}\n\n"
                
            except Exception as e:
                logger.error(f"Management fees analysis error: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': f'Analysis error: {str(e)}'})}\n\n"
        



            #     # Create system prompt for Carried Interest Agent
            #     system_prompt = """You are a Carried Interest Agent, a specialized AI expert in private equity and venture capital carried interest structures. Your expertise includes:

            #             - Waterfall structure processing and modeling
            #             - Distribution calculation engines
            #             - Clawback provision monitoring
            #             - Scenario modeling for different return scenarios
            #             - Tax implications and optimization

            #             Please provide your response in the following format:

            #             **THINKING:**
            #             [Show your step-by-step reasoning process here. Break down your thinking into clear steps, considerations, and analysis.]

            #             **FINAL ANSWER:**
            #             [Provide your detailed analysis with specific calculations and recommendations]"""

            #     # Create analysis prompt
            #     analysis_prompt = f"""Please analyze the carried interest structure for the following fund:

            #         FUND DETAILS:
            #         - Fund Name: {request.fund_name}
            #         - Carried Interest Structure: {request.carried_interest}
            #         - Fund Size: {request.fund_size}
            #         - Vintage Year: {request.vintage_year}

            #         ADDITIONAL INSTRUCTIONS: {request.additional_prompt}

            #         Please provide a comprehensive analysis including:

            #         **STRUCTURE ANALYSIS:**
            #         - Carried interest percentage breakdown
            #         - Preferred return requirements
            #         - Catch-up provisions if any
            #         - Clawback mechanisms

            #         **SCENARIO MODELING:**
            #         - Distribution scenarios at different IRR levels (8%, 15%, 25%)
            #         - Break-even analysis for carried interest
            #         - Impact of different exit timelines

            #         **CALCULATIONS:**
            #         - Example distributions for $100M exit
            #         - Example distributions for $300M exit
            #         - Sensitivity analysis for preferred return

            #         **COMPLIANCE & OPTIMIZATION:**
            #         - Industry benchmark comparison
            #         - Tax efficiency considerations
            #         - Recommended structure improvements

            #         Provide detailed scenario modeling with specific dollar amounts."""

            #     # Call Claude Sonnet 4 with streaming
            #     body = {
            #         "anthropic_version": "bedrock-2023-05-31",
            #         "max_tokens": 3000,
            #         "temperature": 0.3,
            #         "system": system_prompt,
            #         "messages": [{"role": "user", "content": analysis_prompt}]
            #     }
                
            #     yield f"data: {json.dumps({'type': 'thinking_start'})}\n\n"
                
            #     response = bedrock_client.invoke_model_with_response_stream(
            #         modelId=BEDROCK_MODEL_ID, body=json.dumps(body)
            #     )
                
            #     # Stream the response with thinking and final answer separation
            #     current_section = "thinking"
            #     thinking_content = ""
            #     final_answer = ""
            #     full_content = ""
                
            #     for event in response["body"]:
            #         chunk = event.get("chunk")
            #         if chunk:
            #             chunk_data = json.loads(chunk["bytes"].decode())
            #             if chunk_data.get("type") == "content_block_delta":
            #                 text = chunk_data.get("delta", {}).get("text", "")
            #                 if text:
            #                     full_content += text
                                
            #                     # Check if we're switching sections
            #                     if "**FINAL ANSWER:**" in full_content and current_section == "thinking":
            #                         current_section = "final_answer"
            #                         # Split content properly
            #                         parts = full_content.split("**FINAL ANSWER:**")
            #                         thinking_content = parts[0].replace("**THINKING:**", "").strip()
            #                         final_answer = parts[1] if len(parts) > 1 else ""
                                    
            #                         # Send response start
            #                         yield f"data: {json.dumps({'type': 'response_start'})}\n\n"
            #                         # Send initial final answer if any
            #                         if final_answer:
            #                             yield f"data: {json.dumps({'type': 'response', 'content': final_answer})}\n\n"
            #                     elif current_section == "thinking":
            #                         # Extract current thinking content
            #                         thinking_content = full_content.replace("**THINKING:**", "").strip()
            #                         # Send thinking update
            #                         yield f"data: {json.dumps({'type': 'thinking', 'content': text})}\n\n"
            #                     elif current_section == "final_answer":
            #                         final_answer += text
            #                         # Send final answer update
            #                         yield f"data: {json.dumps({'type': 'response', 'content': text})}\n\n"
                                
            #                     # Small delay to make streaming visible
            #                     time.sleep(0.02)
                
            #     yield f"data: {json.dumps({'type': 'complete'})}\n\n"
                
            # except Exception as e:
            #     logger.error(f"Carried interest analysis error: {e}")
            #     yield f"data: {json.dumps({'type': 'error', 'content': f'Analysis error: {str(e)}'})}\n\n"
        
        return StreamingResponse(
            stream_carried_interest_response(),
            media_type="text/plain",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"}
        )
    
    except Exception as e:
        logger.error(f"Carried interest analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
