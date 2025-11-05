from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils.agent import Cardiologist, Psychologist, Pulmonologist, MultidisciplinaryTeam
import os
import json
from datetime import datetime

# Load environment variables
load_dotenv(dotenv_path='.env')

# Initialize FastAPI app
app = FastAPI(
    title="AI Medical Diagnostics API",
    description="Multi-agent AI system for medical diagnostics using specialist agents",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this based on your needs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request/response
class MedicalReportRequest(BaseModel):
    medical_report: str
    save_to_file: Optional[bool] = False
    patient_name: Optional[str] = "Unknown Patient"

class AgentResponse(BaseModel):
    agent_name: str
    response: str

class DiagnosisResponse(BaseModel):
    status: str
    patient_name: str
    timestamp: str
    cardiologist_report: str
    psychologist_report: str
    pulmonologist_report: str
    final_diagnosis: str
    file_path: Optional[str] = None

class HealthCheck(BaseModel):
    status: str
    message: str

# Helper function to run agents concurrently
def run_agents_concurrently(medical_report: str):
    """Run all three specialist agents concurrently"""
    agents = {
        "Cardiologist": Cardiologist(medical_report),
        "Psychologist": Psychologist(medical_report),
        "Pulmonologist": Pulmonologist(medical_report)
    }
    
    def get_response(agent_name, agent):
        response = agent.run()
        return agent_name, response
    
    responses = {}
    with ThreadPoolExecutor() as executor:
        futures = {executor.submit(get_response, name, agent): name for name, agent in agents.items()}
        
        for future in as_completed(futures):
            agent_name, response = future.result()
            if response is None:
                raise Exception(f"{agent_name} failed to generate a response")
            responses[agent_name] = response
    
    return responses

# Helper function to save diagnosis to file
def save_diagnosis_to_file(final_diagnosis: str, patient_name: str):
    """Save the final diagnosis to a text file"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"final_diagnosis_{patient_name.replace(' ', '_')}_{timestamp}.txt"
    txt_output_path = os.path.join("results", filename)
    
    os.makedirs(os.path.dirname(txt_output_path), exist_ok=True)
    
    final_diagnosis_text = "### Final Diagnosis:\n\n" + final_diagnosis
    
    with open(txt_output_path, "w") as txt_file:
        txt_file.write(final_diagnosis_text)
    
    return txt_output_path

# Root endpoint
@app.get("/", response_model=HealthCheck)
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "AI Medical Diagnostics API is running"
    }

# Main diagnosis endpoint - accepts JSON
@app.post("/diagnose", response_model=DiagnosisResponse)
async def diagnose_medical_report(request: MedicalReportRequest):
    """
    Analyze medical report using AI agents and return comprehensive diagnosis
    
    - **medical_report**: The patient's medical report text
    - **save_to_file**: Whether to save results to a file (default: False)
    - **patient_name**: Patient name for file naming (default: "Unknown Patient")
    """
    try:
        # Validate input
        if not request.medical_report or len(request.medical_report.strip()) == 0:
            raise HTTPException(status_code=400, detail="Medical report cannot be empty")
        
        # Run specialist agents concurrently
        responses = run_agents_concurrently(request.medical_report)
        
        # Run multidisciplinary team agent
        team_agent = MultidisciplinaryTeam(
            cardiologist_report=responses["Cardiologist"],
            psychologist_report=responses["Psychologist"],
            pulmonologist_report=responses["Pulmonologist"]
        )
        
        final_diagnosis = team_agent.run()
        
        if final_diagnosis is None:
            raise HTTPException(status_code=500, detail="Failed to generate final diagnosis")
        
        # Save to file if requested
        file_path = None
        if request.save_to_file:
            file_path = save_diagnosis_to_file(final_diagnosis, request.patient_name)
        
        # Return comprehensive response
        return DiagnosisResponse(
            status="success",
            patient_name=request.patient_name,
            timestamp=datetime.now().isoformat(),
            cardiologist_report=responses["Cardiologist"],
            psychologist_report=responses["Psychologist"],
            pulmonologist_report=responses["Pulmonologist"],
            final_diagnosis=final_diagnosis,
            file_path=file_path
        )
        
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# File upload endpoint
@app.post("/diagnose/upload", response_model=DiagnosisResponse)
async def diagnose_from_file(
    file: UploadFile = File(...),
    save_to_file: bool = False,
    patient_name: str = "Unknown Patient"
):
    """
    Upload a medical report file and get AI diagnosis
    
    - **file**: Text file containing the medical report
    - **save_to_file**: Whether to save results to a file
    - **patient_name**: Patient name for file naming
    """
    try:
        # Validate file type
        if not file.filename.endswith(('.txt', '.text')):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")
        
        # Read file content
        content = await file.read()
        medical_report = content.decode('utf-8')
        
        if not medical_report or len(medical_report.strip()) == 0:
            raise HTTPException(status_code=400, detail="File is empty or contains no readable text")
        
        # Create request object and process
        request = MedicalReportRequest(
            medical_report=medical_report,
            save_to_file=save_to_file,
            patient_name=patient_name
        )
        
        return await diagnose_medical_report(request)
        
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

# Get individual agent response
@app.post("/agent/{agent_type}", response_model=AgentResponse)
async def get_agent_response(agent_type: str, request: MedicalReportRequest):
    """
    Get response from a specific agent only
    
    - **agent_type**: Type of agent (cardiologist, psychologist, or pulmonologist)
    - **medical_report**: The patient's medical report text
    """
    try:
        agent_type_lower = agent_type.lower()
        
        # Create appropriate agent
        if agent_type_lower == "cardiologist":
            agent = Cardiologist(request.medical_report)
        elif agent_type_lower == "psychologist":
            agent = Psychologist(request.medical_report)
        elif agent_type_lower == "pulmonologist":
            agent = Pulmonologist(request.medical_report)
        else:
            raise HTTPException(
                status_code=400, 
                detail="Invalid agent type. Must be 'cardiologist', 'psychologist', or 'pulmonologist'"
            )
        
        # Get agent response
        response = agent.run()
        
        if response is None:
            raise HTTPException(status_code=500, detail=f"{agent_type} failed to generate a response")
        
        return AgentResponse(
            agent_name=agent_type.capitalize(),
            response=response
        )
        
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

# Run the application
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)