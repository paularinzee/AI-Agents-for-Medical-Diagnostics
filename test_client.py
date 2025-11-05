"""
Test client for AI Medical Diagnostics API
Run this script to test the FastAPI endpoints
"""

import requests
import json
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000"

def print_section(title):
    """Print a formatted section header"""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60 + "\n")

def test_health_check():
    """Test 1: Health check endpoint"""
    print_section("TEST 1: Health Check")
    
    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    
    return response.status_code == 200

def test_diagnose_json():
    """Test 2: Diagnose with JSON input"""
    print_section("TEST 2: Diagnose with JSON Input")
    
    # Sample medical report
    medical_report = """
    Patient: Michael Johnson
    Age: 42
    Chief Complaint: Recurrent episodes of chest pain and shortness of breath
    
    History: Patient reports sudden onset of chest tightness, rapid heartbeat, 
    difficulty breathing, and feeling of impending doom. Episodes last 10-15 minutes.
    No previous cardiac history.
    
    Vital Signs: BP 140/90, HR 95, RR 20, Temp 98.6°F
    """
    
    data = {
        "medical_report": medical_report,
        "save_to_file": False,
        "patient_name": "Michael Johnson"
    }
    
    print("Sending request... (this may take 30-60 seconds)")
    response = requests.post(f"{BASE_URL}/diagnose", json=data)
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\nPatient: {result['patient_name']}")
        print(f"Timestamp: {result['timestamp']}")
        print(f"\n--- Cardiologist Report ---")
        print(result['cardiologist_report'][:200] + "...")
        print(f"\n--- Psychologist Report ---")
        print(result['psychologist_report'][:200] + "...")
        print(f"\n--- Pulmonologist Report ---")
        print(result['pulmonologist_report'][:200] + "...")
        print(f"\n--- Final Diagnosis ---")
        print(result['final_diagnosis'])
        return True
    else:
        print(f"Error: {response.text}")
        return False

def test_single_agent():
    """Test 3: Get single agent response"""
    print_section("TEST 3: Single Agent Response (Psychologist)")
    
    medical_report = """
    Patient reports severe anxiety, panic attacks, difficulty sleeping,
    and constant worry about health. No previous psychiatric history.
    """
    
    data = {
        "medical_report": medical_report
    }
    
    print("Sending request to psychologist agent...")
    response = requests.post(f"{BASE_URL}/agent/psychologist", json=data)
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\nAgent: {result['agent_name']}")
        print(f"Response: {result['response']}")
        return True
    else:
        print(f"Error: {response.text}")
        return False

def test_file_upload():
    """Test 4: File upload (if file exists)"""
    print_section("TEST 4: File Upload")
    
    # Try to find a medical report file
    test_file = Path("Medical Reports/Medical Rerort - Michael Johnson - Panic Attack Disorder.txt")
    
    if not test_file.exists():
        print("Skipping: Test file not found")
        print(f"Looking for: {test_file}")
        return None
    
    print(f"Uploading file: {test_file}")
    
    with open(test_file, 'rb') as f:
        files = {'file': f}
        data = {
            'save_to_file': 'true',
            'patient_name': 'Michael Johnson'
        }
        
        print("Sending request... (this may take 30-60 seconds)")
        response = requests.post(f"{BASE_URL}/diagnose/upload", files=files, data=data)
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\nPatient: {result['patient_name']}")
        print(f"File saved to: {result['file_path']}")
        print(f"\nFinal Diagnosis (first 300 chars):")
        print(result['final_diagnosis'][:300] + "...")
        return True
    else:
        print(f"Error: {response.text}")
        return False

def test_error_handling():
    """Test 5: Error handling"""
    print_section("TEST 5: Error Handling")
    
    # Test with empty medical report
    print("Testing with empty medical report...")
    data = {"medical_report": ""}
    response = requests.post(f"{BASE_URL}/diagnose", json=data)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
    
    # Test with invalid agent type
    print("\nTesting with invalid agent type...")
    data = {"medical_report": "Test report"}
    response = requests.post(f"{BASE_URL}/agent/invalid_agent", json=data)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
    
    return True

def run_all_tests():
    """Run all tests"""
    print("\n" + "🚀 Starting API Tests".center(60))
    print("Make sure the FastAPI server is running on http://localhost:8000\n")
    
    results = []
    
    # Test 1: Health Check
    try:
        results.append(("Health Check", test_health_check()))
    except Exception as e:
        print(f"❌ Health Check Failed: {e}")
        results.append(("Health Check", False))
        print("\n⚠️  Cannot reach API. Make sure the server is running!")
        print("Run: uvicorn main:app --reload")
        return
    
    # Test 2: Diagnose with JSON
    try:
        results.append(("Diagnose JSON", test_diagnose_json()))
    except Exception as e:
        print(f"❌ Test Failed: {e}")
        results.append(("Diagnose JSON", False))
    
    # Test 3: Single Agent
    try:
        results.append(("Single Agent", test_single_agent()))
    except Exception as e:
        print(f"❌ Test Failed: {e}")
        results.append(("Single Agent", False))
    
    # Test 4: File Upload
    try:
        result = test_file_upload()
        if result is not None:
            results.append(("File Upload", result))
    except Exception as e:
        print(f"❌ Test Failed: {e}")
        results.append(("File Upload", False))
    
    # Test 5: Error Handling
    try:
        results.append(("Error Handling", test_error_handling()))
    except Exception as e:
        print(f"❌ Test Failed: {e}")
        results.append(("Error Handling", False))
    
    # Print summary
    print_section("TEST SUMMARY")
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:.<40} {status}")
    
    print(f"\n{'Total':<40} {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")

if __name__ == "__main__":
    run_all_tests()