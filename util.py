# utils.py - Utility functions
import hashlib
import time
import uuid
from typing import List, Dict, Any, Tuple, Optional
import re
import logging
from datetime import datetime, timedelta
import os
import json
from dataclasses import dataclass
import contextlib
import time
import logging


# Try to import psutil, provide fallback if not available
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    logging.warning("psutil not available. System metrics will be limited.")

logger = logging.getLogger(__name__)

@dataclass
class ProcessingMetrics:
    """Data class for processing metrics."""
    processing_time: float
    tokens_used: int
    chunks_processed: int
    success: bool
    error_message: Optional[str] = None

class PerformanceMonitor:
    """Monitor application performance metrics."""
    
    def __init__(self):
        self.start_time = time.time()
        self.metrics = {
            'documents_processed': 0,
            'queries_processed': 0,
            'total_processing_time': 0.0,
            'errors_encountered': 0,
            'memory_usage_mb': 0.0,
            'cpu_usage_percent': 0.0,
            'phi_detections': 0,
            'critical_values_found': 0,
            'medical_terms_expanded': 0
        }
        self.recent_operations = []
    
    def record_document_processing(self, metrics: ProcessingMetrics):
        """Record document processing metrics."""
        self.metrics['documents_processed'] += 1
        self.metrics['total_processing_time'] += metrics.processing_time
        if not metrics.success:
            self.metrics['errors_encountered'] += 1
            
        self.recent_operations.append({
            'type': 'document',
            'timestamp': datetime.now(),
            'metrics': metrics
        })
        
        # Keep only last 100 operations
        if len(self.recent_operations) > 100:
            self.recent_operations.pop(0)
    
    def record_query_processing(self, metrics: ProcessingMetrics):
        """Record query processing metrics."""
        self.metrics['queries_processed'] += 1
        self.metrics['total_processing_time'] += metrics.processing_time
        if not metrics.success:
            self.metrics['errors_encountered'] += 1
            
        self.recent_operations.append({
            'type': 'query',
            'timestamp': datetime.now(),
            'metrics': metrics
        })
    
    def record_phi_detection(self, count: int = 1):
        """Record PHI detection events."""
        self.metrics['phi_detections'] += count
    
    def record_critical_values(self, count: int = 1):
        """Record critical value detections."""
        self.metrics['critical_values_found'] += count
    
    def record_medical_terms_expanded(self, count: int = 1):
        """Record medical terminology expansions."""
        self.metrics['medical_terms_expanded'] += count
    
    def update_system_metrics(self):
        """Update system resource usage metrics."""
        if PSUTIL_AVAILABLE:
            try:
                process = psutil.Process()
                self.metrics['memory_usage_mb'] = process.memory_info().rss / 1024 / 1024
                self.metrics['cpu_usage_percent'] = process.cpu_percent(interval=0.1)
            except Exception as e:
                logger.warning(f"Failed to get system metrics: {e}")
                self.metrics['memory_usage_mb'] = 0.0
                self.metrics['cpu_usage_percent'] = 0.0
        else:
            self.metrics['memory_usage_mb'] = 0.0
            self.metrics['cpu_usage_percent'] = 0.0
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        self.update_system_metrics()
        uptime = time.time() - self.start_time
        total_operations = self.metrics['documents_processed'] + self.metrics['queries_processed']
        
        return {
            **self.metrics,
            'uptime_seconds': uptime,
            'uptime_formatted': str(timedelta(seconds=int(uptime))),
            'avg_processing_time': (
                self.metrics['total_processing_time'] / max(total_operations, 1)
            ),
            'error_rate': (
                self.metrics['errors_encountered'] / max(total_operations, 1)
            ),
            'operations_per_minute': total_operations / max(uptime / 60, 1)
        }
    
    def get_recent_operations(self, limit: int = 10) -> List[Dict]:
        """Get recent operations for debugging."""
        return self.recent_operations[-limit:]
    @contextlib.contextmanager
    def monitor(self, task_name: str):
        """Context manager for measuring task performance."""
        start_time = time.time()
        logging.info(f"[PerformanceMonitor] Starting: {task_name}")
        try:
            yield
        finally:
            elapsed = time.time() - start_time
            logging.info(f"[PerformanceMonitor] Finished: {task_name} in {elapsed:.2f} seconds")


class SecurityUtils:
    """Security utility functions."""
    
    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Sanitize filename for safe storage."""
        # Remove directory traversal attempts
        filename = os.path.basename(filename)
        # Remove special characters except basic ones
        filename = re.sub(r'[^a-zA-Z0-9._-]', '_', filename)
        # Limit length
        if len(filename) > 100:
            name, ext = os.path.splitext(filename)
            filename = name[:95] + ext
        return filename
    
    @staticmethod
    def generate_file_id() -> str:
        """Generate unique file identifier."""
        return str(uuid.uuid4())
    
    @staticmethod
    def generate_session_id() -> str:
        """Generate unique session identifier."""
        return str(uuid.uuid4())
    
    @staticmethod
    def hash_content(content: str) -> str:
        """Generate hash of content for deduplication."""
        return hashlib.sha256(content.encode()).hexdigest()
    
    @staticmethod
    def validate_session_id(session_id: str) -> bool:
        """Validate session ID format."""
        try:
            uuid.UUID(session_id)
            return True
        except ValueError:
            return False
    
    @staticmethod
    def sanitize_user_input(user_input: str) -> str:
        """Sanitize user input to prevent injection attacks."""
        # Remove potentially harmful characters
        sanitized = re.sub(r'[<>"\';\\]', '', user_input)
        # Remove SQL injection patterns
        sanitized = re.sub(r'(?i)(union|select|insert|delete|update|drop|create|alter|exec)', '', sanitized)
        # Limit length
        sanitized = sanitized[:1000]
        return sanitized.strip()
    
    @staticmethod
    def detect_phi_patterns(text: str) -> List[Dict[str, Any]]:
        """Detect potential PHI patterns in text."""
        phi_patterns = {
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'phone': r'\b\d{3}-\d{3}-\d{4}\b',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'mrn': r'\b(?:MRN|Medical Record|Patient ID):?\s*(\d{6,10})\b',
            'dob': r'\b(?:DOB|Date of Birth):?\s*(\d{1,2}[/\-]\d{1,2}[/\-]\d{4})\b',
            'address': r'\b\d+\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr)\b'
        }
        
        detected_phi = []
        for phi_type, pattern in phi_patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                detected_phi.append({
                    'type': phi_type,
                    'text': match.group(),
                    'start': match.start(),
                    'end': match.end()
                })
        
        return detected_phi
    
    @staticmethod
    def anonymize_phi(text: str, phi_detections: List[Dict[str, Any]]) -> str:
        """Anonymize detected PHI in text."""
        # Sort by position (descending) to avoid index shifting
        phi_detections.sort(key=lambda x: x['start'], reverse=True)
        
        anonymized_text = text
        replacements = {
            'ssn': '[SSN-REDACTED]',
            'phone': '[PHONE-REDACTED]',
            'email': '[EMAIL-REDACTED]',
            'mrn': '[MRN-REDACTED]',
            'dob': '[DOB-REDACTED]',
            'address': '[ADDRESS-REDACTED]'
        }
        
        for detection in phi_detections:
            replacement = replacements.get(detection['type'], '[PHI-REDACTED]')
            anonymized_text = (
                anonymized_text[:detection['start']] +
                replacement +
                anonymized_text[detection['end']:]
            )
        
        return anonymized_text

class MedicalTerminologyUtils:
    """Medical terminology processing utilities."""
    
    # Common medical abbreviations and their full forms
    MEDICAL_ABBREVIATIONS = {
        'CBC': 'Complete Blood Count',
        'BMP': 'Basic Metabolic Panel',
        'CMP': 'Comprehensive Metabolic Panel',
        'PT/INR': 'Prothrombin Time/International Normalized Ratio',
        'aPTT': 'Activated Partial Thromboplastin Time',
        'ESR': 'Erythrocyte Sedimentation Rate',
        'CRP': 'C-Reactive Protein',
        'TSH': 'Thyroid Stimulating Hormone',
        'HbA1c': 'Hemoglobin A1c',
        'LDL': 'Low-Density Lipoprotein',
        'HDL': 'High-Density Lipoprotein',
        'BUN': 'Blood Urea Nitrogen',
        'eGFR': 'estimated Glomerular Filtration Rate',
        'ALT': 'Alanine Aminotransferase',
        'AST': 'Aspartate Aminotransferase',
        'ALP': 'Alkaline Phosphatase',
        'ECG/EKG': 'Electrocardiogram',
        'CT': 'Computed Tomography',
        'MRI': 'Magnetic Resonance Imaging',
        'PET': 'Positron Emission Tomography',
        'US': 'Ultrasound',
        'BP': 'Blood Pressure',
        'HR': 'Heart Rate',
        'RR': 'Respiratory Rate',
        'O2': 'Oxygen',
        'WBC': 'White Blood Cells',
        'RBC': 'Red Blood Cells',
        'Hgb': 'Hemoglobin',
        'Hct': 'Hematocrit',
        'PLT': 'Platelets'
    }
    
    # Critical value ranges for common lab tests
    CRITICAL_RANGES = {
        'glucose': {'low': 40, 'high': 500, 'unit': 'mg/dL', 'normal_range': '70-100'},
        'potassium': {'low': 2.5, 'high': 6.0, 'unit': 'mEq/L', 'normal_range': '3.5-5.0'},
        'sodium': {'low': 120, 'high': 160, 'unit': 'mEq/L', 'normal_range': '136-145'},
        'creatinine': {'high': 3.0, 'unit': 'mg/dL', 'normal_range': '0.6-1.2'},
        'hemoglobin': {'low': 7.0, 'unit': 'g/dL', 'normal_range': '12-16'},
        'platelets': {'low': 50, 'high': 1000, 'unit': 'K/uL', 'normal_range': '150-450'},
        'wbc': {'low': 2.0, 'high': 30.0, 'unit': 'K/uL', 'normal_range': '4-11'},
        'inr': {'high': 5.0, 'unit': '', 'normal_range': '0.8-1.1'},
        'troponin': {'threshold': 0.04, 'unit': 'ng/mL', 'normal_range': '<0.04'},
        'bun': {'high': 100, 'unit': 'mg/dL', 'normal_range': '7-20'},
        'alt': {'high': 200, 'unit': 'U/L', 'normal_range': '7-56'},
        'ast': {'high': 200, 'unit': 'U/L', 'normal_range': '10-40'}
    }
    
    # Medical specialties and their common terms
    SPECIALTY_TERMS = {
        'cardiology': ['cardiac', 'heart', 'coronary', 'arrhythmia', 'echocardiogram'],
        'endocrinology': ['diabetes', 'thyroid', 'hormone', 'insulin', 'glucose'],
        'oncology': ['cancer', 'tumor', 'malignant', 'benign', 'metastasis'],
        'radiology': ['xray', 'ct', 'mri', 'ultrasound', 'imaging']
    }
    
    @classmethod
    def expand_abbreviations(cls, text: str) -> Tuple[str, int]:
        """Expand medical abbreviations in text."""
        expanded_count = 0
        expanded_text = text
        
        for abbrev, full_form in cls.MEDICAL_ABBREVIATIONS.items():
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            if re.search(pattern, expanded_text, re.IGNORECASE):
                replacement = f"{abbrev} ({full_form})"
                expanded_text = re.sub(pattern, replacement, expanded_text, flags=re.IGNORECASE)
                expanded_count += 1
        
        return expanded_text, expanded_count
    
    @classmethod
    def identify_critical_values(cls, text: str) -> List[Dict[str, Any]]:
        """Identify critical laboratory values in text."""
        critical_findings = []
        
        for test, ranges in cls.CRITICAL_RANGES.items():
            # Multiple patterns to catch different formats
            patterns = [
                rf'\b{test}\s*:?\s*([<>]?\s*[\d.]+)\s*{ranges["unit"]}?',
                rf'{test}\s+(?:is|was|=)\s*([<>]?\s*[\d.]+)\s*{ranges["unit"]}?',
                rf'{ranges["unit"]}\s*{test}\s*:?\s*([<>]?\s*[\d.]+)'
            ]
            
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                
                for match in matches:
                    value_str = match.group(1).strip()
                    try:
                        # Handle comparison operators
                        if value_str.startswith(('<', '>')):
                            operator = value_str[0]
                            value = float(value_str[1:].strip())
                        else:
                            operator = '='
                            value = float(value_str)
                        
                        # Check if value is critical
                        is_critical = False
                        critical_type = None
                        
                        if 'low' in ranges and value < ranges['low']:
                            is_critical = True
                            critical_type = 'low'
                        elif 'high' in ranges and value > ranges['high']:
                            is_critical = True
                            critical_type = 'high'
                        elif 'threshold' in ranges and value > ranges['threshold']:
                            is_critical = True
                            critical_type = 'elevated'
                        
                        if is_critical:
                            critical_findings.append({
                                'test': test,
                                'value': value,
                                'operator': operator,
                                'unit': ranges['unit'],
                                'critical_type': critical_type,
                                'normal_range': ranges.get('normal_range', 'N/A'),
                                'position': match.span(),
                                'matched_text': match.group()
                            })
                    
                    except (ValueError, IndexError):
                        continue
        
        return critical_findings
    
    @classmethod
    def detect_medical_specialty(cls, text: str) -> List[str]:
        """Detect medical specialties mentioned in text."""
        detected_specialties = []
        
        for specialty, terms in cls.SPECIALTY_TERMS.items():
            for term in terms:
                if re.search(r'\b' + re.escape(term) + r'\b', text, re.IGNORECASE):
                    if specialty not in detected_specialties:
                        detected_specialties.append(specialty)
                    break
        
        return detected_specialties
    
    @classmethod
    def extract_vital_signs(cls, text: str) -> Dict[str, Any]:
        """Extract vital signs from text."""
        vital_patterns = {
            'blood_pressure': r'(?:BP|Blood Pressure)\s*:?\s*(\d{2,3})/(\d{2,3})',
            'heart_rate': r'(?:HR|Heart Rate|Pulse)\s*:?\s*(\d{2,3})\s*(?:bpm|beats)?',
            'respiratory_rate': r'(?:RR|Respiratory Rate|Resp)\s*:?\s*(\d{1,2})',
            'temperature': r'(?:Temp|Temperature)\s*:?\s*([\d.]+)\s*(?:°F|°C|F|C)?',
            'oxygen_saturation': r'(?:O2|SpO2|Oxygen Saturation)\s*:?\s*(\d{2,3})%?'
        }
        
        extracted_vitals = {}
        
        for vital_type, pattern in vital_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                if vital_type == 'blood_pressure':
                    extracted_vitals[vital_type] = {
                        'systolic': int(match.group(1)),
                        'diastolic': int(match.group(2)),
                        'value': f"{match.group(1)}/{match.group(2)}"
                    }
                else:
                    extracted_vitals[vital_type] = {
                        'value': match.group(1),
                        'numeric_value': float(match.group(1))
                    }
        
        return extracted_vitals

# Additional utility functions
def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('meddoc_ai.log'),
            logging.StreamHandler()
        ]
    )

def create_azure_openai_config() -> Dict[str, Any]:
    """Create Azure OpenAI configuration from environment variables."""
    return {
        'api_key': os.getenv('AZURE_OPENAI_API_KEY'),
        'api_base': os.getenv('AZURE_OPENAI_ENDPOINT'),
        'api_type': 'azure',
        'api_version': os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-01'),
        'model_name': os.getenv('AZURE_OPENAI_MODEL_NAME', 'gpt-4o-mini'),
        'embedding_model': os.getenv('AZURE_OPENAI_EMBEDDING_MODEL', 'text-embedding-ada-002')
    }

def validate_azure_config() -> Tuple[bool, str]:
    """Validate Azure OpenAI configuration."""
    required_vars = ['AZURE_OPENAI_API_KEY', 'AZURE_OPENAI_ENDPOINT']
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        return False, f"Missing required environment variables: {', '.join(missing_vars)}"
    
    # Basic validation of endpoint format
    endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
    if not endpoint.startswith('https://') or not endpoint.endswith('.openai.azure.com/'):
        return False, "Invalid Azure OpenAI endpoint format"
    
    return True, "Azure OpenAI configuration is valid"

# Global performance monitor instance
performance_monitor = PerformanceMonitor()