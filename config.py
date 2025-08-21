# config.py - Configuration management
import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import json
from pathlib import Path

@dataclass
class DatabaseConfig:
    """Database configuration settings."""
    persist_directory: str = "chroma_db"
    collection_name_prefix: str = "meddoc"
    max_collections: int = 10
    auto_cleanup: bool = True
    backup_enabled: bool = True
    backup_interval_hours: int = 24

@dataclass
class OpenAIConfig:
    """OpenAI/Azure OpenAI API configuration settings."""
    # Azure OpenAI specific settings
    api_type: str = "azure"  # "azure" or "openai"
    api_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
    api_base: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")  # Azure endpoint
    api_version: str = "2024-02-01"
    
    # Model settings
    model_name: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-ada-002"
    max_tokens: int = 2000
    temperature: float = 0.1
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_rpm: int = 3000
    rate_limit_tpm: int = 250000
    timeout_seconds: int = 60

@dataclass
class DocumentConfig:
    """Document processing configuration."""
    max_file_size_mb: int = 10
    max_files_per_session: int = 3
    chunk_size: int = 1000
    chunk_overlap: int = 200
    supported_formats: List[str] = field(default_factory=lambda: ['pdf', 'docx', 'txt', 'rtf'])
    ocr_enabled: bool = True
    extract_tables: bool = True
    preserve_structure: bool = True

@dataclass
class SecurityConfig:
    """Security configuration settings."""
    max_session_duration_hours: int = 24
    enable_session_encryption: bool = True
    log_level: str = "INFO"
    enable_audit_logging: bool = True
    sanitize_outputs: bool = True
    phi_detection_enabled: bool = True
    anonymize_phi: bool = False
    allowed_origins: List[str] = field(default_factory=lambda: ["localhost", "127.0.0.1"])

@dataclass
class MedicalConfig:
    """Medical-specific configuration settings."""
    enable_medical_terminology: bool = True
    critical_value_detection: bool = True
    drug_interaction_checking: bool = True
    clinical_decision_support: bool = False
    hipaa_compliance_mode: bool = True
    medical_specialties: List[str] = field(default_factory=lambda: [
        "internal_medicine", "cardiology", "endocrinology",
        "oncology", "radiology", "pathology", "emergency_medicine"
    ])

@dataclass
class AppConfig:
    """Main application configuration."""
    app_name: str = "MedDoc AI"
    version: str = "2.0.0"
    debug_mode: bool = False
    environment: str = "development"
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    document: DocumentConfig = field(default_factory=DocumentConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    medical: MedicalConfig = field(default_factory=MedicalConfig)

    @classmethod
    def from_env(cls) -> 'AppConfig':
        """Load configuration from environment variables."""
        return cls(
            debug_mode=os.getenv('DEBUG_MODE', 'false').lower() == 'true',
            environment=os.getenv('ENVIRONMENT', 'development'),
            database=DatabaseConfig(
                persist_directory=os.getenv('CHROMA_DB_PATH', 'chroma_db'),
                max_collections=int(os.getenv('MAX_COLLECTIONS', '10')),
                auto_cleanup=os.getenv('AUTO_CLEANUP', 'true').lower() == 'true',
                backup_enabled=os.getenv('BACKUP_ENABLED', 'true').lower() == 'true'
            ),
            openai=OpenAIConfig(
                api_type=os.getenv('AZURE_OPENAI_API_TYPE', 'azure'),
                api_key=os.getenv('AZURE_OPENAI_API_KEY', ''),
                api_base=os.getenv('AZURE_OPENAI_ENDPOINT', ''),
                api_version=os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-01'),
                model_name=os.getenv('AZURE_OPENAI_MODEL_NAME', 'gpt-4o-mini'),
                embedding_model=os.getenv('AZURE_OPENAI_EMBEDDING_MODEL', 'text-embedding-ada-002'),
                max_tokens=int(os.getenv('MAX_TOKENS', '2000')),
                temperature=float(os.getenv('TEMPERATURE', '0.1')),
                max_retries=int(os.getenv('MAX_RETRIES', '3')),
                timeout_seconds=int(os.getenv('TIMEOUT_SECONDS', '60'))
            ),
            document=DocumentConfig(
                max_file_size_mb=int(os.getenv('MAX_FILE_SIZE_MB', '10')),
                max_files_per_session=int(os.getenv('MAX_FILES_PER_SESSION', '3')),
                chunk_size=int(os.getenv('CHUNK_SIZE', '1000')),
                chunk_overlap=int(os.getenv('CHUNK_OVERLAP', '200')),
                ocr_enabled=os.getenv('OCR_ENABLED', 'true').lower() == 'true'
            ),
            security=SecurityConfig(
                max_session_duration_hours=int(os.getenv('MAX_SESSION_HOURS', '24')),
                log_level=os.getenv('LOG_LEVEL', 'INFO'),
                phi_detection_enabled=os.getenv('PHI_DETECTION', 'true').lower() == 'true',
                anonymize_phi=os.getenv('ANONYMIZE_PHI', 'false').lower() == 'true'
            ),
            medical=MedicalConfig(
                enable_medical_terminology=os.getenv('MEDICAL_TERMINOLOGY', 'true').lower() == 'true',
                critical_value_detection=os.getenv('CRITICAL_VALUES', 'true').lower() == 'true',
                hipaa_compliance_mode=os.getenv('HIPAA_MODE', 'true').lower() == 'true'
            )
        )

    def validate(self) -> List[str]:
        """Validate configuration and return any errors."""
        errors = []
        
        # Validate OpenAI/Azure OpenAI config
        if self.openai.max_tokens <= 0:
            errors.append("OpenAI max_tokens must be greater than 0")
        if not 0 <= self.openai.temperature <= 2:
            errors.append("OpenAI temperature must be between 0 and 2")
        if self.openai.api_type == "azure":
            if not self.openai.api_key:
                errors.append("Azure OpenAI API key is required")
            if not self.openai.api_base:
                errors.append("Azure OpenAI endpoint is required")
            if not self.openai.api_base.startswith('https://'):
                errors.append("Azure OpenAI endpoint must start with https://")
        elif self.openai.api_type == "openai":
            if not self.openai.api_key:
                errors.append("OpenAI API key is required")
            
        # Validate document config
        if self.document.max_file_size_mb <= 0:
            errors.append("Document max_file_size_mb must be greater than 0")
        if self.document.chunk_size <= 0:
            errors.append("Document chunk_size must be greater than 0")
        if self.document.chunk_overlap >= self.document.chunk_size:
            errors.append("Document chunk_overlap must be less than chunk_size")
            
        # Validate security config
        if self.security.max_session_duration_hours <= 0:
            errors.append("Security max_session_duration_hours must be greater than 0")
        if self.security.log_level not in ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']:
            errors.append("Security log_level must be a valid logging level")
            
        return errors

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        def dataclass_to_dict(obj):
            if hasattr(obj, '__dataclass_fields__'):
                return {k: dataclass_to_dict(v) for k, v in obj.__dict__.items()}
            return obj
        
        return dataclass_to_dict(self)

    def save_to_file(self, filepath: str):
        """Save configuration to JSON file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_from_file(cls, filepath: str) -> 'AppConfig':
        """Load configuration from JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
            
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        # Reconstruct nested dataclasses
        def dict_to_dataclass(data_dict, dataclass_type):
            if hasattr(dataclass_type, '__dataclass_fields__'):
                field_values = {}
                for field_name, field_def in dataclass_type.__dataclass_fields__.items():
                    if field_name in data_dict:
                        field_type = field_def.type
                        # Handle Optional types
                        if hasattr(field_type, '__origin__') and field_type.__origin__ is type(Optional[int]):
                            field_type = field_type.__args__[0]
                        
                        if hasattr(field_type, '__dataclass_fields__'):
                            field_values[field_name] = dict_to_dataclass(data_dict[field_name], field_type)
                        else:
                            field_values[field_name] = data_dict[field_name]
                return dataclass_type(**field_values)
            return data_dict
        
        return dict_to_dataclass(config_dict, cls)

# Create a default configuration instance
default_config = AppConfig()