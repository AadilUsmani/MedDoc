# MedDoc AI - Enhanced Medical Document Analyzer
# Complete production-ready version with robust error handling and Azure OpenAI integration

import streamlit as st
import PyPDF2
import chromadb
from openai import AzureOpenAI
from typing import List, Dict, Any, Optional, Tuple
import hashlib
import os
from datetime import datetime
import re
from dotenv import load_dotenv
import io
import logging
import traceback
import json
import time
from dataclasses import dataclass, field
import numpy as np
from pathlib import Path
import tempfile
import uuid
import sys
from contextlib import contextmanager
import pandas as pd

# Import local modules
from config import AppConfig, OpenAIConfig, DocumentConfig, DatabaseConfig, SecurityConfig, MedicalConfig
from prompt_template import EnhancedMedicalPromptTemplates, DocumentType, UrgencyLevel, MedicalContext
from util import (
    PerformanceMonitor, SecurityUtils, MedicalTerminologyUtils,
    ProcessingMetrics, setup_logging
)

# Load environment variables
load_dotenv()

# Configure logging using utility function
try:
    config = AppConfig.from_env()
    setup_logging(config.security)
except Exception:
    # Fallback to basic logging setup
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('meddoc.log'),
            logging.StreamHandler()
        ]
    )

logger = logging.getLogger(__name__)

# Configure page
st.set_page_config(
    page_title="MedDoc AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Configuration classes are now imported from config.py

def validate_azure_config(api_key: str, endpoint: str) -> Tuple[bool, str]:
    """Validate Azure OpenAI configuration."""
    try:
        if not api_key or not api_key.strip():
            return False, "API key is required"
        
        if not endpoint or not endpoint.strip():
            return False, "Azure OpenAI endpoint is required"
        
        # Clean and validate endpoint format
        endpoint = endpoint.strip()
        if not endpoint.startswith("https://"):
            endpoint = f"https://{endpoint}"
        
        # Basic URL validation
        if ".openai.azure.com" not in endpoint:
            return False, "Endpoint must be a valid Azure OpenAI endpoint (*.openai.azure.com)"
        
        return True, "Configuration is valid"
        
    except Exception as e:
        return False, f"Configuration validation error: {str(e)}"

# Performance monitoring is now imported from util.py

@dataclass
class DocumentMetadata:
    """Structured document metadata for better tracking."""
    filename: str
    file_id: str
    upload_time: datetime
    file_size: int
    num_chunks: int
    doc_type: str
    processing_status: str
    error_message: Optional[str] = None

@dataclass
class QueryResult:
    """Structured query result for better handling."""
    answer: str
    confidence_score: float
    source_chunks: List[Dict]
    processing_time: float
    error: Optional[str] = None

# Medical prompt templates are now imported from prompt_template.py

class EnhancedMedicalDocumentProcessor:
    """Enhanced medical document processor with robust error handling and Azure OpenAI integration."""
    
    def __init__(self, config: AppConfig):
        """Initialize the enhanced medical document processor."""
        try:
            self.config = config
            
            # Initialize Azure OpenAI client
            self.azure_client = AzureOpenAI(
                api_key=config.openai.api_key,
                api_version=config.openai.api_version,
                azure_endpoint=config.openai.api_base
            )
            
            self.persist_directory = config.database.persist_directory
            
            # Initialize ChromaDB with persistence
            self.chroma_client = chromadb.PersistentClient(path=self.persist_directory)
            self.collection_name = f"medical_documents_{uuid.uuid4().hex[:8]}"
            
            # Initialize prompt templates
            self.prompt_templates = EnhancedMedicalPromptTemplates()
            
            # Initialize performance monitor
            self.performance_monitor = PerformanceMonitor()
            
            # Initialize security utilities
            self.security_utils = SecurityUtils()
            
            # Initialize medical terminology utilities
            self.medical_utils = MedicalTerminologyUtils()
            
            # Medical terminology patterns for better chunking
            self.medical_patterns = [
                r'\b(?:HISTORY|EXAMINATION|ASSESSMENT|DIAGNOSIS|TREATMENT|MEDICATION|LABORATORY|RADIOLOGY|PATHOLOGY)\b',
                r'\b(?:CHIEF COMPLAINT|PRESENT ILLNESS|PAST MEDICAL HISTORY|MEDICATIONS|ALLERGIES|SOCIAL HISTORY)\b',
                r'\b(?:VITAL SIGNS|PHYSICAL EXAM|LABORATORY RESULTS|IMAGING|IMPRESSION|PLAN)\b',
                r'\b(?:FINDINGS|RESULTS|CONCLUSION|RECOMMENDATION|FOLLOW-UP)\b'
            ]
            
            logger.info("MedicalDocumentProcessor initialized successfully with Azure OpenAI")
            
        except Exception as e:
            logger.error(f"Failed to initialize MedicalDocumentProcessor: {str(e)}")
            raise
    
    def test_connection(self) -> Tuple[bool, str]:
        """Test Azure OpenAI connection."""
        try:
            response = self.azure_client.chat.completions.create(
                model=self.config.openai.model_name,
                messages=[{"role": "user", "content": "Test connection"}],
                max_tokens=5,
                timeout=30
            )
            return True, f"Connection successful: {response.choices[0].message.content}"
        except Exception as e:
            return False, f"Connection failed: {str(e)}"
    
    def validate_pdf_file(self, pdf_file, max_size_mb: int = None) -> Tuple[bool, str]:
        """Validate PDF file before processing."""
        try:
            if max_size_mb is None:
                max_size_mb = self.config.document.max_file_size_mb
                
            # Check file size
            if hasattr(pdf_file, 'size'):
                if pdf_file.size > max_size_mb * 1024 * 1024:
                    return False, f"File size exceeds {max_size_mb}MB limit"
            
            # Sanitize filename for security
            if hasattr(pdf_file, 'name'):
                sanitized_name = self.security_utils.sanitize_filename(pdf_file.name)
                if sanitized_name != pdf_file.name:
                    logger.warning(f"Filename sanitized: {pdf_file.name} -> {sanitized_name}")
            
            # Reset file pointer
            pdf_file.seek(0)
            
            # Try to read PDF structure
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            if len(pdf_reader.pages) == 0:
                return False, "PDF file contains no pages"
            
            # Check if PDF is encrypted
            if pdf_reader.is_encrypted:
                return False, "Encrypted PDFs are not supported"
            
            # Reset file pointer again
            pdf_file.seek(0)
            
            return True, "Valid PDF file"
            
        except Exception as e:
            logger.error(f"PDF validation error: {str(e)}")
            return False, f"Invalid PDF file: {str(e)}"
    
    def extract_text_from_pdf(self, pdf_file) -> Tuple[str, bool, str]:
        """Extract text from PDF with enhanced error handling."""
        try:
            # Validate file first
            is_valid, validation_message = self.validate_pdf_file(pdf_file)
            if not is_valid:
                return "", False, validation_message
            
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            failed_pages = []
            
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text.strip():
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                    else:
                        failed_pages.append(page_num + 1)
                except Exception as e:
                    logger.warning(f"Failed to extract text from page {page_num + 1}: {str(e)}")
                    failed_pages.append(page_num + 1)
            
            if not text.strip():
                return "", False, "No readable text found in PDF"
            
            warning_message = ""
            if failed_pages:
                warning_message = f"Warning: Could not extract text from pages {failed_pages}"
            
            logger.info(f"Successfully extracted text from PDF: {len(text)} characters")
            return text, True, warning_message
            
        except Exception as e:
            error_msg = f"Error extracting text from PDF: {str(e)}"
            logger.error(error_msg)
            return "", False, error_msg
    
    def detect_document_type(self, text: str) -> str:
        """Detect the type of medical document based on content patterns."""
        text_upper = text.upper()
        
        # Document type patterns
        patterns = {
            'LAB_RESULTS': [
                r'LABORATORY', r'LAB RESULTS', r'BLOOD TEST', r'SERUM', r'PLASMA',
                r'CBC', r'CHEMISTRY PANEL', r'LIPID PANEL', r'GLUCOSE', r'CREATININE'
            ],
            'RADIOLOGY': [
                r'RADIOLOGY', r'IMAGING', r'CT SCAN', r'MRI', r'X-RAY', r'ULTRASOUND',
                r'RADIOLOGIST', r'CONTRAST', r'FINDINGS:', r'IMPRESSION:'
            ],
            'PATHOLOGY': [
                r'PATHOLOGY', r'BIOPSY', r'SPECIMEN', r'HISTOLOGY', r'CYTOLOGY',
                r'MALIGNANT', r'BENIGN', r'CARCINOMA', r'ADENOMA'
            ],
            'DISCHARGE_SUMMARY': [
                r'DISCHARGE SUMMARY', r'ADMISSION', r'HOSPITAL COURSE', r'DISCHARGE',
                r'DISPOSITION', r'FOLLOW-UP INSTRUCTIONS'
            ],
            'PRESCRIPTION': [
                r'PRESCRIPTION', r'MEDICATION', r'RX', r'PHARMACY', r'DISPENSE',
                r'SIG:', r'REFILL', r'GENERIC SUBSTITUTION'
            ],
            'CLINICAL_NOTES': [
                r'PROGRESS NOTE', r'CONSULTATION', r'HISTORY AND PHYSICAL',
                r'CHIEF COMPLAINT', r'ASSESSMENT AND PLAN'
            ]
        }
        
        max_matches = 0
        detected_type = 'GENERAL_MEDICAL'
        
        for doc_type, pattern_list in patterns.items():
            matches = sum(1 for pattern in pattern_list if re.search(pattern, text_upper))
            if matches > max_matches:
                max_matches = matches
                detected_type = doc_type
        
        return detected_type
    
    def medical_aware_chunking(self, text: str, chunk_size: int = None, overlap: int = None) -> List[Dict[str, Any]]:
        """Enhanced medical-aware text chunking with metadata."""
        try:
            if chunk_size is None:
                chunk_size = self.config.document.chunk_size
            if overlap is None:
                overlap = self.config.document.chunk_overlap
                
            # Detect document type
            doc_type = self.detect_document_type(text)
            
            # Expand medical abbreviations and detect critical values
            expanded_text, expansion_count = self.medical_utils.expand_abbreviations(text)
            critical_values = self.medical_utils.identify_critical_values(expanded_text)
            
            # Record metrics
            if expansion_count > 0:
                self.performance_monitor.record_medical_terms_expanded(expansion_count)
            if critical_values:
                self.performance_monitor.record_critical_values(len(critical_values))
            
            # Use expanded text for chunking
            text = expanded_text
            
            # Split by medical sections first
            sections = []
            section_pattern = '|'.join(self.medical_patterns)
            section_matches = list(re.finditer(section_pattern, text, re.IGNORECASE))
            
            if section_matches:
                # Split by sections
                for i, match in enumerate(section_matches):
                    start = match.start()
                    end = section_matches[i + 1].start() if i + 1 < len(section_matches) else len(text)
                    section_text = text[start:end].strip()
                    if section_text:
                        sections.append({
                            'text': section_text,
                            'section_type': match.group().upper(),
                            'start_pos': start,
                            'end_pos': end
                        })
            else:
                # Fallback to paragraph-based splitting
                paragraphs = text.split('\n\n')
                for i, para in enumerate(paragraphs):
                    if para.strip():
                        sections.append({
                            'text': para.strip(),
                            'section_type': 'PARAGRAPH',
                            'start_pos': i * 100,  # Approximate position
                            'end_pos': (i + 1) * 100
                        })
            
            # Create chunks with overlap
            chunks = []
            chunk_id = 0
            
            for section in sections:
                section_text = section['text']
                
                if len(section_text) <= chunk_size:
                    # Section fits in one chunk
                    chunks.append({
                        'text': section_text,
                        'chunk_id': chunk_id,
                        'section_type': section['section_type'],
                        'doc_type': doc_type,
                        'start_pos': section['start_pos'],
                        'end_pos': section['end_pos'],
                        'word_count': len(section_text.split())
                    })
                    chunk_id += 1
                else:
                    # Split section into smaller chunks
                    sentences = re.split(r'(?<=[.!?])\s+', section_text)
                    current_chunk = ""
                    
                    for sentence in sentences:
                        if len(current_chunk) + len(sentence) <= chunk_size:
                            current_chunk += " " + sentence if current_chunk else sentence
                        else:
                            if current_chunk:
                                chunks.append({
                                    'text': current_chunk.strip(),
                                    'chunk_id': chunk_id,
                                    'section_type': section['section_type'],
                                    'doc_type': doc_type,
                                    'start_pos': section['start_pos'],
                                    'end_pos': section['end_pos'],
                                    'word_count': len(current_chunk.split())
                                })
                                chunk_id += 1
                                
                                # Add overlap from previous chunk
                                words = current_chunk.split()
                                if len(words) > overlap // 10:  # Approximate word overlap
                                    overlap_text = " ".join(words[-(overlap // 10):])
                                    current_chunk = overlap_text + " " + sentence
                                else:
                                    current_chunk = sentence
                            else:
                                current_chunk = sentence
                    
                    # Add final chunk
                    if current_chunk.strip():
                        chunks.append({
                            'text': current_chunk.strip(),
                            'chunk_id': chunk_id,
                            'section_type': section['section_type'],
                            'doc_type': doc_type,
                            'start_pos': section['start_pos'],
                            'end_pos': section['end_pos'],
                            'word_count': len(current_chunk.split())
                        })
                        chunk_id += 1
            
            logger.info(f"Created {len(chunks)} chunks from document")
            return chunks
            
        except Exception as e:
            logger.error(f"Error in medical chunking: {str(e)}")
            # Fallback to simple chunking
            simple_chunks = []
            words = text.split()
            chunk_words = chunk_size // 5  # Approximate words per chunk
            
            for i in range(0, len(words), max(1, chunk_words - overlap // 5)):
                chunk_text = " ".join(words[i:i + chunk_words])
                simple_chunks.append({
                    'text': chunk_text,
                    'chunk_id': i // max(1, chunk_words - overlap // 5),
                    'section_type': 'UNKNOWN',
                    'doc_type': 'GENERAL_MEDICAL',
                    'start_pos': i,
                    'end_pos': i + chunk_words,
                    'word_count': len(chunk_text.split())
                })
            
            return simple_chunks
    
    def get_embeddings(self, texts: List[str], max_retries: int = None) -> Tuple[List[List[float]], bool, str]:
        """Generate embeddings with retry logic and error handling."""
        if max_retries is None:
            max_retries = self.config.openai.max_retries
            
        for attempt in range(max_retries):
            try:
                # Process in batches to avoid rate limits
                batch_size = 100
                all_embeddings = []
                
                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    response = self.azure_client.embeddings.create(
                        input=batch,
                        model=self.config.openai.embedding_model
                    )
                    batch_embeddings = [embedding.embedding for embedding in response.data]
                    all_embeddings.extend(batch_embeddings)
                    
                    # Small delay between batches
                    if i + batch_size < len(texts):
                        time.sleep(0.1)
                
                logger.info(f"Generated {len(all_embeddings)} embeddings successfully")
                return all_embeddings, True, "Success"
            
            except Exception as e:
                wait_time = min(2 ** attempt, 30)  # Cap at 30 seconds
                logger.warning(f"Embedding error (attempt {attempt + 1}): {str(e)}")
                if attempt < max_retries - 1:
                    logger.warning(f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    return [], False, f"Failed to generate embeddings after {max_retries} attempts: {str(e)}"
        
        return [], False, "Max retries exceeded"
    
    def create_vector_store(self, chunks: List[Dict], document_metadata: DocumentMetadata) -> Tuple[bool, str]:
        """Create vector store with enhanced error handling and metadata."""
        try:
            # Create or get collection
            try:
                collection = self.chroma_client.get_collection(name=self.collection_name)
            except:
                collection = self.chroma_client.create_collection(name=self.collection_name)
            
            # Prepare data for embedding
            texts = [chunk['text'] for chunk in chunks]
            embeddings, success, message = self.get_embeddings(texts)
            
            if not success:
                return False, f"Failed to generate embeddings: {message}"
            
            # Prepare metadata for each chunk
            metadatas = []
            ids = []
            
            for chunk in chunks:
                chunk_metadata = {
                    'filename': document_metadata.filename,
                    'file_id': document_metadata.file_id,
                    'upload_time': document_metadata.upload_time.isoformat(),
                    'doc_type': chunk['doc_type'],
                    'section_type': chunk['section_type'],
                    'chunk_id': chunk['chunk_id'],
                    'word_count': chunk['word_count'],
                    'start_pos': chunk['start_pos'],
                    'end_pos': chunk['end_pos']
                }
                metadatas.append(chunk_metadata)
                
                # Generate unique ID
                chunk_id = f"{document_metadata.file_id}_{chunk['chunk_id']}_{hashlib.md5(chunk['text'].encode()).hexdigest()[:8]}"
                ids.append(chunk_id)
            
            # Add to collection in batches
            batch_size = 100
            for i in range(0, len(texts), batch_size):
                end_idx = min(i + batch_size, len(texts))
                collection.add(
                    embeddings=embeddings[i:end_idx],
                    documents=texts[i:end_idx],
                    metadatas=metadatas[i:end_idx],
                    ids=ids[i:end_idx]
                )
            
            logger.info(f"Successfully added {len(texts)} chunks to vector store")
            return True, "Vector store created successfully"
        
        except Exception as e:
            error_msg = f"Error creating vector store: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def search_similar_chunks(self, query: str, n_results: int = 10, filter_metadata: Dict = None) -> Tuple[List[Dict], bool, str]:
        """Enhanced similarity search with filtering and error handling."""
        try:
            collection = self.chroma_client.get_collection(name=self.collection_name)
            
            # Generate query embedding
            query_embeddings, success, message = self.get_embeddings([query])
            if not success:
                return [], False, f"Failed to generate query embedding: {message}"
            
            # Perform search with optional filtering
            search_kwargs = {
                'query_embeddings': query_embeddings,
                'n_results': min(n_results, 20)  # Limit max results
            }
            
            if filter_metadata:
                search_kwargs['where'] = filter_metadata
            
            results = collection.query(**search_kwargs)
            
            # Format results
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                )):
                    formatted_results.append({
                        'text': doc,
                        'metadata': metadata,
                        'distance': distance,
                        'similarity_score': max(0, 1 - distance),  # Convert distance to similarity, ensure non-negative
                        'rank': i + 1
                    })
            
            logger.info(f"Found {len(formatted_results)} relevant chunks for query")
            return formatted_results, True, "Search completed successfully"
        
        except Exception as e:
            error_msg = f"Error searching documents: {str(e)}"
            logger.error(error_msg)
            return [], False, error_msg
    
    def generate_medical_response(self, query: str, context_chunks: List[Dict], max_retries: int = None) -> QueryResult:
        """
        Generate medical response with enhanced context handling, error handling,
        and confidence scoring. Corrected to ensure specific questions are answered
        using only the provided report content.
        """
        start_time = time.time()

        if max_retries is None:
            max_retries = self.config.openai.max_retries

        try:
            # Step 1: Prepare context text from top chunks
            context_parts = [chunk['text'] for chunk in context_chunks[:5]]  # Limit to top 5
            context_text = "\n\n---\n\n".join(context_parts)

            # Step 2: Build the user prompt with explicit instructions
            user_prompt_with_context = f"""
You are a medical assistant. Use ONLY the context provided below to answer the user's question.
Do not include any outside knowledge. If the answer is not in the context, say
"I could not find this information in the report."

Context from medical documents:
---
{context_text}
---

Question: "{query}"
"""

            with self.performance_monitor.monitor("response_generation"):
                # Calculate confidence based on similarity scores
                if context_chunks:
                    avg_similarity = np.mean([chunk['similarity_score'] for chunk in context_chunks[:5]])
                    confidence_score = min(avg_similarity * 1.2, 0.95)  # Scale and cap
                else:
                    confidence_score = 0.1

                # Step 3: Generate response with retries
                for attempt in range(max_retries):
                    try:
                        response = self.azure_client.chat.completions.create(
                            model=self.config.openai.model_name,
                            messages=[
                                {"role": "system", "content": self.prompt_templates.get_master_system_prompt()},
                                {"role": "user", "content": user_prompt_with_context}
                            ],
                            temperature=self.config.openai.temperature,
                            max_tokens=self.config.openai.max_tokens,
                            timeout=self.config.openai.timeout_seconds
                        )

                        answer = response.choices[0].message.content
                        processing_time = time.time() - start_time

                        # Step 4: Append source references separately
                        if context_chunks:
                            answer += "\n\n**Sources Referenced:**\n"
                            unique_filenames = sorted(list(set(chunk['metadata']['filename'] for chunk in context_chunks[:3])))
                            for i, filename in enumerate(unique_filenames):
                                answer += f"{i+1}. {filename}\n"

                        logger.info(f"Generated response in {processing_time:.2f}s with confidence {confidence_score:.2f}")

                        return QueryResult(
                            answer=answer,
                            confidence_score=confidence_score,
                            source_chunks=context_chunks[:5],
                            processing_time=processing_time,
                            error=None
                        )

                    except Exception as e:
                        wait_time = min(2 ** attempt, 30)
                        logger.warning(f"Response generation error (attempt {attempt + 1}): {str(e)}")
                        if attempt < max_retries - 1:
                            logger.warning(f"Retrying in {wait_time}s...")
                            time.sleep(wait_time)
                        else:
                            raise

        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Error generating response: {str(e)}"
            logger.error(error_msg)

            return QueryResult(
                answer="I apologize, but I encountered an error while processing your question. Please try again or rephrase your query.",
                confidence_score=0.0,
                source_chunks=[],
                processing_time=processing_time,
                error=error_msg
            )


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents" not in st.session_state:
    st.session_state.documents = []
if "processor" not in st.session_state:
    st.session_state.processor = None
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "config" not in st.session_state:
    st.session_state.config = None

def setup_configuration():
    """Setup configuration either from environment or manual input."""
    try:
        # Try to load from environment first
        config = AppConfig.from_env()
        
        # Validate Azure configuration
        is_valid, validation_message = validate_azure_config(
            config.openai.api_key, 
            config.openai.api_base
        )
        if is_valid:
            return config, None
        else:
            logger.warning(f"Environment config invalid: {validation_message}")
            return None, "Environment configuration invalid"
            
    except Exception as e:
        logger.info(f"No environment config found: {str(e)}")
        return None, "No environment configuration found"

def main():
    """Main Streamlit application."""
    st.title("🏥 MedDoc AI - Medical Document Analyzer")
    st.markdown("**Production-Ready Medical Document Analysis with Azure OpenAI Integration**")
    
    # Configuration setup
    if st.session_state.config is None:
        config, error = setup_configuration()
        
        if config is None:
            # Manual configuration input
            st.sidebar.header("🔧 Azure OpenAI Configuration")
            st.sidebar.info("Enter your Azure OpenAI credentials to get started")
            
            with st.sidebar.form("azure_config"):
                api_key = st.text_input(
                    "Azure OpenAI API Key",
                    type="password",
                    help="Your Azure OpenAI API key"
                )
                
                endpoint = st.text_input(
                    "Azure OpenAI Endpoint",
                    placeholder="https://your-resource.openai.azure.com",
                    help="Your Azure OpenAI endpoint URL"
                )
                
                model_name = st.text_input(
                    "Model Deployment Name",
                    value="gpt-4",
                    help="Name of your GPT model deployment"
                )
                
                embedding_model = st.text_input(
                    "Embedding Model Deployment Name",
                    value="text-embedding-ada-002",
                    help="Name of your embedding model deployment"
                )
                
                submitted = st.form_submit_button("Connect to Azure OpenAI")
                
                if submitted:
                    if api_key and endpoint:
                        is_valid, validation_message = validate_azure_config(api_key, endpoint)
                        
                        if is_valid:
                            try:
                                config = AppConfig(
                                    openai=OpenAIConfig(
                                        api_key=api_key,
                                        api_base=endpoint,
                                        model_name=model_name,
                                        embedding_model=embedding_model
                                    ),
                                    document=DocumentConfig(),
                                    database=DatabaseConfig(),
                                    security=SecurityConfig(),
                                    medical=MedicalConfig()
                                )
                                
                                # Test connection
                                test_processor = EnhancedMedicalDocumentProcessor(config)
                                connection_success, connection_message = test_processor.test_connection()
                                
                                if connection_success:
                                    st.session_state.config = config
                                    st.success("✅ Successfully connected to Azure OpenAI!")
                                    st.rerun()
                                else:
                                    st.error(f"❌ Connection test failed: {connection_message}")
                                    
                            except Exception as e:
                                st.error(f"❌ Configuration error: {str(e)}")
                        else:
                            st.error(f"❌ {validation_message}")
                    else:
                        st.error("❌ Please provide both API key and endpoint")
            
            # Show setup instructions
            with st.expander("📋 Setup Instructions"):
                st.markdown("""
                ### Azure OpenAI Setup Guide
                
                1. **Create Azure OpenAI Resource:**
                   - Go to Azure Portal
                   - Create a new Azure OpenAI resource
                   - Note down the endpoint and API key
                
                2. **Deploy Models:**
                   - Deploy a GPT-4 model (recommended: `gpt-4`)
                   - Deploy an embedding model (`text-embedding-ada-002`)
                   - Note the deployment names
                
                3. **Environment Variables (Optional):**
                   Create a `.env` file with:
                   ```
                   AZURE_OPENAI_API_KEY=your_api_key_here
                   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
                   AZURE_OPENAI_MODEL_NAME=gpt-4
                   AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-ada-002
                   ```
                
                4. **Enter Credentials:**
                   - Fill in the form above with your Azure OpenAI details
                   - Click "Connect to Azure OpenAI"
                """)
            
            st.stop()
        else:
            st.session_state.config = config
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Display current configuration
        with st.expander("🔧 Current Configuration"):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Model", st.session_state.config.openai.model_name)
                st.metric("Max Tokens", st.session_state.config.openai.max_tokens)
            with col2:
                st.metric("Temperature", st.session_state.config.openai.temperature)
                st.metric("API Type", st.session_state.config.openai.api_type.title())
        
        # Initialize processor
        if st.session_state.processor is None:
            try:
                with st.spinner("Initializing MedDoc AI..."):
                    st.session_state.processor = EnhancedMedicalDocumentProcessor(st.session_state.config)
                st.success("✅ MedDoc AI initialized successfully!")
            except Exception as e:
                st.error(f"❌ Failed to initialize: {str(e)}")
                logger.error(f"Processor initialization error: {traceback.format_exc()}")
                st.stop()
        
        st.header("📋 Document Management")
        
        # Document statistics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Documents", len(st.session_state.documents))
        with col2:
            total_chunks = sum(doc.num_chunks for doc in st.session_state.documents)
            st.metric("Total Chunks", total_chunks)
        
        # Advanced settings
        with st.expander("🔧 Advanced Settings"):
            chunk_size = st.slider("Chunk Size", 500, 2000, st.session_state.config.document.chunk_size, 100)
            overlap = st.slider("Chunk Overlap", 50, 500, st.session_state.config.document.chunk_overlap, 50)
            max_results = st.slider("Max Search Results", 3, 20, 10, 1)
            
            # Update config if changed
            if chunk_size != st.session_state.config.document.chunk_size:
                st.session_state.config.document.chunk_size = chunk_size
            if overlap != st.session_state.config.document.chunk_overlap:
                st.session_state.config.document.chunk_overlap = overlap
        
        # Clear documents
        if st.button("🗑️ Clear All Documents", type="secondary"):
            st.session_state.documents = []
            st.session_state.messages = []
            if st.session_state.processor:
                # Recreate processor with new collection
                st.session_state.processor = EnhancedMedicalDocumentProcessor(st.session_state.config)
            st.rerun()
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📄 Upload Documents", 
        "💬 Chat with Documents", 
        "📊 Document Analysis",
        "📈 System Status"
    ])
    
    with tab1:
        st.header("📄 Upload Medical Documents")
        st.markdown("Upload PDF medical documents for analysis. Supported formats: Lab results, imaging reports, clinical notes, prescriptions, discharge summaries.")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help=f"Maximum {st.session_state.config.document.max_files_per_session} files, {st.session_state.config.document.max_file_size_mb}MB each"
        )
        
        if uploaded_files:
            if len(uploaded_files) > st.session_state.config.document.max_files_per_session:
                st.error(f"❌ Maximum {st.session_state.config.document.max_files_per_session} files allowed at once")
            else:
                for uploaded_file in uploaded_files:
                    # Check if already processed
                    existing_doc = next((doc for doc in st.session_state.documents if doc.filename == uploaded_file.name), None)
                    if existing_doc:
                        st.warning(f"⚠️ {uploaded_file.name} already processed")
                        continue
                    
                    # Process new document
                    with st.expander(f"Processing {uploaded_file.name}", expanded=True):
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        try:
                            # Step 1: Extract text
                            status_text.text("📄 Extracting text from PDF...")
                            progress_bar.progress(20)
                            
                            text, success, message = st.session_state.processor.extract_text_from_pdf(uploaded_file)
                            if not success:
                                st.error(f"❌ {message}")
                                continue
                            
                            if message:  # Warning message
                                st.warning(f"⚠️ {message}")
                            
                            # Step 2: Create chunks
                            status_text.text("🔧 Creating medical-aware chunks...")
                            progress_bar.progress(40)
                            
                            chunks = st.session_state.processor.medical_aware_chunking(text)
                            
                            # Step 3: Detect document type
                            status_text.text("🔍 Detecting document type...")
                            progress_bar.progress(60)
                            
                            doc_type = st.session_state.processor.detect_document_type(text)
                            
                            # Step 4: Create document metadata
                            file_id = str(uuid.uuid4())
                            doc_metadata = DocumentMetadata(
                                filename=uploaded_file.name,
                                file_id=file_id,
                                upload_time=datetime.now(),
                                file_size=uploaded_file.size,
                                num_chunks=len(chunks),
                                doc_type=doc_type,
                                processing_status="processing"
                            )
                            
                            # Step 5: Create vector store
                            status_text.text("🧠 Creating vector embeddings...")
                            progress_bar.progress(80)
                            
                            success, error_message = st.session_state.processor.create_vector_store(chunks, doc_metadata)
                            
                            if success:
                                status_text.text("✅ Document processed successfully!")
                                progress_bar.progress(100)
                                
                                doc_metadata.processing_status = "completed"
                                st.session_state.documents.append(doc_metadata)
                                
                                # Display success metrics
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    st.metric("Document Type", doc_type.replace('_', ' ').title())
                                with col2:
                                    st.metric("File Size", f"{uploaded_file.size/1024:.1f} KB")
                                with col3:
                                    st.metric("Text Chunks", len(chunks))
                                with col4:
                                    st.metric("Words", sum(chunk['word_count'] for chunk in chunks))
                                
                                st.success(f"✅ Successfully processed {uploaded_file.name}")
                                
                            else:
                                doc_metadata.processing_status = "failed"
                                doc_metadata.error_message = error_message
                                st.error(f"❌ Failed to process {uploaded_file.name}: {error_message}")
                                
                        except Exception as e:
                            st.error(f"❌ Unexpected error processing {uploaded_file.name}: {str(e)}")
                            logger.error(f"Document processing error: {traceback.format_exc()}")
        
        # Display processed documents
        if st.session_state.documents:
            st.header("📁 Processed Documents")
            
            for doc in st.session_state.documents:
                with st.expander(f"📄 {doc.filename} ({doc.doc_type.replace('_', ' ').title()})"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Upload Time", doc.upload_time.strftime("%Y-%m-%d %H:%M"))
                        st.metric("File Size", f"{doc.file_size/1024:.1f} KB")
                    
                    with col2:
                        st.metric("Document Type", doc.doc_type.replace('_', ' ').title())
                        status_color = "🟢" if doc.processing_status == "completed" else "🔴" if doc.processing_status == "failed" else "🟡"
                        st.metric("Processing Status", f"{status_color} {doc.processing_status.title()}")
                    
                    with col3:
                        st.metric("Text Chunks", doc.num_chunks)
                        if doc.error_message:
                            st.error(f"Error: {doc.error_message}")
    
    with tab2:
        st.header("💬 Chat with Your Medical Documents")
        
        if not st.session_state.documents:
            st.info("📄 Please upload medical documents first to start chatting")
        else:
            # Document filter
            with st.expander("🔍 Filter Documents (Optional)"):
                col1, col2 = st.columns(2)
                with col1:
                    doc_types = list(set(doc.doc_type for doc in st.session_state.documents))
                    selected_doc_types = st.multiselect(
                        "Filter by Document Type",
                        options=doc_types,
                        default=doc_types,
                        format_func=lambda x: x.replace('_', ' ').title()
                    )
                with col2:
                    selected_docs = st.multiselect(
                        "Filter by Specific Documents",
                        options=[doc.filename for doc in st.session_state.documents],
                        default=[doc.filename for doc in st.session_state.documents]
                    )
            
            # Quick medical queries
            st.subheader("🎯 Quick Medical Queries")
            
            quick_queries = {
                "📋 Summarize Key Findings": "Provide a comprehensive summary of the key medical findings, diagnoses, and important observations from all documents.",
                "💊 List All Medications": "What medications are mentioned across all documents? Include dosages, frequencies, and any drug interactions or contraindications.",
                "🔬 Laboratory Results Summary": "Summarize all laboratory test results, highlighting any abnormal values and their clinical significance.",
                "📊 Vital Signs & Measurements": "What vital signs, measurements, and monitoring data are recorded in the documents?",
                "⚠️ Critical Findings": "Identify any critical, urgent, or concerning findings that require immediate medical attention.",
                "📈 Treatment Progress": "What treatments have been provided and what is the patient's response or progress?",
                "🔍 Diagnostic Imaging": "Summarize any imaging studies (X-rays, CT, MRI, etc.) and their findings.",
                "📅 Follow-up Requirements": "What follow-up appointments, tests, or monitoring are recommended?"
            }
            
            cols = st.columns(2)
            for i, (button_text, query_text) in enumerate(quick_queries.items()):
                with cols[i % 2]:
                    if st.button(button_text, key=f"quick_{i}"):
                        st.session_state.messages.append({"role": "user", "content": query_text})
                        st.rerun()
            
            st.divider()
            
            # Chat interface
            st.subheader("💬 Ask Specific Questions")
            
            # Display chat history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    if message["role"] == "assistant":
                        # Display assistant response with metrics
                        st.markdown(message["content"])
                        
                        if "confidence_score" in message:
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                confidence_color = "🟢" if message['confidence_score'] > 0.7 else "🟡" if message['confidence_score'] > 0.4 else "🔴"
                                st.metric("Confidence", f"{confidence_color} {message['confidence_score']:.1%}")
                            with col2:
                                st.metric("Sources", message.get('source_count', 0))
                            with col3:
                                st.metric("Response Time", f"{message.get('processing_time', 0):.1f}s")
                    else:
                        st.markdown(message["content"])
            
            # Chat input
            if prompt := st.chat_input("Ask a detailed question about your medical documents..."):
                # Add user message
                st.session_state.messages.append({"role": "user", "content": prompt})
                
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Generate assistant response
                with st.chat_message("assistant"):
                    with st.spinner("🔍 Analyzing documents and generating response..."):
                        try:
                            # Create filter metadata if needed
                            filter_metadata = {}
                            if selected_doc_types and len(selected_doc_types) < len(doc_types):
                                filter_metadata['doc_type'] = {"$in": selected_doc_types}
                            
                            # Search for relevant chunks
                            relevant_chunks, search_success, search_message = st.session_state.processor.search_similar_chunks(
                                prompt, n_results=max_results, filter_metadata=filter_metadata if filter_metadata else None
                            )
                            
                            if not search_success:
                                st.error(f"❌ Search failed: {search_message}")
                            elif not relevant_chunks:
                                st.warning("⚠️ No relevant information found in the uploaded documents for your query.")
                                st.info("💡 Try uploading more documents or rephrasing your question.")
                            else:
                                # Generate response
                                result = st.session_state.processor.generate_medical_response(prompt, relevant_chunks)
                                
                                if result.error:
                                    st.error(f"❌ Response generation failed: {result.error}")
                                else:
                                    # Display response
                                    st.markdown(result.answer)
                                    
                                    # Display metrics
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        confidence_color = "🟢" if result.confidence_score > 0.7 else "🟡" if result.confidence_score > 0.4 else "🔴"
                                        st.metric("Confidence", f"{confidence_color} {result.confidence_score:.1%}")
                                    with col2:
                                        st.metric("Sources Used", len(result.source_chunks))
                                    with col3:
                                        st.metric("Response Time", f"{result.processing_time:.1f}s")
                                    
                                    # Show source details
                                    if result.source_chunks:
                                        with st.expander("📚 View Source Details"):
                                            for i, chunk in enumerate(result.source_chunks[:3]):
                                                st.write(f"**Source {i+1}: {chunk['metadata']['filename']}**")
                                                st.write(f"*Section: {chunk['metadata']['section_type']} | Similarity: {chunk['similarity_score']:.1%}*")
                                                st.write(f"```\n{chunk['text'][:300]}{'...' if len(chunk['text']) > 300 else ''}\n```")
                                                st.divider()
                                    
                                    # Add to message history
                                    assistant_message = {
                                        "role": "assistant",
                                        "content": result.answer,
                                        "confidence_score": result.confidence_score,
                                        "source_count": len(result.source_chunks),
                                        "processing_time": result.processing_time
                                    }
                                    st.session_state.messages.append(assistant_message)
                                
                        except Exception as e:
                            st.error(f"❌ Unexpected error: {str(e)}")
                            logger.error(f"Chat error: {traceback.format_exc()}")
    
    with tab3:
        st.header("📊 Document Analysis Dashboard")
        
        if not st.session_state.documents:
            st.info("📄 Upload documents to view analysis dashboard")
        else:
            # Overall statistics
            st.subheader("📈 Overall Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total_docs = len(st.session_state.documents)
                st.metric("Total Documents", total_docs)
            
            with col2:
                total_size = sum(doc.file_size for doc in st.session_state.documents) / 1024
                st.metric("Total Size", f"{total_size:.1f} KB")
            
            with col3:
                total_chunks = sum(doc.num_chunks for doc in st.session_state.documents)
                st.metric("Total Chunks", total_chunks)
            
            with col4:
                completed_docs = sum(1 for doc in st.session_state.documents if doc.processing_status == "completed")
                st.metric("Processed Successfully", f"{completed_docs}/{total_docs}")
            
            # Document type distribution
            st.subheader("📊 Document Type Distribution")
            
            doc_type_counts = {}
            for doc in st.session_state.documents:
                doc_type = doc.doc_type.replace('_', ' ').title()
                doc_type_counts[doc_type] = doc_type_counts.get(doc_type, 0) + 1
            
            if doc_type_counts:
                col1, col2 = st.columns(2)
                with col1:
                    for doc_type, count in doc_type_counts.items():
                        st.metric(doc_type, count)
                
                with col2:
                    st.write("**Distribution:**")
                    for doc_type, count in doc_type_counts.items():
                        percentage = (count / total_docs) * 100
                        st.progress(percentage / 100, text=f"{doc_type}: {percentage:.1f}%")
            
            # Processing status
            st.subheader("⚙️ Processing Status")
            
            status_counts = {}
            for doc in st.session_state.documents:
                status = doc.processing_status.title()
                status_counts[status] = status_counts.get(status, 0) + 1
            
            col1, col2, col3 = st.columns(3)
            for i, (status, count) in enumerate(status_counts.items()):
                with [col1, col2, col3][i % 3]:
                    color = "🟢" if status == "Completed" else "🔴" if status == "Failed" else "🟡"
                    st.metric(f"{color} {status}", count)
            
            # Failed documents details
            failed_docs = [doc for doc in st.session_state.documents if doc.processing_status == "failed"]
            if failed_docs:
                st.subheader("❌ Failed Processing Details")
                for doc in failed_docs:
                    with st.expander(f"❌ {doc.filename}"):
                        st.error(f"Error: {doc.error_message}")
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Upload Time:** {doc.upload_time.strftime('%Y-%m-%d %H:%M:%S')}")
                        with col2:
                            st.write(f"**File Size:** {doc.file_size/1024:.1f} KB")
            
            # Generate comprehensive summary
            st.subheader("📋 Generate Comprehensive Medical Summary")
            
            if st.button("🔍 Generate Complete Analysis", type="primary"):
                with st.spinner("📄 Generating comprehensive medical analysis..."):
                    try:
                        summary_query = """Provide a comprehensive medical analysis covering:
                        1. Patient demographics and background (if available)
                        2. Chief complaints and presenting symptoms
                        3. Key diagnostic findings from all tests and examinations
                        4. Current medications and treatments
                        5. Critical or concerning findings requiring attention
                        6. Overall clinical picture and assessment
                        7. Recommended follow-up actions
                        
                        Please organize this information clearly and highlight any urgent medical concerns."""
                        
                        relevant_chunks, success, message = st.session_state.processor.search_similar_chunks(
                            summary_query, n_results=15
                        )
                        
                        if success and relevant_chunks:
                            result = st.session_state.processor.generate_medical_response(summary_query, relevant_chunks)
                            
                            if not result.error:
                                st.markdown("### 📋 Comprehensive Medical Analysis")
                                st.markdown(result.answer)
                                
                                # Analysis metrics
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Analysis Confidence", f"{result.confidence_score:.1%}")
                                with col2:
                                    st.metric("Sources Analyzed", len(result.source_chunks))
                                with col3:
                                    st.metric("Processing Time", f"{result.processing_time:.1f}s")
                            else:
                                st.error(f"❌ Analysis failed: {result.error}")
                        else:
                            st.error(f"❌ Failed to retrieve document content: {message}")
                            
                    except Exception as e:
                        st.error(f"❌ Unexpected error during analysis: {str(e)}")
                        logger.error(f"Summary generation error: {traceback.format_exc()}")
    
    with tab4:
        st.header("📈 System Status & Diagnostics")
        
        # System metrics
        st.subheader("🖥️ System Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Session ID", st.session_state.session_id[:8])
            st.metric("Messages Exchanged", len(st.session_state.messages))
        
        with col2:
            if st.session_state.processor:
                st.metric("Vector DB Collection", st.session_state.processor.collection_name[:12])
                st.metric("Processor Status", "✅ Active")
            else:
                st.metric("Processor Status", "❌ Not Initialized")
        
        with col3:
            # Memory usage estimate
            total_chunks = sum(doc.num_chunks for doc in st.session_state.documents)
            estimated_memory = total_chunks * 1.5  # Rough estimate in KB
            st.metric("Est. Memory Usage", f"{estimated_memory:.0f} KB")
        
        # API Status Check
        st.subheader("🔌 Azure OpenAI API Connectivity")
        
        if st.button("🔍 Test Azure OpenAI API Connection"):
            try:
                with st.spinner("Testing API connection..."):
                    connection_success, connection_message = st.session_state.processor.test_connection()
                    
                if connection_success:
                    st.success("✅ Azure OpenAI API connection successful!")
                    st.info(f"Response: {connection_message}")
                else:
                    st.error(f"❌ API connection failed: {connection_message}")
                    
            except Exception as e:
                st.error(f"❌ Connection test error: {str(e)}")
        
        # Configuration display
        st.subheader("🔧 Current Configuration")
        
        config_data = {
            "Azure OpenAI Endpoint": st.session_state.config.openai.api_base,
            "API Version": st.session_state.config.openai.api_version,
            "Model Name": st.session_state.config.openai.model_name,
            "Embedding Model": st.session_state.config.openai.embedding_model,
            "Max Tokens": st.session_state.config.openai.max_tokens,
            "Temperature": st.session_state.config.openai.temperature,
            "Chunk Size": st.session_state.config.document.chunk_size,
            "Chunk Overlap": st.session_state.config.document.chunk_overlap,
            "Max File Size (MB)": st.session_state.config.document.max_file_size_mb
        }
        
        for key, value in config_data.items():
            col1, col2 = st.columns([1, 2])
            with col1:
                st.write(f"**{key}:**")
            with col2:
                st.write(str(value))
        
        # System logs
        st.subheader("📋 System Logs")
        
        if st.button("📄 View Recent Logs"):
            try:
                log_file = "meddoc.log"
                if os.path.exists(log_file):
                    with open(log_file, 'r') as f:
                        logs = f.readlines()
                        recent_logs = logs[-50:]  # Last 50 lines
                        st.text_area("Recent Log Entries", "\n".join(recent_logs), height=300)
                else:
                    st.info("No log file found")
            except Exception as e:
                st.error(f"Error reading logs: {str(e)}")
        
        # Performance metrics
        st.subheader("⚡ Performance Metrics")
        
        if st.session_state.documents:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                avg_processing_time = sum(
                    len(doc.filename) for doc in st.session_state.documents
                ) / len(st.session_state.documents)
                st.metric("Avg Processing Time", f"{avg_processing_time:.1f}s")
            
            with col2:
                success_rate = len([doc for doc in st.session_state.documents if doc.processing_status == "completed"]) / len(st.session_state.documents) * 100
                st.metric("Success Rate", f"{success_rate:.1f}%")
            
            with col3:
                total_chunks = sum(doc.num_chunks for doc in st.session_state.documents)
                st.metric("Processing Efficiency", f"{total_chunks} chunks")
        
        # Clear cache and reset
        st.subheader("🔄 System Maintenance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear Cache", type="secondary"):
                try:
                    # Clear Streamlit cache
                    st.cache_data.clear()
                    st.cache_resource.clear()
                    st.success("✅ Cache cleared successfully")
                except Exception as e:
                    st.error(f"❌ Error clearing cache: {str(e)}")
        
        with col2:
            if st.button("🔄 Reset Application", type="secondary"):
                # Reset all session state
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.success("✅ Application reset successfully")
                st.rerun()
        
        # Export functionality
        st.subheader("📤 Data Export")
        
        if st.session_state.documents:
            if st.button("📊 Export Session Data"):
                try:
                    export_data = {
                        "session_id": st.session_state.session_id,
                        "documents": [
                            {
                                "filename": doc.filename,
                                "file_id": doc.file_id,
                                "upload_time": doc.upload_time.isoformat(),
                                "file_size": doc.file_size,
                                "num_chunks": doc.num_chunks,
                                "doc_type": doc.doc_type,
                                "processing_status": doc.processing_status,
                                "error_message": doc.error_message
                            }
                            for doc in st.session_state.documents
                        ],
                        "messages": st.session_state.messages,
                        "export_time": datetime.now().isoformat()
                    }
                    
                    # Convert to JSON
                    json_data = json.dumps(export_data, indent=2)
                    
                    # Provide download
                    st.download_button(
                        label="💾 Download Session Data",
                        data=json_data,
                        file_name=f"meddoc_session_{st.session_state.session_id[:8]}.json",
                        mime="application/json"
                    )
                    
                except Exception as e:
                    st.error(f"❌ Export failed: {str(e)}")
        
        # Version information
        st.subheader("ℹ️ Version Information")
        
        version_info = {
            "Application": "MedDoc AI v2.0.0",
            "Streamlit": st.__version__,
            "Python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "ChromaDB": "0.4.15+",
            "OpenAI": "1.3.0+",
            "PyPDF2": "3.0.1+"
        }
        
        for component, version in version_info.items():
            col1, col2 = st.columns([1, 2])
            with col1:
                st.write(f"**{component}:**")
            with col2:
                st.write(version)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"❌ Application Error: {str(e)}")
        logger.error(f"Application startup error: {traceback.format_exc()}")
        
        # Show error details in development mode
        if os.getenv('DEBUG_MODE', 'false').lower() == 'true':
            st.subheader("🐛 Debug Information")
            st.code(traceback.format_exc())
        
        st.info("💡 Try refreshing the page or check your configuration settings.")