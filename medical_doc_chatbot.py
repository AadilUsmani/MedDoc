# MedDoc AI - Enhanced Medical Document Analyzer with Chatbot UI
# Hybrid RAG implementation with simple chatbot interface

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
    page_title="MedDoc AI Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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

class HybridMedicalDocumentProcessor:
    """Enhanced medical document processor with hybrid RAG implementation."""
    
    def __init__(self, config: AppConfig):
        """Initialize the hybrid medical document processor."""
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
            
            logger.info("HybridMedicalDocumentProcessor initialized successfully with Azure OpenAI")
            
        except Exception as e:
            logger.error(f"Failed to initialize HybridMedicalDocumentProcessor: {str(e)}")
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
    
    def generate_hybrid_medical_response(self, query: str, context_chunks: List[Dict], max_retries: int = None) -> QueryResult:
        """
        Generate medical response with HYBRID RAG approach - combines document knowledge with LLM intelligence.
        This allows the AI to provide comprehensive answers using both document content and medical knowledge.
        """
        start_time = time.time()

        if max_retries is None:
            max_retries = self.config.openai.max_retries

        try:
            # Step 1: Prepare context text from top chunks
            context_parts = [chunk['text'] for chunk in context_chunks[:5]]  # Limit to top 5
            context_text = "\n\n---\n\n".join(context_parts)

            # Step 2: Build the HYBRID prompt - allows both document and general medical knowledge
            if context_text.strip():
                user_prompt_with_context = f"""
You are a medical assistant with comprehensive medical knowledge. Answer the user's question using:

1. **PRIMARY SOURCE**: The provided medical document context below
2. **SUPPLEMENTARY KNOWLEDGE**: Your medical expertise to provide complete, helpful answers

**Medical Document Context:**
---
{context_text}
---

**User Question:** "{query}"

**Instructions:**
- If the document context directly answers the question, prioritize that information
- If the document context is incomplete or doesn't fully address the question, supplement with your medical knowledge
- Always indicate when you're using information from the documents vs. general medical knowledge
- Provide comprehensive, medically accurate responses
- Include relevant medical context and explanations
- Highlight any critical findings or concerns from the documents
"""
            else:
                # No document context available - use general medical knowledge
                user_prompt_with_context = f"""
You are a medical assistant with comprehensive medical knowledge. The user has asked a medical question, but no relevant document context is available.

**User Question:** "{query}"

**Instructions:**
- Provide a comprehensive, medically accurate response using your medical knowledge
- Include relevant medical context and explanations
- Mention that this response is based on general medical knowledge, not specific patient documents
- Recommend consulting healthcare professionals for personalized medical advice
"""

            with self.performance_monitor.monitor("hybrid_response_generation"):
                # Calculate confidence based on similarity scores and context availability
                if context_chunks:
                    avg_similarity = np.mean([chunk['similarity_score'] for chunk in context_chunks[:5]])
                    # Higher confidence when we have good document context
                    confidence_score = min(avg_similarity * 1.3, 0.95)  # Scale and cap
                else:
                    # Lower confidence when relying only on general knowledge
                    confidence_score = 0.6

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

                        # Step 4: Add source information
                        if context_chunks:
                            answer += "\n\n**📚 Information Sources:**\n"
                            answer += "• Document analysis combined with medical knowledge\n"
                            unique_filenames = sorted(list(set(chunk['metadata']['filename'] for chunk in context_chunks[:3])))
                            for i, filename in enumerate(unique_filenames):
                                answer += f"• Document: {filename}\n"
                        else:
                            answer += "\n\n**📚 Information Source:**\n"
                            answer += "• General medical knowledge (no specific documents analyzed)\n"
                            answer += "• Please consult healthcare professionals for personalized advice\n"

                        logger.info(f"Generated hybrid response in {processing_time:.2f}s with confidence {confidence_score:.2f}")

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
            error_msg = f"Error generating hybrid response: {str(e)}"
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
if "upload_success_message" not in st.session_state:
    st.session_state.upload_success_message = ""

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

def process_uploaded_file(uploaded_file, processor):
    """Process a single uploaded file and return success status and message."""
    try:
        # Check if already processed
        existing_doc = next((doc for doc in st.session_state.documents if doc.filename == uploaded_file.name), None)
        if existing_doc:
            return False, f"{uploaded_file.name} already processed"
        
        # Step 1: Extract text
        text, success, message = processor.extract_text_from_pdf(uploaded_file)
        if not success:
            return False, f"Failed to extract text: {message}"
        
        # Step 2: Create chunks
        chunks = processor.medical_aware_chunking(text)
        
        # Step 3: Detect document type
        doc_type = processor.detect_document_type(text)
        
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
        success, error_message = processor.create_vector_store(chunks, doc_metadata)
        
        if success:
            doc_metadata.processing_status = "completed"
            st.session_state.documents.append(doc_metadata)
            return True, f"Successfully processed {uploaded_file.name}"
        else:
            doc_metadata.processing_status = "failed"
            doc_metadata.error_message = error_message
            return False, f"Failed to process {uploaded_file.name}: {error_message}"
            
    except Exception as e:
        logger.error(f"Error processing file {uploaded_file.name}: {str(e)}")
        return False, f"Error processing {uploaded_file.name}: {str(e)}"

def main():
    """Main Streamlit chatbot application."""
    st.title("🏥 MedDoc AI - Medical Document Chatbot")
    st.markdown("**Ask questions about your medical documents with AI-powered analysis**")
    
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
                                test_processor = HybridMedicalDocumentProcessor(config)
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
            
            st.stop()
        else:
            st.session_state.config = config
    
    # Initialize processor
    if st.session_state.processor is None:
        try:
            with st.spinner("Initializing MedDoc AI..."):
                st.session_state.processor = HybridMedicalDocumentProcessor(st.session_state.config)
            st.success("✅ MedDoc AI initialized successfully!")
        except Exception as e:
            st.error(f"❌ Failed to initialize: {str(e)}")
            logger.error(f"Processor initialization error: {traceback.format_exc()}")
            st.stop()
    
    # Document Upload Section (at the top)
    st.header("📄 Upload Medical Documents")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose PDF files to analyze",
        type=['pdf'],
        accept_multiple_files=True,
        help=f"Maximum {st.session_state.config.document.max_files_per_session} files, {st.session_state.config.document.max_file_size_mb}MB each"
    )
    
    # Process uploaded files
    if uploaded_files:
        if len(uploaded_files) > st.session_state.config.document.max_files_per_session:
            st.error(f"❌ Maximum {st.session_state.config.document.max_files_per_session} files allowed at once")
        else:
            for uploaded_file in uploaded_files:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    success, message = process_uploaded_file(uploaded_file, st.session_state.processor)
                    if success:
                        st.session_state.upload_success_message = f"✅ {message}"
                        st.success(st.session_state.upload_success_message)
                    else:
                        st.error(f"❌ {message}")
    
    # Show upload success message if exists
    if st.session_state.upload_success_message:
        st.success(st.session_state.upload_success_message)
        # Clear the message after showing it
        if st.button("Clear Success Message", key="clear_success"):
            st.session_state.upload_success_message = ""
            st.rerun()
    
    # Show uploaded documents summary
    if st.session_state.documents:
        with st.expander(f"📁 Uploaded Documents ({len(st.session_state.documents)})", expanded=False):
            for doc in st.session_state.documents:
                col1, col2, col3 = st.columns([3, 2, 1])
                with col1:
                    st.write(f"📄 **{doc.filename}**")
                with col2:
                    st.write(f"*{doc.doc_type.replace('_', ' ').title()}*")
                with col3:
                    status_color = "🟢" if doc.processing_status == "completed" else "🔴"
                    st.write(f"{status_color} {doc.processing_status.title()}")
    
    st.divider()
    
    # Chat Interface
    st.header("💬 Ask Questions About Your Documents")
    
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
    if prompt := st.chat_input("Ask a question about your medical documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Analyzing documents and generating response..."):
                try:
                    # Search for relevant chunks (even if no documents, we'll get empty results)
                    relevant_chunks, search_success, search_message = st.session_state.processor.search_similar_chunks(
                        prompt, n_results=10
                    )
                    
                    if not search_success:
                        st.error(f"❌ Search failed: {search_message}")
                    else:
                        # Generate hybrid response (works with or without document context)
                        result = st.session_state.processor.generate_hybrid_medical_response(prompt, relevant_chunks)
                        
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
                            
                            # Show source details if available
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
    
    # Generate Complete Analysis Button
    st.divider()
    
    if st.session_state.documents:
        st.header("📋 Complete Medical Analysis")
        
        if st.button("🔍 Generate Complete Analysis", type="primary", use_container_width=True):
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
                        result = st.session_state.processor.generate_hybrid_medical_response(summary_query, relevant_chunks)
                        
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
    else:
        st.info("📄 Upload medical documents to enable complete analysis feature")
    
    # Sidebar with additional options
    with st.sidebar:
        st.header("⚙️ Options")
        
        # Clear chat history
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
        
        # Clear all documents
        if st.button("🗑️ Clear All Documents"):
            st.session_state.documents = []
            st.session_state.messages = []
            st.session_state.upload_success_message = ""
            if st.session_state.processor:
                # Recreate processor with new collection
                st.session_state.processor = HybridMedicalDocumentProcessor(st.session_state.config)
            st.rerun()
        
        # Show document statistics
        if st.session_state.documents:
            st.header("📊 Statistics")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Documents", len(st.session_state.documents))
            with col2:
                total_chunks = sum(doc.num_chunks for doc in st.session_state.documents)
                st.metric("Total Chunks", total_chunks)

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