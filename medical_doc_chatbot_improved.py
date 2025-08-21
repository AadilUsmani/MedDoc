# MedDoc AI - Enhanced Medical Document Analyzer with Improved Chatbot UIHey, Cortana.Hey, Cortana. Message. Rajkot.
# Hybrid RAG implementation with contextual chat and better UX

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
import tiktoken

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

# Constants for chat management
MAX_CHAT_TOKENS = 8000  # Maximum tokens for chat context
MAX_MESSAGES_DISPLAY = 50  # Maximum messages to display

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """Count tokens in text using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))
    except:
        # Fallback: rough estimation (4 chars per token)
        return len(text) // 4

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
    
    def generate_contextual_response(self, query: str, context_chunks: List[Dict], chat_history: List[Dict], max_retries: int = None) -> QueryResult:
        """
        Generate medical response with HYBRID RAG approach and chat context.
        Focuses on answering the specific question rather than generating summaries.
        """
        start_time = time.time()

        if max_retries is None:
            max_retries = self.config.openai.max_retries

        try:
            # Step 1: Prepare context text from top chunks
            context_parts = [chunk['text'] for chunk in context_chunks[:3]]  # Limit to top 3 for focused answers
            context_text = "\n\n---\n\n".join(context_parts)

            # Step 2: Prepare chat history context (last few messages)
            chat_context = ""
            if chat_history:
                recent_messages = chat_history[-4:]  # Last 4 messages for context
                for msg in recent_messages:
                    role = msg.get('role', 'user')
                    content = msg.get('content', '')[:200]  # Truncate long messages
                    chat_context += f"{role.title()}: {content}\n"

            # Step 3: Build the FOCUSED prompt - answers specific questions directly
            if context_text.strip():
                user_prompt_with_context = f"""
You are a medical assistant. Answer the user's specific question directly and concisely.

**Previous Conversation Context:**
{chat_context}

**Relevant Medical Document Information:**
{context_text}

**Current Question:** "{query}"

**Instructions:**
- Answer the specific question asked - don't provide a general summary
- Be direct and focused on what the user is asking
- Use information from the documents when relevant
- If the documents don't contain the answer, use your medical knowledge
- Keep the response conversational and helpful
- If it's a simple question, give a simple answer
- Only provide detailed explanations if specifically asked
"""
            else:
                # No document context available - use general medical knowledge
                user_prompt_with_context = f"""
You are a medical assistant. Answer the user's specific question directly and concisely.

**Previous Conversation Context:**
{chat_context}

**Current Question:** "{query}"

**Instructions:**
- Answer the specific question asked - don't provide a general summary
- Be direct and focused on what the user is asking
- Use your medical knowledge to provide helpful information
- Keep the response conversational and appropriate
- If it's a simple question, give a simple answer
- Recommend consulting healthcare professionals for personalized medical advice
"""

            with self.performance_monitor.monitor("contextual_response_generation"):
                # Calculate confidence based on similarity scores and context availability
                if context_chunks:
                    avg_similarity = np.mean([chunk['similarity_score'] for chunk in context_chunks[:3]])
                    confidence_score = min(avg_similarity * 1.2, 0.90)  # Scale and cap
                else:
                    confidence_score = 0.65  # Moderate confidence for general knowledge

                # Step 4: Generate response with retries
                for attempt in range(max_retries):
                    try:
                        response = self.azure_client.chat.completions.create(
                            model=self.config.openai.model_name,
                            messages=[
                                {"role": "system", "content": "You are a helpful medical assistant. Answer questions directly and concisely. Focus on what the user is specifically asking rather than providing general summaries."},
                                {"role": "user", "content": user_prompt_with_context}
                            ],
                            temperature=0.3,  # Lower temperature for more focused responses
                            max_tokens=800,   # Shorter responses for better UX
                            timeout=self.config.openai.timeout_seconds
                        )

                        answer = response.choices[0].message.content
                        processing_time = time.time() - start_time

                        logger.info(f"Generated contextual response in {processing_time:.2f}s with confidence {confidence_score:.2f}")

                        return QueryResult(
                            answer=answer,
                            confidence_score=confidence_score,
                            source_chunks=context_chunks[:3],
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
            error_msg = f"Error generating contextual response: {str(e)}"
            logger.error(error_msg)

            return QueryResult(
                answer="I apologize, but I encountered an error while processing your question. Please try again or rephrase your query.",
                confidence_score=0.0,
                source_chunks=[],
                processing_time=processing_time,
                error=error_msg
            )

def get_chat_token_count(messages: List[Dict]) -> int:
    """Calculate total tokens in chat history."""
    total_tokens = 0
    for message in messages:
        content = message.get('content', '')
        total_tokens += count_tokens(content)
    return total_tokens

def trim_chat_history(messages: List[Dict], max_tokens: int) -> List[Dict]:
    """Trim chat history to stay within token limit."""
    if not messages:
        return messages
    
    # Always keep the last message (current query)
    if len(messages) <= 1:
        return messages
    
    # Calculate tokens and trim from the beginning if needed
    current_tokens = get_chat_token_count(messages)
    
    if current_tokens <= max_tokens:
        return messages
    
    # Keep the last message and trim from the beginning
    trimmed_messages = [messages[-1]]  # Keep the latest message
    remaining_tokens = max_tokens - count_tokens(messages[-1].get('content', ''))
    
    # Add messages from the end backwards until we hit the token limit
    for i in range(len(messages) - 2, -1, -1):
        message_tokens = count_tokens(messages[i].get('content', ''))
        if remaining_tokens - message_tokens >= 0:
            trimmed_messages.insert(0, messages[i])
            remaining_tokens -= message_tokens
        else:
            break
    
    return trimmed_messages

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
if "chat_token_count" not in st.session_state:
    st.session_state.chat_token_count = 0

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

def start_new_chat():
    """Start a new chat session - clear messages and optionally documents."""
    st.session_state.messages = []
    st.session_state.chat_token_count = 0
    st.session_state.upload_success_message = ""

def clear_all_data():
    """Clear all data including documents and chat."""
    st.session_state.messages = []
    st.session_state.documents = []
    st.session_state.chat_token_count = 0
    st.session_state.upload_success_message = ""
    if st.session_state.processor:
        # Recreate processor with new collection
        st.session_state.processor = HybridMedicalDocumentProcessor(st.session_state.config)

def main():
    """Main Streamlit chatbot application with improved UX."""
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
    
    # Sidebar with options
    with st.sidebar:
        st.header("⚙️ Chat Options")
        
        # Chat token management
        current_tokens = get_chat_token_count(st.session_state.messages)
        st.session_state.chat_token_count = current_tokens
        
        # Token usage display
        token_percentage = (current_tokens / MAX_CHAT_TOKENS) * 100
        st.metric("Chat Tokens Used", f"{current_tokens}/{MAX_CHAT_TOKENS}")
        st.progress(min(token_percentage / 100, 1.0))
        
        if token_percentage > 80:
            st.warning("⚠️ Chat is getting long. Consider starting a new chat soon.")
        elif token_percentage >= 100:
            st.error("🚨 Chat length exceeded! Please start a new chat.")
        
        # Chat management buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🆕 New Chat", use_container_width=True):
                start_new_chat()
                st.rerun()
        
        with col2:
            if st.button("🗑️ Clear All", use_container_width=True):
                clear_all_data()
                st.rerun()
        
        # Document statistics
        if st.session_state.documents:
            st.header("📊 Documents")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Files", len(st.session_state.documents))
            with col2:
                total_chunks = sum(doc.num_chunks for doc in st.session_state.documents)
                st.metric("Chunks", total_chunks)
    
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
                        st.success(f"✅ {message}")
                    else:
                        st.error(f"❌ {message}")
    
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
    
    # Check if chat length exceeded
    if st.session_state.chat_token_count >= MAX_CHAT_TOKENS:
        st.error("🚨 **Chat length exceeded!** Please start a new chat to continue.")
        if st.button("🆕 Start New Chat", type="primary"):
            start_new_chat()
            st.rerun()
        st.stop()
    
    # Create a container for the chat messages with fixed height and scrolling
    chat_container = st.container()
    with chat_container:
        # Limit displayed messages for better performance
        display_messages = st.session_state.messages[-MAX_MESSAGES_DISPLAY:] if len(st.session_state.messages) > MAX_MESSAGES_DISPLAY else st.session_state.messages
        
        # Display chat history
        for message in display_messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    # Display assistant response
                    st.markdown(message["content"])
                    
                    # Show metrics in a compact way
                    if "confidence_score" in message:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            confidence_color = "🟢" if message['confidence_score'] > 0.7 else "🟡" if message['confidence_score'] > 0.4 else "🔴"
                            st.caption(f"Confidence: {confidence_color} {message['confidence_score']:.0%}")
                        with col2:
                            st.caption(f"Sources: {message.get('source_count', 0)}")
                        with col3:
                            st.caption(f"Time: {message.get('processing_time', 0):.1f}s")
                else:
                    st.markdown(message["content"])
    
    # Chat input area with Medical Analysis button
    col1, col2 = st.columns([1, 8])
    
    # Medical Analysis circular button on the left
    with col1:
        if st.session_state.documents:
            st.markdown("""
            <style>
            .analysis-button {
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                width: 80px;
                height: 80px;
                border-radius: 50%;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                text-align: center;
                cursor: pointer;
                margin: 10px auto;
                box-shadow: 0 4px 15px rgba(0,0,0,0.2);
                transition: all 0.3s ease;
            }
            .analysis-button:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(0,0,0,0.3);
            }
            .analysis-text {
                font-size: 10px;
                font-weight: bold;
                line-height: 1.1;
                margin-top: 2px;
            }
            .analysis-icon {
                font-size: 20px;
                margin-bottom: 2px;
            }
            </style>
            """, unsafe_allow_html=True)
            
            if st.button("📋", key="analysis_btn", help="Generate Complete Medical Analysis"):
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
                            # Use the original hybrid method for comprehensive analysis
                            result = st.session_state.processor.generate_contextual_response(summary_query, relevant_chunks, [])
                            
                            if not result.error:
                                # Add the analysis to chat history
                                analysis_message = {
                                    "role": "assistant",
                                    "content": f"### 📋 Comprehensive Medical Analysis\n\n{result.answer}",
                                    "confidence_score": result.confidence_score,
                                    "source_count": len(result.source_chunks),
                                    "processing_time": result.processing_time
                                }
                                st.session_state.messages.append(analysis_message)
                                st.rerun()
                            else:
                                st.error(f"❌ Analysis failed: {result.error}")
                        else:
                            st.error(f"❌ Failed to retrieve document content: {message}")
                            
                    except Exception as e:
                        st.error(f"❌ Unexpected error during analysis: {str(e)}")
                        logger.error(f"Summary generation error: {traceback.format_exc()}")
            
            st.markdown('<p style="font-size: 10px; text-align: center; margin-top: 5px; color: #666;">Medical<br>Analysis</p>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="height: 80px;"></div>', unsafe_allow_html=True)  # Placeholder space
    
    # Chat input in the right column
    with col2:
        # Use a form to handle the chat input more smoothly
        with st.form(key="chat_form", clear_on_submit=True):
            prompt = st.text_input("Ask a question about your medical documents...", key="chat_input", label_visibility="collapsed")
            submitted = st.form_submit_button("Send", use_container_width=True)
            
            if submitted and prompt:
                # Check token limit before processing
                if st.session_state.chat_token_count >= MAX_CHAT_TOKENS:
                    st.error("🚨 Chat length exceeded! Please start a new chat.")
                    st.stop()
                
                # Add user message
                st.session_state.messages.append({"role": "user", "content": prompt})
                
                # Trim chat history if needed
                st.session_state.messages = trim_chat_history(st.session_state.messages, MAX_CHAT_TOKENS - 1000)
                
                # Generate assistant response
                with st.spinner("🤔 Thinking..."):
                    try:
                        # Search for relevant chunks
                        relevant_chunks, search_success, search_message = st.session_state.processor.search_similar_chunks(
                            prompt, n_results=5
                        )
                        
                        if not search_success:
                            error_message = {
                                "role": "assistant",
                                "content": f"❌ Search failed: {search_message}",
                                "confidence_score": 0.0,
                                "source_count": 0,
                                "processing_time": 0.0
                            }
                            st.session_state.messages.append(error_message)
                        else:
                            # Generate contextual response with chat history
                            result = st.session_state.processor.generate_contextual_response(
                                prompt,
                                relevant_chunks,
                                st.session_state.messages[:-1]  # Exclude current message
                            )
                            
                            if result.error:
                                error_message = {
                                    "role": "assistant",
                                    "content": f"❌ Response generation failed: {result.error}",
                                    "confidence_score": 0.0,
                                    "source_count": 0,
                                    "processing_time": result.processing_time
                                }
                                st.session_state.messages.append(error_message)
                            else:
                                # Add successful response to message history
                                assistant_message = {
                                    "role": "assistant",
                                    "content": result.answer,
                                    "confidence_score": result.confidence_score,
                                    "source_count": len(result.source_chunks),
                                    "processing_time": result.processing_time
                                }
                                st.session_state.messages.append(assistant_message)
                            
                    except Exception as e:
                        error_message = {
                            "role": "assistant",
                            "content": f"❌ Unexpected error: {str(e)}",
                            "confidence_score": 0.0,
                            "source_count": 0,
                            "processing_time": 0.0
                        }
                        st.session_state.messages.append(error_message)
                        logger.error(f"Chat error: {traceback.format_exc()}")
                
                # Rerun to show the new messages
                st.rerun()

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