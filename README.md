# 🏥 MedDoc AI - Medical Document Analyzer

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-green.svg)](https://openai.com)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An intelligent medical document analysis chatbot powered by **Hybrid RAG (Retrieval-Augmented Generation)** technology. Upload medical documents and get comprehensive, contextual answers combining document-specific information with advanced medical knowledge.

## 🌟 Features

### 🤖 **Hybrid RAG Technology**
- **Smart Document Analysis**: Combines document content with general medical knowledge
- **Contextual Responses**: Maintains conversation history with intelligent token management
- **Focused Answers**: Provides direct responses to specific questions rather than generic summaries
- **Medical Terminology**: Automatic expansion of medical abbreviations and critical value detection

### 💬 **Advanced Chat Interface**
- **Smooth Chat Experience**: Modern chat UI similar to Claude/GPT
- **Token Management**: Real-time monitoring with 8000 token limit
- **Context Preservation**: Maintains conversation flow across multiple queries
- **Smart Trimming**: Automatic chat history management

### 📄 **Document Processing**
- **Multi-format Support**: PDF document upload and processing
- **Medical-aware Chunking**: Intelligent text segmentation based on medical sections
- **Document Type Detection**: Automatic classification (Lab Results, Radiology, Pathology, etc.)
- **Batch Processing**: Multiple document upload support

### 🎯 **User Experience**
- **Intuitive UI**: Clean, professional interface with upload-first design
- **Circular Analysis Button**: Quick access to comprehensive medical analysis
- **Success Notifications**: Clear feedback for document processing
- **Responsive Design**: Works seamlessly across different screen sizes

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Azure OpenAI API access
- Git (for cloning)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/AadilUsmani/MedDoc.git
   cd MedDoc
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   
   Create a `.env` file in the root directory:
   ```env
   AZURE_OPENAI_API_KEY=your_api_key_here
   AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
   AZURE_OPENAI_MODEL_NAME=gpt-4
   AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-ada-002
   AZURE_OPENAI_API_VERSION=2024-02-01
   ```

4. **Run the application**
   ```bash
   streamlit run medical_doc_chatbot_improved.py
   ```

5. **Open your browser**
   
   Navigate to `http://localhost:8501`

## 📖 Usage Guide

### 1. **Upload Documents**
- Click "Choose PDF files to analyze" at the top
- Upload medical documents (Lab results, Radiology reports, Clinical notes, etc.)
- Wait for successful processing confirmation

### 2. **Ask Questions**
- Type specific questions about your medical documents
- Get intelligent responses combining document data with medical knowledge
- View confidence scores and source information

### 3. **Generate Complete Analysis**
- Click the circular "📋" button next to the chat input
- Get comprehensive medical analysis covering all uploaded documents
- Review findings, recommendations, and critical alerts

### 4. **Manage Chat**
- Monitor token usage in the sidebar
- Start new chats when needed
- Clear all data to reset the session

## 🏗️ Architecture

### **Core Components**

```
MedDoc AI
├── 🧠 Hybrid RAG Engine
│   ├── Document Processing (PyPDF2)
│   ├── Vector Storage (ChromaDB)
│   ├── Embeddings (Azure OpenAI)
│   └── Response Generation (GPT-4)
├── 💬 Chat Interface (Streamlit)
├── 🔧 Configuration Management
├── 📊 Performance Monitoring
└── 🔒 Security & Validation
```

### **Key Technologies**

- **Frontend**: Streamlit for interactive web interface
- **Backend**: Python with async processing capabilities
- **AI/ML**: Azure OpenAI (GPT-4, text-embedding-ada-002)
- **Vector DB**: ChromaDB for document embeddings
- **PDF Processing**: PyPDF2 with medical-aware chunking
- **Token Management**: tiktoken for precise token counting

## 📁 Project Structure

```
MedDoc/
├── 📄 medical_doc_chatbot_improved.py    # Main application (recommended)
├── 📄 medical_doc.py                     # Original full-featured version
├── 📄 medical_doc_chatbot.py             # Legacy chatbot version
├── ⚙️ config.py                          # Configuration management
├── 🎯 prompt_template.py                 # Medical prompt templates
├── 🛠️ util.py                            # Utility functions
├── 📋 requirements.txt                   # Python dependencies
├── 🔒 .env                               # Environment variables (create this)
├── 📚 README.md                          # This file
└── 🚫 .gitignore                         # Git ignore rules
```

## ⚙️ Configuration

### **Environment Variables**

| Variable | Description | Required |
|----------|-------------|----------|
| `AZURE_OPENAI_API_KEY` | Your Azure OpenAI API key | ✅ |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL | ✅ |
| `AZURE_OPENAI_MODEL_NAME` | GPT model deployment name | ✅ |
| `AZURE_OPENAI_EMBEDDING_MODEL` | Embedding model name | ✅ |
| `AZURE_OPENAI_API_VERSION` | API version | ✅ |
| `MAX_FILE_SIZE_MB` | Maximum file size limit | ❌ |
| `CHUNK_SIZE` | Text chunk size for processing | ❌ |
| `DEBUG_MODE` | Enable debug logging | ❌ |

### **Application Settings**

- **Max Chat Tokens**: 8,000 tokens
- **Max File Size**: 10MB per file
- **Max Files**: 3 files per session
- **Supported Formats**: PDF
- **Vector DB**: ChromaDB with persistence

## 🔒 Security Features

- **Input Sanitization**: Prevents injection attacks
- **File Validation**: Secure PDF processing
- **PHI Detection**: Identifies potential protected health information
- **Session Management**: Secure session handling
- **Error Handling**: Comprehensive error management

## 🎯 Medical Specialties Supported

- **Internal Medicine**: General adult medicine, chronic disease management
- **Emergency Medicine**: Critical care, trauma, acute conditions
- **Laboratory Medicine**: Clinical chemistry, hematology, microbiology
- **Radiology**: Diagnostic imaging interpretation
- **Pathology**: Tissue and cellular analysis
- **Cardiology**: Heart and vascular conditions
- **Endocrinology**: Diabetes, thyroid, hormonal disorders
- **Oncology**: Cancer diagnosis and treatment

## 📊 Performance Metrics

- **Response Time**: Typically 1-3 seconds
- **Accuracy**: High confidence scoring system
- **Scalability**: Handles multiple documents efficiently
- **Memory Usage**: Optimized for production deployment
- **Token Efficiency**: Smart context management

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

- **Issues**: [GitHub Issues](https://github.com/AadilUsmani/MedDoc/issues)
- **Discussions**: [GitHub Discussions](https://github.com/AadilUsmani/MedDoc/discussions)
- **Email**: [Contact Developer](mailto:your-email@example.com)

## 🙏 Acknowledgments

- **OpenAI**: For providing advanced language models
- **Streamlit**: For the excellent web framework
- **ChromaDB**: For efficient vector storage
- **Medical Community**: For domain expertise and feedback

## 🔄 Version History

### v2.0.0 (Latest - Improved Chatbot)
- ✅ Hybrid RAG implementation
- ✅ Enhanced chat interface
- ✅ Token management system
- ✅ Circular analysis button
- ✅ Contextual conversations

### v1.0.0 (Original)
- ✅ Basic document analysis
- ✅ Tab-based interface
- ✅ Document-only responses
- ✅ Multi-format support

---

<div align="center">

**🏥 MedDoc AI - Transforming Medical Document Analysis with AI**

[⭐ Star this repo](https://github.com/AadilUsmani/MedDoc) | [🐛 Report Bug](https://github.com/AadilUsmani/MedDoc/issues) | [💡 Request Feature](https://github.com/AadilUsmani/MedDoc/issues)

</div>