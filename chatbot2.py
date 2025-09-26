import streamlit as st
import os
import tempfile
import logging
import json
from typing import List, Dict, Optional
from datetime import datetime
import boto3
from botocore.exceptions import ClientError
import PyPDF2
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from dotenv import load_dotenv
import ssl
import urllib3
from urllib3.exceptions import InsecureRequestWarning
import socket
# Disable SSL warnings for development
urllib3.disable_warnings(InsecureRequestWarning)

# Set more permissive SSL settings
os.environ['PYTHONHTTPSVERIFY'] = '0'


# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GoogleDriveManager:
    """Manages Google Drive API interactions with SSL fix"""
    
    SCOPES = ['https://www.googleapis.com/auth/drive.readonly']
    
    def __init__(self, credentials_file: str = 'credentials.json'):
        self.credentials_file = credentials_file
        self.service = None
        self._setup_ssl_context()
        self._authenticate()
    
    def _setup_ssl_context(self):
        """Setup SSL context to handle SSL version issues"""
        try:
            # Disable SSL warnings for development
            urllib3.disable_warnings(InsecureRequestWarning)
            
            # Create a more permissive SSL context
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            
            # Set environment variable for requests
            os.environ['PYTHONHTTPSVERIFY'] = '0'
            
            logger.info("SSL context configured for Google Drive API")
            
        except Exception as e:
            logger.warning(f"SSL setup warning: {e}")
    
    def _authenticate(self):
        """Authenticate with Google Drive API with SSL handling"""
        creds = None
        token_file = 'token.json'
        
        try:
            if os.path.exists(token_file):
                creds = Credentials.from_authorized_user_file(token_file, self.SCOPES)
            
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    try:
                        creds.refresh(Request())
                    except Exception as refresh_error:
                        logger.warning(f"Token refresh failed: {refresh_error}")
                        # Delete the token file and re-authenticate
                        if os.path.exists(token_file):
                            os.remove(token_file)
                        creds = None
                
                if not creds:
                    if not os.path.exists(self.credentials_file):
                        st.error(f"Please add your Google Drive credentials file: {self.credentials_file}")
                        st.stop()
                    
                    flow = InstalledAppFlow.from_client_secrets_file(
                        self.credentials_file, self.SCOPES)
                    creds = flow.run_local_server(port=0)
                
                with open(token_file, 'w') as token:
                    token.write(creds.to_json())
            
            # Build service with custom HTTP client
            self.service = build('drive', 'v3', credentials=creds, cache_discovery=False)
            logger.info("✅ Google Drive service authenticated successfully")
            
        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            raise Exception(f"Failed to authenticate with Google Drive: {str(e)}")
    
    def list_pdf_files(self, folder_id: Optional[str] = None) -> List[Dict]:
        """List all PDF files in Google Drive with SSL error handling"""
        try:
            # Search for both actual PDFs and exported Google Docs
            queries = [
                "mimeType='application/pdf' and trashed=false",
                "name contains '.pdf' and trashed=false"
            ]
            
            all_files = []
            
            for query in queries:
                try:
                    if folder_id:
                        query += f" and parents in '{folder_id}'"
                    
                    results = self.service.files().list(
                        q=query,
                        pageSize=100,
                        fields="nextPageToken, files(id, name, modifiedTime, size, mimeType, parents)"
                    ).execute()
                    
                    files = results.get('files', [])
                    all_files.extend(files)
                    
                except Exception as query_error:
                    logger.warning(f"Query failed: {query} - Error: {query_error}")
                    continue
            
            # Remove duplicates and validate
            seen_ids = set()
            valid_files = []
            
            for file in all_files:
                if file['id'] not in seen_ids and self._is_accessible(file):
                    seen_ids.add(file['id'])
                    # Ensure size field exists
                    if 'size' not in file:
                        file['size'] = '0'
                    valid_files.append(file)
            
            logger.info(f"Found {len(valid_files)} accessible PDF files")
            return valid_files
            
        except Exception as e:
            # Log the error but don't fail completely
            logger.error(f"Error listing PDF files: {e}")
            # Return empty list instead of crashing
            return []
    
    def _is_accessible(self, file: Dict) -> bool:
        """Check if file is accessible with error handling"""
        try:
            self.service.files().get(fileId=file['id'], fields="id").execute()
            return True
        except Exception as e:
            logger.debug(f"File {file.get('name', 'unknown')} not accessible: {e}")
            return False
    
    def download_file(self, file_id: str, file_name: str) -> Optional[str]:
        """Download file with SSL error handling"""
        try:
            logger.info(f"Starting download: {file_name}")
            
            # Method 1: Try direct download with retry
            for attempt in range(3):
                try:
                    result = self._try_direct_download(file_id, file_name)
                    if result:
                        return result
                except Exception as e:
                    logger.warning(f"Download attempt {attempt + 1} failed: {e}")
                    if attempt < 2:  # Don't sleep on last attempt
                        import time
                        time.sleep(1)
            
            # Method 2: Try export if it's a Google Doc
            result = self._try_export_download(file_id, file_name)
            if result:
                return result
            
            logger.error(f"All download methods failed for: {file_name}")
            return None
            
        except Exception as e:
            logger.error(f"Download failed for {file_name}: {e}")
            return None
    
    def _try_direct_download(self, file_id: str, file_name: str) -> Optional[str]:
        """Try direct file download with SSL handling"""
        try:
            request = self.service.files().get_media(fileId=file_id)
            
            temp_dir = tempfile.gettempdir()
            safe_filename = "".join(c for c in file_name if c.isalnum() or c in (' ', '-', '_', '.')).rstrip()
            file_path = os.path.join(temp_dir, f"direct_{file_id}_{safe_filename}")
            
            # Download with timeout
            import socket
            original_timeout = socket.getdefaulttimeout()
            socket.setdefaulttimeout(30)  # 30 second timeout
            
            try:
                file_content = request.execute()
                
                with open(file_path, 'wb') as f:
                    f.write(file_content)
                
                if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                    logger.info(f"✅ Direct download successful: {file_name}")
                    return file_path
                    
            finally:
                socket.setdefaulttimeout(original_timeout)
            
        except Exception as e:
            logger.warning(f"Direct download failed: {e}")
        
        return None
    
    def _try_export_download(self, file_id: str, file_name: str) -> Optional[str]:
        """Try exporting as PDF if it's a Google Doc with SSL handling"""
        try:
            request = self.service.files().export_media(
                fileId=file_id,
                mimeType='application/pdf'
            )
            
            temp_dir = tempfile.gettempdir()
            safe_filename = "".join(c for c in file_name if c.isalnum() or c in (' ', '-', '_', '.')).rstrip()
            if not safe_filename.endswith('.pdf'):
                safe_filename += '.pdf'
            file_path = os.path.join(temp_dir, f"export_{file_id}_{safe_filename}")
            
            # Download with timeout
            import socket
            original_timeout = socket.getdefaulttimeout()
            socket.setdefaulttimeout(30)
            
            try:
                file_content = request.execute()
                
                with open(file_path, 'wb') as f:
                    f.write(file_content)
                
                if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
                    logger.info(f"✅ Export download successful: {file_name}")
                    return file_path
                    
            finally:
                socket.setdefaulttimeout(original_timeout)
                
        except Exception as e:
            logger.warning(f"Export download failed: {e}")
        
        return None

    def get_file_info(self, file_id: str) -> Optional[Dict]:
        """Get detailed file information with error handling"""
        try:
            file_info = self.service.files().get(
                fileId=file_id,
                fields="id,name,size,mimeType,modifiedTime,parents,webViewLink"
            ).execute()
            return file_info
        except Exception as e:
            logger.error(f"Error getting file info for {file_id}: {e}")
            return None


class PDFProcessor:
    """Handles PDF processing and vector database operations"""
    
    def __init__(self):
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name="pdf_documents",
            metadata={"hnsw:space": "cosine"}
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text from PDF file"""
        try:
            chunks = []
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():
                        # Split into smaller chunks
                        chunk_size = 1000
                        words = text.split()
                        
                        for i in range(0, len(words), chunk_size):
                            chunk_text = ' '.join(words[i:i + chunk_size])
                            if chunk_text.strip():
                                chunks.append({
                                    'text': chunk_text,
                                    'page': page_num + 1,
                                    'chunk_id': f"page_{page_num + 1}_chunk_{i // chunk_size + 1}"
                                })
            
            logger.info(f"Extracted {len(chunks)} chunks from PDF")
            return chunks
            
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            return []
    
    def add_document_to_vector_db(self, pdf_path: str, file_info: Dict) -> bool:
        """Add document to vector database"""
        try:
            chunks = self.extract_text_from_pdf(pdf_path)
            if not chunks:
                return False
            
            # Prepare data for ChromaDB
            documents = []
            metadatas = []
            ids = []
            
            for chunk in chunks:
                documents.append(chunk['text'])
                metadatas.append({
                    'file_name': file_info.get('name', 'Unknown'),
                    'file_id': file_info.get('id', ''),
                    'page': chunk['page'],
                    'chunk_id': chunk['chunk_id']
                })
                ids.append(f"{file_info.get('id', 'unknown')}_{chunk['chunk_id']}")
            
            # Add to collection
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"Added {len(chunks)} chunks to vector database")
            return True
            
        except Exception as e:
            logger.error(f"Error adding document to vector DB: {e}")
            return False
    
    def search_similar_documents(self, query: str, n_results: int = 5) -> List[Dict]:
        """Search for similar documents in vector database"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            similar_docs = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    similar_docs.append({
                        'text': doc,
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i]
                    })
            
            return similar_docs
            
        except Exception as e:
            logger.error(f"Error searching similar documents: {e}")
            return []


class NovaAgent:
    """Amazon Nova-powered agentic chatbot using AWS Profile"""
    
    def __init__(self):
        # Set model_id FIRST before any other operations
        self.model_id = "amazon.nova-lite-v1:0"
        self.conversation_history = []
        
        try:
            self.bedrock_client = self._create_bedrock_client()
            self._test_connection()
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock client: {e}")
            raise
    
    def _create_bedrock_client(self):
        """Create Bedrock client using AWS profile (SSO)"""
        try:
            # Use AWS profile since that's what works
            logger.info("Using AWS profile for authentication")
            session = boto3.Session(profile_name='default')
            client = session.client('bedrock-runtime', region_name='us-east-1')
            logger.info("✅ Bedrock client created using AWS profile")
            return client
            
        except Exception as e:
            logger.error(f"Failed to create Bedrock client with profile: {e}")
            
            # Fallback: try default credential chain
            try:
                logger.info("Trying default credential chain as fallback")
                return boto3.client('bedrock-runtime', region_name='us-east-1')
            except Exception as fallback_error:
                raise Exception(f"❌ All credential methods failed. Profile error: {e}, Default error: {fallback_error}")
    
    def _test_connection(self):
        """Test AWS Bedrock connection"""
        try:
            logger.info("Testing Bedrock connection...")
            
            # Test with a simple Nova call
            request_body = {
                "schemaVersion": "messages-v1",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": "Hello, please respond with 'Connection test successful'"}]
                    }
                ],
                "inferenceConfig": {
                    "maxTokens": 50,
                    "temperature": 0.1
                }
            }
            
            response = self.bedrock_client.invoke_model(
                modelId=self.model_id,  # Now this will work because model_id is set first
                body=json.dumps(request_body),
                contentType="application/json"
            )
            
            response_body = json.loads(response['body'].read())
            result = response_body['output']['message']['content'][0]['text']
            
            logger.info(f"✅ Bedrock connection successful! Nova responded: {result}")
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'AccessDeniedException':
                raise Exception("❌ No access to Bedrock Nova models. Please request access in Bedrock Console.")
            elif error_code == 'ValidationException':
                # Try alternative model IDs
                logger.warning("Trying alternative model IDs...")
                alternative_models = [
                    "amazon.nova-lite-v1:0",
                    "amazon.nova-micro-v1:0"
                ]
                
                for alt_model in alternative_models:
                    try:
                        logger.info(f"Trying model: {alt_model}")
                        request_body["inferenceConfig"]["maxTokens"] = 50
                        
                        response = self.bedrock_client.invoke_model(
                            modelId=alt_model,
                            body=json.dumps(request_body),
                            contentType="application/json"
                        )
                        
                        response_body = json.loads(response['body'].read())
                        result = response_body['output']['message']['content'][0]['text']
                        
                        # If successful, update the model_id
                        self.model_id = alt_model
                        logger.info(f"✅ Successfully connected with model: {alt_model}")
                        logger.info(f"Nova responded: {result}")
                        return
                        
                    except Exception as alt_error:
                        logger.warning(f"Model {alt_model} failed: {alt_error}")
                        continue
                
                raise Exception(f" All Nova model IDs failed. Original error: {error_code} - {e.response['Error']['Message']}")
            else:
                raise Exception(f"\ Bedrock error: {error_code} - {e.response['Error']['Message']}")
        except Exception as e:
            raise Exception(f" Bedrock connection test failed: {str(e)}")
    
    def query_with_context(self, user_query: str, context_documents: List[Dict]) -> str:
        """Query Nova with retrieved context using AWS profile"""
        try:
            # Prepare context from retrieved documents
            context_text = "\n\n".join([
                f"Document: {doc['metadata']['file_name']} (Page {doc['metadata']['page']})\n{doc['text']}"
                for doc in context_documents
            ])
            
            # Build conversation history
            messages = []
            
            # Add previous conversation (last 4 exchanges to stay within limits)
            if self.conversation_history:
                messages.extend(self.conversation_history[-8:])  # Last 4 exchanges
            
            # Add current user message with context
            user_message = f"""Context from PDF documents:
{context_text}

Based on the above context, please answer this question: {user_query}

Instructions:
- Answer based primarily on the provided context
- If the context doesn't contain enough information, say so clearly
- Cite the source document and page number when possible
- Be concise but thorough"""

            messages.append({
                "role": "user",
                "content": [{"text": user_message}]
            })
            
            # Prepare the request body for Nova
            request_body = {
                "schemaVersion": "messages-v1",
                "messages": messages,
                "inferenceConfig": {
                    "maxTokens": 2000,
                    "temperature": 0.3,
                    "topP": 0.9
                }
            }
            
            # Make the API call
            response = self.bedrock_client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(request_body),
                contentType="application/json"
            )
            
            # Parse the response
            response_body = json.loads(response['body'].read())
            response_text = response_body['output']['message']['content'][0]['text']
            
            # Update conversation history
            self.conversation_history.extend([
                {"role": "user", "content": [{"text": user_query}]},
                {"role": "assistant", "content": [{"text": response_text}]}
            ])
            
            # Keep conversation history manageable
            if len(self.conversation_history) > 10:
                self.conversation_history = self.conversation_history[-10:]
            
            return response_text
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            error_message = e.response['Error']['Message']
            logger.error(f"AWS ClientError: {error_code} - {error_message}")
            
            if error_code == 'AccessDeniedException':
                return " Access Denied: Please ensure you have access to Amazon Bedrock and Nova models."
            elif error_code == 'ValidationException':
                return " Request Validation Error: There might be an issue with the request format."
            else:
                return f" AWS Error ({error_code}): {error_message}"
                
        except Exception as e:
            logger.error(f"Error querying Nova: {e}")
            return f" I apologize, but I encountered an error while processing your question: {str(e)}"
    
    def simple_query(self, user_query: str) -> str:
        """Simple query without context for testing"""
        try:
            request_body = {
                "schemaVersion": "messages-v1",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"text": user_query}]
                    }
                ],
                "inferenceConfig": {
                    "maxTokens": 1000,
                    "temperature": 0.3
                }
            }
            
            response = self.bedrock_client.invoke_model(
                modelId=self.model_id,
                body=json.dumps(request_body),
                contentType="application/json"
            )
            
            response_body = json.loads(response['body'].read())
            return response_body['output']['message']['content'][0]['text']
            
        except Exception as e:
            logger.error(f"Error in simple query: {e}")
            return f" Error: {str(e)}"



class ChatbotApp:
    """Main chatbot application class"""
    
    def __init__(self):
        """Initialize the chatbot application"""
        try:
            # Initialize components with better error handling
            logger.info("Initializing ChatbotApp...")
            
            # Initialize Google Drive Manager
            self.drive_manager = GoogleDriveManager()
            logger.info("✅ Google Drive Manager initialized")
            
            # Initialize PDF Processor
            self.pdf_processor = PDFProcessor()
            logger.info("✅ PDF Processor initialized")
            
            # Initialize Nova Agent (this will use AWS profile)
            self.nova_agent = NovaAgent()
            logger.info("✅ Nova Agent initialized")
            
            # Initialize session state
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = []
            if 'processed_files' not in st.session_state:
                st.session_state.processed_files = set()
            
            self.processed_files = st.session_state.processed_files
            
            logger.info("✅ ChatbotApp initialization complete")
            
        except Exception as e:
            logger.error(f"ChatbotApp initialization failed: {e}")
            raise Exception(f"Failed to initialize chatbot components: {str(e)}")
    
    def run(self):
        """Run the main chatbot interface"""
        # Sidebar for file management
        with st.sidebar:
            st.header("📁 Document Management")
            
            # Google Drive file selection
            st.subheader("Google Drive PDFs")
            if st.button("🔄 Refresh File List"):
                st.rerun()
            
            # Get PDF files from Google Drive
            pdf_files = self.drive_manager.list_pdf_files()
            
            if pdf_files:
                # Create file selection interface
                selected_files = []
                for file in pdf_files:
                    file_name = file.get('name', 'Unknown')
                    file_size = int(file.get('size', 0))
                    size_mb = file_size / (1024 * 1024) if file_size > 0 else 0
                    
                    # Show file info
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        if st.checkbox(f"📄 {file_name}", key=file['id']):
                            selected_files.append(file)
                    with col2:
                        if size_mb > 0:
                            st.caption(f"{size_mb:.1f}MB")
                        else:
                            st.caption("Unknown size")
                
                # Process selected files
                if selected_files:
                    if st.button("🚀 Process Selected Files"):
                        self.process_selected_files(selected_files)
                
                # Show processed files count
                st.info(f"📊 Processed: {len(self.processed_files)} files")
            else:
                st.warning("No PDF files found in Google Drive")
        
        # Main chat interface
        st.header("💬 Chat with Your Documents")
        
        # Search mode selection
        search_mode = st.selectbox(
            "Search Mode:",
            ["Vector Search (Multiple docs)", "Direct Processing (Single doc)"]
        )
        
        # Chat history display
        if st.session_state.chat_history:
            st.subheader("Chat History")
            for i, (question, answer) in enumerate(st.session_state.chat_history):
                with st.expander(f"Q{i+1}: {question[:50]}..."):
                    st.write(f"**Question:** {question}")
                    st.write(f"**Answer:** {answer}")
        
        # User input
        user_query = st.text_input("Ask a question about your documents:", key="user_input")
        
        if st.button("Send") and user_query:
            self.handle_user_query(user_query, search_mode)
        
        # Clear chat history
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    def process_selected_files(self, selected_files: List[Dict]):
        """Process selected PDF files with better error handling"""
        if not selected_files:
            st.warning("No files selected for processing.")
            return
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        successful_files = 0
        failed_files = []
        
        for i, file in enumerate(selected_files):
            file_id = file.get('id')
            file_name = file.get('name', 'Unknown')
            
            if not file_id:
                failed_files.append(f"{file_name} (No file ID)")
                continue
                
            if file_id not in self.processed_files:
                status_text.text(f"Processing {file_name}...")
                
                try:
                    # Get detailed file info first
                    file_info = self.drive_manager.get_file_info(file_id)
                    if not file_info:
                        failed_files.append(f"{file_name} (Cannot access file)")
                        continue
                    
                    # Check file size
                    file_size = int(file_info.get('size', 0))
                    if file_size == 0:
                        st.warning(f"⚠️ {file_name} appears to be empty or is a Google Docs file")
                        # Try to handle Google Docs files
                        if file_info.get('mimeType', '').startswith('application/vnd.google-apps'):
                            st.info(f"Attempting to export {file_name} as PDF...")
                    
                    # Download file
                    file_path = self.drive_manager.download_file(file_id, file_name)
                    
                    if file_path and os.path.exists(file_path):
                        # Verify the downloaded file
                        if os.path.getsize(file_path) > 0:
                            # Add to vector database
                            success = self.pdf_processor.add_document_to_vector_db(file_path, file_info)
                            if success:
                                self.processed_files.add(file_id)
                                successful_files += 1
                                st.success(f"✅ Processed {file_name}")
                            else:
                                failed_files.append(f"{file_name} (PDF processing failed)")
                        else:
                            failed_files.append(f"{file_name} (Downloaded file is empty)")
                        
                        # Clean up temporary file
                        try:
                            os.remove(file_path)
                        except:
                            pass
                    else:
                        failed_files.append(f"{file_name} (Download failed)")
                        
                except Exception as e:
                    logger.error(f"Error processing {file_name}: {e}")
                    failed_files.append(f"{file_name} (Error: {str(e)})")
            else:
                st.info(f"📄 {file_name} already processed")
            
            progress_bar.progress((i + 1) / len(selected_files))
        
        # Show summary
        status_text.text("Processing complete!")
        
        if successful_files > 0:
            st.success(f"✅ Successfully processed {successful_files} files")
        
        if failed_files:
            st.error(f"❌ Failed to process {len(failed_files)} files:")
            for failed_file in failed_files:
                st.write(f"  • {failed_file}")
            
            st.info("💡 **Troubleshooting tips:**")
            st.write("• Make sure files are actual PDFs, not Google Docs")
            st.write("• Check that files aren't password protected")
            st.write("• Verify you have permission to access the files")
            st.write("• Try with smaller files first")
    
    def handle_user_query(self, user_query: str, search_mode: str):
        """Handle user query and generate response"""
        with st.spinner("Thinking..."):
            try:
                # First, test with a simple query to verify connection
                if not hasattr(self, '_connection_tested'):
                    test_response = self.nova_agent.simple_query("Hello, can you respond?")
                    if test_response.startswith("❌"):
                        st.error("AWS Connection Issue:")
                        st.error(test_response)
                        st.info("Please check your AWS credentials and Bedrock access.")
                        return
                    self._connection_tested = True
                
                if search_mode == "Vector Search (Multiple docs)":
                    # Search for relevant documents
                    relevant_docs = self.pdf_processor.search_similar_documents(user_query, n_results=5)
                    
                    if relevant_docs:
                        response = self.nova_agent.query_with_context(user_query, relevant_docs)
                        
                        # Show sources if response is successful
                        if not response.startswith("❌"):
                            with st.expander("📚 Sources Used"):
                                for doc in relevant_docs:
                                    similarity_score = 1 - doc['distance']
                                    st.write(f"**{doc['metadata']['file_name']}** (Page {doc['metadata']['page']}) - Similarity: {similarity_score:.2f}")
                                    st.write(f"_{doc['text'][:200]}..._")
                                    st.write("---")
                    else:
                        response = "❌ I couldn't find any relevant documents to answer your question. Please make sure you've processed some PDF files first."
                
                else:  # Direct processing
                    st.warning("Direct processing mode requires selecting a single PDF file. Using vector search instead.")
                    relevant_docs = self.pdf_processor.search_similar_documents(user_query, n_results=3)
                    if relevant_docs:
                        response = self.nova_agent.query_with_context(user_query, relevant_docs)
                    else:
                        response = "❌ No relevant documents found for direct processing."
                
                # Add to chat history only if successful
                if not response.startswith("❌"):
                    st.session_state.chat_history.append((user_query, response))
                
                # Display response
                if response.startswith("❌"):
                    st.error(response)
                else:
                    st.markdown(f"**Assistant:** {response}")
                    
            except Exception as e:
                error_msg = f"❌ Error processing query: {str(e)}"
                st.error(error_msg)
                logger.error(f"Query handling error: {e}")


def check_environment():
    """Check if required environment is set up - Updated for AWS Profile"""
    missing_vars = []
    
    # Check if we can use AWS profile instead of environment variables
    try:
        import boto3
        session = boto3.Session(profile_name='default')
        sts = session.client('sts')
        identity = sts.get_caller_identity()
        logger.info(f"✅ Using AWS Profile: {identity.get('Arn', 'Unknown')}")
        aws_configured = True
    except Exception as e:
        logger.warning(f"AWS Profile not available: {e}")
        aws_configured = False
    
    # If AWS profile doesn't work, check environment variables
    if not aws_configured:
        required_aws_vars = ['AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY']
        for var in required_aws_vars:
            if not os.getenv(var):
                missing_vars.append(var)
    
    # Check for Google Drive credentials file
    if not os.path.exists('credentials.json'):
        missing_vars.append('credentials.json (Google Drive credentials file)')
    
    if missing_vars and not aws_configured:
        st.error("❌ Missing required configuration:")
        for var in missing_vars:
            st.write(f"• {var}")
        
        st.info("**Setup Options:**")
        st.write("**Option 1: Use AWS Profile (Recommended since your SSO works)**")
        st.code("aws configure sso", language="bash")
        
        st.write("**Option 2: Use Environment Variables**")
        st.write("Create a .env file with:")
        st.code("""AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_REGION=us-east-1""")
        
        st.write("**For Google Drive:**")
        st.write("Add your `credentials.json` file to the project directory")
        
        st.stop()
    
    return True


def main():
    """Main Streamlit application"""
    # SSL Configuration for Google Drive API
    try:
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        logger.info("SSL context set to unverified for Google Drive API")
    except Exception as e:
        logger.warning(f"SSL configuration warning: {e}")

    st.set_page_config(
        page_title="Amazon Nova PDF Chatbot",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Amazon Nova PDF Chatbot")
    st.markdown("*Powered by Amazon Bedrock Nova and Google Drive*")
    
    # Check environment - this now handles AWS profile vs environment variables
    check_environment()
    
    # Initialize the chatbot app
    try:
        if 'chatbot_app' not in st.session_state:
            with st.spinner("Initializing chatbot..."):
                st.session_state.chatbot_app = ChatbotApp()
        
        # Run the app
        st.session_state.chatbot_app.run()
        
    except Exception as e:
        st.error(f"❌ Failed to initialize chatbot: {e}")
        logger.error(f"Initialization error: {e}")
        
        # Show helpful error messages
        if "credentials" in str(e).lower():
            st.info("💡 **Credential Issues:**")
            st.write("• Make sure your AWS SSO session is active: `aws sso login`")
            st.write("• Or create a .env file with permanent AWS credentials")
        
        if "bedrock" in str(e).lower():
            st.info("💡 **Bedrock Access:**")
            st.write("• Go to AWS Bedrock Console → Model Access")
            st.write("• Request access to Amazon Nova models")


if __name__ == "__main__":
    main()
