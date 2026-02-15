import chainlit as cl
import os
import sys
import re
import shutil

# Add project root to path to allow importing config and src
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

import config
from src.core.rag_service import RAGService
from src.core.ingest_service import IngestService
from dotenv import load_dotenv
import logging

load_dotenv()
config.setup_logging()
logger = logging.getLogger(__name__)

# ... (Helper and other code)

@cl.on_chat_start
async def start():
    """
    Initialize the RAG Service and set up the chat session.
    """
    try:
        logger.info("New chat session started.")
        init_msg = cl.Message(content=f"Initializing {config.PAGE_TITLE}...")
        await init_msg.send()

        # RAGService init is synchronous/blocking, so we offload it
        def init_service():
            return RAGService()
        
        rag_service = await cl.make_async(init_service)()
        cl.user_session.set("rag_service", rag_service)
        
        # Add Upload Action
        actions = [
            cl.Action(name="upload_pdf", payload={"value": "upload"}, label="Upload PDF", description="Upload a new manual")
        ]
        
        # Update the initial message to indicate readiness
        init_msg.content = f"**{config.PAGE_TITLE}**\n{config.PAGE_ICON} Ready! Ask me about maritime regulations."
        init_msg.actions = actions
        await init_msg.update()
        
    except FileNotFoundError as e:
        logger.error(f"Configuration error: {e}")
        await cl.Message(content=f"❌ **Search database not found.**\n\nPlease ensure you have run the ingestion scripts:\n1. `python src/scripts/extract_chunks.py` \n2. `python src/scripts/embed_chunks.py`").send()
    except Exception as e:
        logger.error(f"Unexpected initialization error: {e}", exc_info=True)
        await cl.Message(content=f"❌ Failed to initialize service: {e}").send()

@cl.action_callback("upload_pdf")
async def on_action(action):
    # Prompt user to upload a file
    files = await cl.AskFileMessage(
        content="Please upload a PDF file to add to the knowledge base.",
        accept=["application/pdf"],
        max_size_mb=20,
        timeout=180
    ).send()

    if files:
        pdf_file = files[0]
        
        # Save to temp or raw location
        # Use config.RAW_DATA_DIR
        dest_path = os.path.join(config.RAW_DATA_DIR, pdf_file.name)
        
        msg = cl.Message(content=f"Processing `{pdf_file.name}`...")
        await msg.send()
        
        try:
            # Save file locally
            with open(dest_path, "wb") as f:
                with open(pdf_file.path, "rb") as source:
                    shutil.copyfileobj(source, f)
            
            # Run ingestion
            # Now IngestService.process_new_file is async
            service = IngestService()
            num_chunks = await service.process_new_file(dest_path)
            
            if num_chunks:
                msg.content = f"✅ Successfully processed `{pdf_file.name}`. Added {num_chunks} new chunks to the database."
            else:
                msg.content = f"⚠️ processed `{pdf_file.name}` but no new chunks were added (file might be duplicate)."
            
            await msg.update()
            
            # Reload RAG Service to pick up new data? 
            # The RAGService loads Chroma/BM25 on init.
            # Ideally, we should refresh the search engine.
            rag_service = cl.user_session.get("rag_service")
            if rag_service:
                await cl.make_async(rag_service._initialize_resources)()
                await cl.Message(content="🔄 Knowledge base reloaded.").send()

        except Exception as e:
            logger.error(f"Ingestion failed: {e}", exc_info=True)
            msg.content = f"❌ Error processing file: {e}"
            await msg.update()

@cl.on_message
async def main(message: cl.Message):
    """
    Handle incoming user messages with streaming.
    """
    rag_service = cl.user_session.get("rag_service")
    if not rag_service:
        await cl.Message(content="Service is not initialized. Please restart the app.").send()
        return

    # State tracking
    mode = "normal" # "normal" or "thinking"
    think_step = None
    final_answer_msg = None
    buffer = ""
    
    try:
        # Store context for later display
        context_docs = []
        
        iterator = rag_service.process_query_stream(message.content)
        
        for item in iterator:
            if item["type"] == "error":
                await cl.Message(content=f"Error: {item['data']}").send()
                return
            
            elif item["type"] == "context":
                context_docs = item["data"]

            elif item["type"] == "token":
                token = item["data"]
                buffer += token
                
                # Check for tag transitions
                if mode == "normal":
                    if "<think>" in buffer:
                        pre, post = buffer.split("<think>", 1)
                        
                        # If there's text before thinking, start the message
                        if pre.strip():
                            if not final_answer_msg:
                                final_answer_msg = cl.Message(content="")
                            await final_answer_msg.stream_token(pre)
                        
                        # Start thinking step
                        mode = "thinking"
                        think_step = cl.Step(name="Reasoning")
                        await think_step.send()
                        buffer = post
                    else:
                        # Stream to main message if buffer is large enough to not split tags
                        if len(buffer) > 10:
                            to_send = buffer[:-7]
                            buffer = buffer[-7:]
                            if not final_answer_msg:
                                final_answer_msg = cl.Message(content="")
                            await final_answer_msg.stream_token(to_send)
                            
                elif mode == "thinking":
                    if "</think>" in buffer:
                        pre, post = buffer.split("</think>", 1)
                        if pre and think_step:
                            think_step.output += pre
                            await think_step.update()
                        
                        # Close thinking step
                        if think_step:
                            await think_step.update()
                            think_step = None
                        
                        mode = "normal"
                        buffer = post
                    else:
                        # Stream to the step
                        if len(buffer) > 10:
                            to_send = buffer[:-8]
                            buffer = buffer[-8:]
                            if think_step:
                                think_step.output += to_send
                                await think_step.update()

        # Flush remaining buffer
        if buffer:
            if mode == "thinking" and think_step:
                think_step.output += buffer
                await think_step.update()
            else:
                if not final_answer_msg:
                    final_answer_msg = cl.Message(content="")
                await final_answer_msg.stream_token(buffer)

        if final_answer_msg:
            await final_answer_msg.send()

        # Display context at the bottom
        if context_docs:
            async with cl.Step(name="Retrieved Context") as step:
                context_parts = []
                for i, doc in enumerate(context_docs):
                    source = doc.get('source', 'Unknown')
                    page = doc.get('metadata', {}).get('page', '?')
                    rank = doc.get('rank', i+1)
                    # Use full content or a larger snippet for the bottom view
                    content_formatted = doc.get('content', '').replace('\n', '\n> ')
                    
                    context_parts.append(f"**{rank}. {source} (Pg {page})**\n> {content_formatted}\n\n---\n\n")
                step.output = "".join(context_parts)

    except Exception as e:
        logger.error(f"Error in stream loop: {e}", exc_info=True)
        await cl.Message(content=f"An error occurred: {e}").send()