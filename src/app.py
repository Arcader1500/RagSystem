import chainlit as cl
import os
import sys
import re

# Add project root to path to allow importing config and src
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

import config
from src.core.rag_service import RAGService
from dotenv import load_dotenv

load_dotenv()

# Helper: Parse LLM Output for Reasoning
def parse_llm_output(text):
    pattern = r"<think>(.*?)</think>"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)

    if match:
        reasoning = match.group(1).strip()
        final_answer = re.sub(pattern, "", text, flags=re.DOTALL | re.IGNORECASE).strip()
        return reasoning, final_answer

    return None, text

@cl.on_chat_start
async def start():
    """
    Initialize the RAG Service and set up the chat session.
    """
    try:
        # Notify user that initialization is happening (loading DB can take a moment)
        init_msg = cl.Message(content=f"Initializing {config.PAGE_TITLE}...")
        await init_msg.send()

        # RAGService init is synchronous/blocking, so we offload it
        def init_service():
            return RAGService()
        
        rag_service = await cl.make_async(init_service)()
        cl.user_session.set("rag_service", rag_service)
        
        # Update the initial message to indicate readiness
        init_msg.content = f"**{config.PAGE_TITLE}**\n{config.PAGE_ICON} Ready! Ask me about maritime regulations."
        await init_msg.update()
        
    except Exception as e:
        await cl.Message(content=f"Failed to initialize service: {e}").send()

@cl.on_message
async def main(message: cl.Message):
    """
    Handle incoming user messages.
    """
    rag_service = cl.user_session.get("rag_service")
    if not rag_service:
        await cl.Message(content="Service is not initialized. Please restart the app.").send()
        return

    try:
        # Call the RAG service (blocking) in a separate thread
        result = await cl.make_async(rag_service.process_query)(message.content)
        
        raw_answer = result["raw_answer"]
        docs = result["source_documents"]

        reasoning, final_answer = parse_llm_output(raw_answer)
        
        # 1. Reasoning Step (Collapsible at top/before message)
        if reasoning:
            async with cl.Step(name="Reasoning") as step:
                step.output = reasoning

        # 2. Context Step (Collapsible)
        if docs:
            async with cl.Step(name="Retrieved Context") as step:
                context_str = ""
                for i, doc in enumerate(docs):
                    source = doc.get('source', 'Unknown')
                    rank = doc.get('rank', i+1)
                    content = doc.get('content', '').replace('\n', '\n> ')
                    
                    context_str += f"**Rank {rank}: {source}**\n"
                    context_str += f"> {content}\n\n---\n\n"
                step.output = context_str

        # 3. Final Answer
        await cl.Message(content=final_answer).send()

    except Exception as e:
        await cl.Message(content=f"An error occurred: {e}").send()