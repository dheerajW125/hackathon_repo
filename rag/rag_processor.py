import copy

from pipecat.frames.frames import LLMMessagesUpdateFrame
from pipecat.processors.frame_processor import FrameProcessor

from vector_db.reranker import rerank_documents

RAG_CONTEXT_PREFIX = "Use the following retrieved knowledge to answer."


class RAGProcessor(FrameProcessor):
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMMessagesUpdateFrame):
            messages = frame.messages

            latest_user_message = None

            for msg in reversed(messages):
                if msg["role"] == "user":
                    latest_user_message = msg["content"]
                    break

            if latest_user_message:
                rag_results = rerank_documents(
                    query=latest_user_message,
                    top_k=3
                )

                if rag_results:
                    knowledge_context = "\n\n".join([
                        doc["document"]
                        for doc in rag_results
                    ])

                    system_context = {
                        "role": "system",
                        "content": f"{RAG_CONTEXT_PREFIX}\n\n{knowledge_context}"
                    }

                    updated_messages = copy.deepcopy(messages)

                    # Remove any previously injected RAG context to prevent stacking
                    updated_messages = [
                        msg for msg in updated_messages
                        if not (
                            msg["role"] == "system"
                            and msg["content"].startswith(RAG_CONTEXT_PREFIX)
                        )
                    ]

                    updated_messages.insert(1, system_context)

                    frame = LLMMessagesUpdateFrame(
                        messages=updated_messages,
                        run_llm=True
                    )

        await self.push_frame(frame, direction)